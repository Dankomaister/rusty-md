//! Initial expansion, velocity Verlet, and thermostat operations. Scalar
//! controller work stays in the same stream as the parallel kicks.
use super::{
    force::{index, sum},
    geometry::*,
    storage::*,
};
use crate::{
    KB, MASS_VELOCITY_TO_EV,
    geometry::{add, dot, mul},
    positive,
    random::Stream,
    thermostat::{Chain, Control, Svr, cycles},
};
use cuda_device::warp;

/// Positive IDs wrap at i64::MAX and skip every original ID, even after
/// deletion. Only the single owner of a committed edit advances the cursor.
pub(super) fn fresh(v: &View, mut cursor: u64) -> (i64, u64) {
    let count = i64::MAX as u64;
    let start = v.next_id.get(0);
    while cursor < count {
        let id = ((start + cursor) % count + 1) as i64;
        let mut exists = false;
        if id as u64 <= start {
            for j in 0..v.original {
                if v.source.get(j).id == id {
                    exists = true;
                    break;
                }
            }
        }
        cursor += 1;
        if !exists {
            return (id, cursor);
        }
    }
    (0, count)
}

pub(super) fn lattice(v: &View, a: usize, b: usize, c: usize) {
    let mut cutoff = v.model.cutoff;
    let mut start = 0;
    for i in 0..v.original {
        let row = v.source.get(i);
        start = start.max(row.id);
        cutoff = super::nep::include(v, cutoff, row.species);
    }
    prepare(v, a, b, c, cutoff);
    v.next_id.set(0, start as u64);
    v.next_id.set(1, 0);
    v.flags.set(REBUILD, 1);
}

pub(super) fn initialize(v: &View, b: usize, c: usize, t: f64, seed: u64) {
    let i = index();
    if i >= v.n || v.flags.read(ERROR) == BAD_CELL {
        return;
    }
    let j = i % v.original;
    let tile = i / v.original;
    let source = v.source.get(j);
    let mut p = source.p;
    let mut id = source.id;
    if tile != 0 {
        let start = v.next_id.get(0);
        let number = i - v.original;
        if start + (number as u64) < i64::MAX as u64 {
            id = (start + number as u64 + 1) as i64;
        } else {
            let mut cursor = i64::MAX as u64 - start;
            let first = cursor;
            for _ in first..=number as u64 {
                (id, cursor) = fresh(v, cursor);
            }
            if i + 1 == v.n {
                v.next_id.set(1, cursor);
            }
        }
        let h = v.cell.get(1).h;
        let shift = transform(
            &h,
            [
                (tile / (b * c)) as f64,
                ((tile / c) % b) as f64,
                (tile % c) as f64,
            ],
        );
        p = add(p, shift);
    }
    if i + 1 == v.n && v.next_id.get(0) + (v.n - v.original) as u64 <= i64::MAX as u64 {
        v.next_id.set(1, (v.n - v.original) as u64);
    }
    let mut velocity = source.v;
    if t != 0. {
        let scale = (KB * t / (MASS_VELOCITY_TO_EV * source.mass)).sqrt();
        if !positive(scale) {
            v.fail(BAD_THERMAL);
        }
        let mut stream = Stream::initial(seed, id);
        velocity = [
            scale * stream.normal(),
            scale * stream.normal(),
            scale * stream.normal(),
        ];
    }
    let kick = (0.5 * v.dt / MASS_VELOCITY_TO_EV) / source.mass;
    if !positive(kick) {
        v.fail(BAD_KICK);
    }
    let frac = fractional(&v.cell.get(0), p);
    if !finite(frac) || maxabs(frac) > 4.5e15 {
        v.fail(BAD_IMAGE);
    }
    v.p.set(i, p);
    v.v.set(i, velocity);
    v.atom.set(
        i,
        Atom {
            mass: source.mass,
            kick,
            id,
            species: source.species,
        },
    );
    v.kinetic.set(i, source.mass * dot(velocity, velocity));
}

#[inline(always)]
fn coefficients(v: &View, bath: Bath, k: f64, reset: bool) -> bool {
    let df = 3 * v.n;
    if !positive(KB * bath.target) || !positive(bath.tau) || !positive(v.dt / bath.tau) {
        v.fail(BAD_TARGET);
        return false;
    }
    if bath.mode == 1 {
        if !positive(df as f64 * (bath.target * KB) * bath.tau * bath.tau)
            || !positive(bath.target * KB * bath.tau * bath.tau)
            || cycles(v.dt / bath.tau, df, k, bath.target * KB) > u16::MAX as usize
        {
            v.fail(BAD_CHAIN);
            return false;
        }
        let mut chain = if reset {
            Chain::new(bath.target, bath.tau, v.dt, df, k)
        } else {
            v.chain.get(0)
        };
        if !reset {
            chain.update(bath.target, bath.tau, v.dt, df, k);
        }
        v.chain.set(0, chain);
    } else {
        if k <= 0. || !positive(-0.5 * bath.target * KB * (-v.dt / bath.tau).exp_m1()) {
            v.fail(BAD_SVR);
            return false;
        }
        v.svr
            .set(0, Svr::new(bath.target, bath.tau, bath.seed, v.dt, df));
    }
    true
}

pub(super) fn configure(v: &View, mode: u32, t: f64, tau: f64, seed: u64) {
    if v.failed() {
        return;
    }
    let old = v.bath.get(0);
    let mut next = Bath {
        mode,
        target: t,
        tau,
        seed,
        scale: 1.,
        ..Bath::default()
    };
    let mut obs = v.obs.get(0);
    if mode != 0 && !obs.kinetic.is_finite() {
        v.fail(BAD_KINETIC);
        return;
    }
    if mode != 0 && !coefficients(v, next, obs.kinetic, old.mode != mode || old.tau != tau) {
        return;
    }
    if mode == 1 {
        next.energy = v.chain.get(0).bath_energy().unwrap_or(0.);
    }
    v.bath.set(0, next);
    obs.target = next.target;
    obs.bath = next.energy;
    v.obs.set(0, obs);
}

pub(super) fn ramp(v: &View, end: f64, duration: f64) {
    let mut bath = v.bath.get(0);
    bath.start = bath.target;
    bath.end = end;
    bath.duration = duration;
    bath.origin = v.status.get(0).step;
    v.bath.set(0, bath);
}

pub(super) fn control(v: &View, driven: u32, query: u64, slot: usize) {
    if v.failed() {
        return;
    }
    let mut bath = v.bath.get(0);
    let k = v.obs.get(0).kinetic;
    let previous = bath.target;
    if driven == 2 {
        let t = super::query::table(query);
        if t.error.read(0) != 0 {
            let mut status = v.status.get(0);
            status.error = TARGET_EXPRESSION;
            v.status.set(0, status);
            return;
        }
        bath.target = t.values.get(slot).float();
    } else if driven == 1 {
        let elapsed = (v.status.get(0).step - bath.origin) as f64 * v.dt;
        let t = elapsed / bath.duration;
        bath.target = if elapsed >= bath.duration {
            bath.end
        } else if t <= 0.5 {
            bath.start + (bath.end - bath.start) * t
        } else {
            bath.end + (bath.start - bath.end) * (1. - t)
        };
    }
    if bath.target != previous && !coefficients(v, bath, k, false) {
        let mut status = v.status.get(0);
        status.error = v.flags.read(ERROR);
        v.status.set(0, status);
        return;
    }
    if bath.mode == 1 {
        let mut chain = v.chain.get(0);
        bath.scale = chain.half_step::<true>(k);
        if !positive(bath.scale) {
            v.fail(BAD_SCALE);
        }
        v.chain.set(0, chain);
    }
    v.bath.set(0, bath);
}

pub(super) fn drift(v: &View, mode: u32) {
    let i = index();
    if i >= v.n || v.failed() {
        return;
    }
    let mut velocity = v.v.get(i);
    if mode == 1 {
        velocity = mul(velocity, v.bath.get(0).scale);
    }
    velocity = add(velocity, mul(v.f.get(i), v.atom.get(i).kick));
    let p = add(v.p.get(i), mul(velocity, v.dt));
    if !finite(p) || !finite(velocity) {
        v.fail(BAD_STEP);
        return;
    }
    if moved(v, p, v.reference.get(i)) {
        let frac = fractional(&v.cell.get(0), p);
        if !finite(frac) || maxabs(frac) > 4.5e15 {
            v.fail(BAD_IMAGE);
        }
        v.flags.raise(REBUILD, 1);
    }
    v.p.set(i, p);
    v.v.set(i, velocity);
}

pub(super) fn kick(v: &View, kinetic: bool) {
    let i = index();
    if i >= v.n || v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    let atom = v.atom.get(i);
    let velocity = add(v.v.get(i), mul(v.f.get(i), atom.kick));
    if !finite(velocity) {
        v.fail(BAD_STEP);
    }
    v.v.set(i, velocity);
    if kinetic {
        v.kinetic.set(i, atom.mass * dot(velocity, velocity));
    }
}

// A force-only NVE step publishes the clock and a missing kinetic value.
// Restore it in the same lane and summation order as a sampled step before
// an explicit energy read or a switch to an NVT controller.
pub(super) fn refresh_kinetic(v: &View) {
    let lane = warp::lane_id() as usize;
    let missing = v.obs.get(0).kinetic.is_nan();
    warp::sync_mask(u32::MAX);
    if !missing {
        return;
    }
    let mut i = lane;
    let mut k = 0.;
    while i < v.n {
        let velocity = v.v.get(i);
        k += v.atom.get(i).mass * dot(velocity, velocity);
        i += 32;
    }
    k = 0.5 * MASS_VELOCITY_TO_EV * sum(k);
    if lane == 0 {
        let mut obs = v.obs.get(0);
        obs.kinetic = k;
        obs.temperature = k / (1.5 * KB * v.n as f64);
        v.obs.set(0, obs);
    }
}

#[inline(always)]
pub(super) fn finish<const REDUCE: bool>(v: &View, mode: u32, need: u32, advance: u32) {
    if v.failed() {
        return;
    }
    let lane = warp::lane_id() as usize;
    let mut status = v.status.get(0);
    status.error = v.flags.read(ERROR);
    status.required = v.flags.get(REQUIRED);
    let rebuild = v.flags.get(REBUILD) != 0;
    // All lanes must finish reading the old status and rebuild flag
    // before lane zero publishes a failure or clears the rebuild flag.
    warp::sync_mask(u32::MAX);
    if status.required != 0 || status.error != 0 {
        if lane == 0 {
            v.status.set(0, status);
        }
        return;
    }
    let mut i = lane;
    let mut k = 0.;
    let mut u = 0.;
    let mut virial = [[0.; 3]; 3];
    let mut entries = 0.;
    if REDUCE && !rebuild && need < 2 {
        // Several independent loads per lane, with the original
        // accumulation order. Leave full site rows in the general loop.
        while i + 96 < v.n {
            k += v.kinetic.get(i);
            k += v.kinetic.get(i + 32);
            k += v.kinetic.get(i + 64);
            k += v.kinetic.get(i + 96);
            i += 128;
        }
    }
    while (REDUCE || rebuild) && i < v.n {
        if REDUCE {
            k += v.kinetic.get(i);
        }
        if rebuild {
            entries += v.degree.get(i) as f64;
        }
        if need >= 2 {
            let row = v.site.get(i);
            u += row.energy;
            if need >= 3 {
                for (total, part) in virial.iter_mut().zip(row.virial) {
                    *total = add(*total, part);
                }
            }
        }
        i += 32;
    }
    k = if REDUCE {
        0.5 * MASS_VELOCITY_TO_EV * sum(k)
    } else {
        f64::NAN
    };
    if rebuild {
        entries = sum(entries);
    }
    if need >= 2 {
        u = sum(u);
    }
    if need >= 3 {
        for row in &mut virial {
            for x in row {
                *x = sum(*x);
            }
        }
    }
    if lane != 0 {
        return;
    }
    let mut bath = v.bath.get(0);
    let step = status.step + advance as u64;
    if REDUCE && !k.is_finite() {
        status.error = BAD_KINETIC;
    }
    if advance != 0 && mode != 0 {
        if mode == 1 {
            let mut chain = v.chain.get(0);
            bath.scale = chain.half_step::<true>(k);
            bath.energy = chain.bath_energy().unwrap_or(0.);
            v.chain.set(0, chain);
        } else {
            bath.scale = v.svr.get(0).after(k, step);
        }
        if !bath.scale.is_finite() || bath.scale == 0. {
            status.error = BAD_SCALE;
        }
        k = k * bath.scale * bath.scale;
        if status.error == 0 && !k.is_finite() {
            status.error = BAD_KINETIC;
        }
        v.bath.set(0, bath);
    }
    // A transaction changes the thermostat dimension, preserving the
    // rates, coordinates and current prescription of the parent trajectory.
    if advance == 0 && mode != 0 && bath.mode == mode {
        if coefficients(v, bath, k, false) {
            if mode == 1 {
                bath.energy = v.chain.get(0).bath_energy().unwrap_or(0.);
                v.bath.set(0, bath);
            }
        } else {
            status.error = v.flags.read(ERROR);
        }
    }
    let temperature = k / (1.5 * KB * v.n as f64);
    if need != 0
        && (!temperature.is_finite()
            || !u.is_finite()
            || !finite(virial[0])
            || !finite(virial[1])
            || !finite(virial[2])
            || !bath.energy.is_finite())
    {
        status.error = BAD_SAMPLE;
    }
    v.obs.set(
        0,
        Observation {
            step,
            time: step as f64 * v.dt,
            kinetic: k,
            temperature,
            target: bath.target,
            potential: u,
            virial,
            bath: bath.energy,
        },
    );
    let mut counts = v.counters.get(0);
    if rebuild {
        counts.builds += 1;
        counts.entries = entries as u64;
    }
    counts.forces += 1;
    if need >= 2 {
        counts.energies += 1;
    }
    if need >= 3 {
        counts.virials += 1;
    }
    v.counters.set(0, counts);
    v.flags.set(REBUILD, 0);
    if status.error == 0 {
        status.step = step;
    }
    v.status.set(0, status);
}

pub(super) fn scale(v: &View) {
    let i = index();
    if i < v.n && !v.failed() {
        v.v.set(i, mul(v.v.get(i), v.bath.get(0).scale));
    }
}
