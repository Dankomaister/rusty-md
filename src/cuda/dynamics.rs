//! Initial expansion, velocity Verlet, and thermostat operations. Scalar
//! controller work stays in the same stream as the parallel kicks.
use super::{
    force::{index, sum},
    geometry::*,
    storage::*,
};
use crate::{
    KB, MASS_VELOCITY_TO_EV, Vec3,
    geometry::{add, dot, mul},
    positive,
    random::Stream,
    thermostat::{Chain, Control, Svr, cycles},
};
use cuda_device::{SharedArray, thread, warp};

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
    // The applied target can differ from the host prescription under a
    // ramp or feedback. Cancel the drive on the host as usual, but keep
    // the chain's original integration resolution at an unchanged target.
    let reset = old.mode != mode || old.tau != tau;
    if mode != 0
        && (mode != 1 || reset || old.target != t)
        && !coefficients(v, next, obs.kinetic, reset)
    {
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
    if driven != 0 {
        if bath.mode != 1 {
            // SVR needs just the new prescription, with no pre-scale.
            retarget(v, driven, query, slot, k, &mut bath);
            if !v.failed() {
                v.bath.set(0, bath);
            }
            return;
        }
        // Both lanes have read the input status before the leader can
        // change it. Publish any failure or updated chain before either
        // lane reads the new state. Only the leader commits the bath.
        warp::sync_mask(3);
        if warp::lane_id() == 0 {
            retarget(v, driven, query, slot, k, &mut bath);
        }
        warp::sync_mask(3);
        if v.failed() {
            return;
        }
    }
    let mut chain = v.chain.get(0);
    bath.scale = chain.paired_step(k, None).0;
    warp::sync_mask(3);
    if warp::lane_id() == 0 {
        if !positive(bath.scale) {
            v.fail(BAD_SCALE);
        }
        v.chain.set(0, chain);
        v.bath.set(0, bath);
    }
}

#[inline(always)]
fn retarget(v: &View, driven: u32, query: u64, slot: usize, k: f64, bath: &mut Bath) {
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
    if bath.target != previous && !coefficients(v, *bath, k, false) {
        let mut status = v.status.get(0);
        status.error = v.flags.read(ERROR);
        v.status.set(0, status);
    }
}

struct Particle {
    velocity: Vec3,
    kick: Vec3,
    position: Vec3,
    reference: Vec3,
}

#[inline(always)]
fn particle(v: &View, i: usize) -> Particle {
    Particle {
        velocity: v.v.get(i),
        kick: mul(v.f.get(i), v.atom.get(i).kick),
        position: v.p.get(i),
        reference: v.reference.get(i),
    }
}

#[inline(always)]
fn drift_at(v: &View, i: usize, atom: Particle, mode: u32, deferred: bool) {
    let mut velocity = atom.velocity;
    if deferred {
        // Preserve the two separate roundings at an NHC boundary.
        // SVR has only the post-scale from the preceding step.
        let bath = v.bath.get(0);
        velocity = mul(velocity, bath.scale);
        if mode == 1 {
            velocity = mul(velocity, bath.next_scale);
        }
    } else if mode == 1 {
        velocity = mul(velocity, v.bath.get(0).scale);
    }
    velocity = add(velocity, atom.kick);
    let p = add(atom.position, mul(velocity, v.dt));
    if !finite(p) || !finite(velocity) {
        v.fail(BAD_STEP);
        return;
    }
    if moved(v, p, atom.reference) {
        let frac = fractional(&v.cell.get(0), p);
        if !finite(frac) || maxabs(frac) > 4.5e15 {
            v.fail(BAD_IMAGE);
        }
        v.flags.raise(REBUILD, 1);
    }
    v.p.set(i, p);
    v.v.set(i, velocity);
}

#[inline(always)]
pub(super) fn drift(v: &View, mode: u32, deferred: bool) {
    let i = index();
    if i < v.n && !v.failed() {
        drift_at(v, i, particle(v, i), mode, deferred);
    }
}

/// One block at an internal graph boundary. Only the leading warp
/// touches status, reductions and bath before the barrier. A failed
/// kick or a capacity request must suppress every subsequent drift.
#[inline(always)]
pub(super) fn finish_drift<const MODE: u32, const REDUCE: bool>(v: &View) {
    let t = index();
    let i = t.wrapping_sub(32);
    let atom = (i < v.n).then(|| particle(v, i));
    if t < 32 {
        finish::<REDUCE>(v, MODE, 0, 1, MODE != 0, false);
    }
    cuda_device::thread::sync_threads();
    if let Some(atom) = atom
        && !v.failed()
    {
        drift_at(v, i, atom, MODE, MODE != 0);
    }
}

pub(super) fn kick(v: &View, kinetic: bool) {
    let i = index();
    if i >= v.n || v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    kick_at(v, i, v.f.get(i), kinetic);
}

/// Complete the second half-kick after the last force contribution.
#[inline(always)]
pub(super) fn kick_at(v: &View, i: usize, force: crate::Vec3, kinetic: bool) {
    let atom = v.atom.get(i);
    let velocity = add(v.v.get(i), mul(force, atom.kick));
    if !finite(velocity) {
        v.fail(BAD_STEP);
    }
    v.v.set(i, velocity);
    if kinetic {
        v.kinetic.set(i, atom.mass * dot(velocity, velocity));
    }
}

/// Four independent FP64 sums per lane. Finish and refresh must use the
/// same tree so requesting kinetic energy cannot change the next step.
/// On a rebuild the same warp also counts directed list entries.
#[inline(always)]
fn kinetic_partials(v: &View, rebuild: bool, read: impl Fn(usize) -> f64) -> (f64, f64) {
    let mut i = warp::lane_id() as usize;
    let mut partial = [0.; 4];
    let mut entries = 0.;
    while i < v.n {
        for j in 0..8 {
            let atom = i + j * 32;
            if atom < v.n {
                partial[j % 4] += read(atom);
            }
        }
        if rebuild {
            for j in 0..8 {
                if i + j * 32 < v.n {
                    entries += v.degree.get(i + j * 32) as f64;
                }
            }
        }
        i += 256;
    }
    let [a, b, c, d] = partial;
    (a + b + c + d, entries)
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
    let (partial, _) = kinetic_partials(v, false, |i| {
        let velocity = v.v.get(i);
        v.atom.get(i).mass * dot(velocity, velocity)
    });
    let k = 0.5 * MASS_VELOCITY_TO_EV * sum(partial);
    if lane == 0 {
        let mut obs = v.obs.get(0);
        obs.kinetic = k;
        obs.temperature = k / (1.5 * KB * v.n as f64);
        v.obs.set(0, obs);
    }
}

/// Warp zero owns the kinetic reduction and thermostat. On observable
/// steps a second warp sums site energies. Four more warps join it for
/// full output, dividing all ten fields into pairs.
pub(super) fn finish_threads(need: u32) -> u32 {
    match need {
        0 | 1 => 32,
        2 => 64,
        _ => 6 * 32,
    }
}

/// Keep each lane's sequence and the final reduction tree identical
/// to the single-warp path. The other warps can finish these sums
/// while the leading warp advances the thermostat.
#[inline(always)]
fn observables(v: &View, need: u32, result: Array<f64>) {
    let lane = warp::lane_id() as usize;
    let mut i = lane;
    if need == 2 {
        let mut u = 0.;
        while i < v.n {
            for j in 0..8 {
                if i + j * 32 < v.n {
                    u += v.site.get(i + j * 32).energy;
                }
            }
            i += 256;
        }
        let u = sum(u);
        // The compiler can combine the energy and first virial loads
        // into one 128-bit read even when the virial is unused. This
        // is the only output warp, so initialize the entire record.
        if lane < 10 {
            result.set(lane, if lane == 0 { u } else { 0. });
        }
        return;
    }
    let start = 2 * (thread::threadIdx_x() as usize / 32 - 1);
    let fields = v.site.fields();
    let mut pair = [0.; 2];
    let mut visit = |row: usize| {
        let base = row * 10 + start;
        pair[0] += fields.get(base);
        pair[1] += fields.get(base + 1);
    };
    while i + 32 < v.n {
        visit(i);
        visit(i + 32);
        i += 64;
    }
    if i < v.n {
        visit(i);
    }
    for (j, value) in pair.into_iter().enumerate() {
        let x = sum(value);
        if lane == 0 {
            result.set(start + j, x);
        }
    }
}

#[inline(always)]
fn totals<const REDUCE: bool>(
    v: &View,
    need: u32,
    rebuild: bool,
) -> (f64, f64, f64, crate::Tensor) {
    let mut i = warp::lane_id() as usize;
    let mut u = 0.;
    let mut virial = [[0.; 3]; 3];
    let (partial, mut entries) = if REDUCE {
        kinetic_partials(v, rebuild, |i| v.kinetic.get(i))
    } else {
        (0., 0.)
    };
    let mut visit = |i| {
        if !REDUCE && rebuild {
            entries += v.degree.get(i) as f64;
        }
        if need >= 2 {
            let row = v.site.get(i);
            u += row.energy;
            if need >= 3 {
                // Fixed indices keep the tensor in registers in NVPTX.
                #[allow(clippy::needless_range_loop)]
                for r in 0..3 {
                    virial[r] = add(virial[r], row.virial[r]);
                }
            }
        }
    };
    // Load four complete records per lane before the short tail. The
    // extra independent loads hide latency when summing all nine virials.
    // Keep each lane's addition order and the final warp tree unchanged.
    if need >= 2 {
        while i + 3 * 32 < v.n {
            for block in 0..4 {
                visit(i + block * 32);
            }
            i += 4 * 32;
        }
    }
    while (need >= 2 || (!REDUCE && rebuild)) && i < v.n {
        visit(i);
        i += 32;
    }
    let k = if REDUCE {
        0.5 * MASS_VELOCITY_TO_EV * sum(partial)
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
        #[allow(clippy::needless_range_loop)]
        for r in 0..3 {
            for c in 0..3 {
                virial[r][c] = sum(virial[r][c]);
            }
        }
    }
    (k, entries, u, virial)
}

#[inline(always)]
pub(super) fn finish<const REDUCE: bool>(
    v: &View,
    mode: u32,
    need: u32,
    advance: u32,
    defer: bool,
    parallel: bool,
) {
    if v.failed() {
        return;
    }
    let lane = warp::lane_id() as usize;
    let t = if parallel {
        thread::threadIdx_x() as usize
    } else {
        lane
    };
    let mut status = v.status.get(0);
    status.error = v.flags.read(ERROR);
    status.required = v.flags.get(REQUIRED);
    let rebuild = v.flags.get(REBUILD) != 0;
    // All lanes must finish reading the old status and rebuild flag
    // before lane zero publishes a failure or clears the rebuild flag.
    if parallel {
        thread::sync_threads();
    } else {
        warp::sync_mask(u32::MAX);
    }
    if status.required != 0 || status.error != 0 {
        if t == 0 {
            v.status.set(0, status);
        }
        return;
    }
    static mut SITE: SharedArray<f64, 10> = SharedArray::UNINIT;
    // SAFETY: Each field has one writing warp. A block barrier orders
    // those writes before the leader reads exactly the requested fields.
    let fields = Array::<f64>::at(unsafe { SharedArray::as_raw_mut_ptr(&raw mut SITE) } as u64);
    let (mut k, entries, mut u, mut virial) = if parallel && t >= 32 {
        observables(v, need, fields);
        (0., 0., 0., [[0.; 3]; 3])
    } else {
        totals::<REDUCE>(v, if parallel { 0 } else { need }, rebuild)
    };
    // A deferred scale is consumed by the next drift in this graph.
    // On a force-only interior step nothing reads the observation
    // before the next finish. A capacity retry finishes that step
    // separately, with publication enabled.
    let publish = !defer || need != 0;
    let paired = mode == 1 && advance != 0;
    let mut bath = Bath::default();
    if t == 0 || (t == 1 && paired) {
        bath = v.bath.get(0);
        if paired {
            let kinetic = warp::shuffle_f64_sync(3, k, 0);
            let mut chain = v.chain.get(0);
            let (scale, last) = chain.paired_step(kinetic, None);
            bath.scale = scale;
            warp::sync_mask(3);
            if lane == 0 && publish {
                bath.energy = chain.bath_energy().unwrap_or(0.);
            }
            if defer {
                // No intervening observation, edit or retargeting. The next
                // half step uses the same post-scale kinetic energy control
                // would read. Keep this step's scale for the drift.
                let post = warp::shuffle_f64_sync(3, bath.scale, 0);
                bath.next_scale = chain.paired_step(kinetic * post * post, Some(last)).0;
                if lane == 0 && !positive(bath.next_scale) {
                    v.fail(BAD_SCALE);
                }
            }
            if lane == 0 {
                v.chain.set(0, chain);
            }
        }
    }
    if parallel {
        thread::sync_threads();
    }
    if t != 0 {
        return;
    }
    if parallel {
        u = fields.get(0);
        if need >= 3 {
            virial = std::array::from_fn(|r| std::array::from_fn(|c| fields.get(1 + 3 * r + c)));
        }
    }
    let step = status.step + advance as u64;
    if REDUCE && !k.is_finite() {
        status.error = BAD_KINETIC;
    }
    if advance != 0 && mode != 0 {
        if mode != 1 {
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
    if publish {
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
        let sample = Observation {
            step,
            time: step as f64 * v.dt,
            kinetic: k,
            temperature,
            target: bath.target,
            potential: u,
            virial,
            bath: bath.energy,
        };
        v.obs.set(0, sample);
        if need != 0 && status.error == 0 && advance != 0 {
            v.history.save(sample, need);
        }
    }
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
