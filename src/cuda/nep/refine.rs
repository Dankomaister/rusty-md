//! Local FP64 correction for close, strongly interacting or symmetric sites.
//! Sensitivity belongs to a whole central environment. Recompute its moments, network
//! and all directed derivatives before the ordinary force gather.
//!
//! All four warps scan the same group of flags. Blocks with no work return
//! immediately. One block processes each flagged center in turn, using
//! fixed shared storage even for an arbitrarily long row.
use super::{
    Array, Plan, REQUIRED, Row, View, angular, bands, edge, environment, gradient, math, plan,
    project, zero_channels,
};
use cuda_device::{SharedArray, thread, warp};

pub(super) const TAG: u32 = 1 << 31;
// Crystals can flag whole rows of neighboring sites. Keep enough
// independent blocks to share the work across multiprocessors.
pub(in crate::cuda) const SITES: usize = 4;
// Seven groups of eight leave 512 bytes below 48 KiB of static shared
// storage with the largest eligible expansions and harmonic degree.
const TILE: usize = 56;
const BLOCK: usize = 128;

#[inline(always)]
pub(super) fn tag(active: u32, retry: bool) -> u32 {
    if retry { active | TAG } else { active }
}

/// At 16 eV an FP32 ulp is already 1.91 µeV. Large site contributions
/// can nearly cancel in the total. Ask for the FP64 forward pass there,
/// without making the dynamics depend on the observation schedule.
#[inline(always)]
fn readout(p: &Plan, first: usize, rows: usize) -> u32 {
    const { assert!(SITES * 32 == BLOCK) };
    static mut BITS: SharedArray<u32, SITES> = SharedArray::UNINIT;
    // SAFETY: One warp owns each site and its leading lane publishes
    // the bit. All four words are initialized before the block reads.
    let bits = Array::<u32>::at(unsafe { SharedArray::as_raw_mut_ptr(&raw mut BITS) } as u64);
    let site = thread::threadIdx_x() as usize / 32;
    let row = first + site;
    let lane = warp::lane_id() as usize;
    let s = p.shape;
    let mut large = false;
    if row < rows {
        let mut energy = 0.;
        let mut h = lane;
        while h < s.hidden {
            energy += p.activation.get(row * s.hidden + h);
            h += 32;
        }
        energy = super::sum(energy) - p.raw.get(s.types * s.network());
        large = energy.abs() >= 16.;
    }
    if lane == 0 {
        bits.set(site, u32::from(large) << site);
    }
    thread::sync_threads();
    bits.get(0) | bits.get(1) | bits.get(2) | bits.get(3)
}

/// Pass the flags directly. A force-only block with no flagged sites
/// can return without loading the plan.
#[inline(always)]
pub(in crate::cuda) fn run(v: &View, angles: Array<u32>, need: u32) {
    let first = environment() * SITES;
    let rows = v.end - v.begin;
    if first >= rows {
        return;
    }
    let i = first + warp::lane_id() as usize;
    let retry = i < rows.min(first + SITES) && angles.get(i) & TAG != 0;
    let force = warp::ballot_sync(u32::MAX, retry);
    // The flags are allocated and initialized for the full extent.
    // On a failed step, never follow them into incomplete bond data.
    if (need < 2 && force == 0) || v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    let mut mask = force;
    if need >= 2 {
        mask |= readout(plan(v), first, rows);
    }
    while mask != 0 {
        let site = mask.trailing_zeros();
        correct(v, first + site as usize, need, force & (1 << site) != 0);
        thread::sync_threads();
        mask &= mask - 1;
    }
}

/// Form one projected bond in the local tile. Preserve the angular
/// permutation and the independently screened radial range. Folded
/// coefficients in the original file order have a stride of types².
#[inline(always)]
fn expand(p: &Plan, row: usize, pos: usize, active: usize, t: usize) {
    let s = p.shape;
    let span = p.row.get(row);
    let location = edge(p, span, pos, active);
    let b = p.bond(span.start + location.edge as usize);
    let pair = location.pair as usize;
    let rc = p.pair.get(pair);
    let step = s.types * s.types;
    if location.radius > 0. && location.radius < rc.radial {
        project::<9, 1, false>(
            p,
            (t, TILE),
            (pair, step),
            location.radius,
            rc.inv_radial,
            (s.br, s.nr),
            (0, 0),
        );
    } else {
        zero_channels(p, t, TILE, s.nr);
    }
    if pos < active {
        project::<9, 1, false>(
            p,
            (s.nr * TILE + t, TILE),
            (pair + s.nr * s.br * step, step),
            location.radius,
            rc.inv_angular,
            (s.ba, s.na),
            (0, 0),
        );
        let mut target = p.y.offset(t * s.nc);
        // SAFETY: Each lane owns the nc consecutive harmonics of its
        // projected edge. The forward reduction waits for all writers.
        angular::harmonics(b.unit, s.degree, unsafe { target.slice_mut(s.nc) });
    }
}

#[inline(always)]
fn correct(v: &View, row: usize, need: u32, derivatives: bool) {
    // Rebind only this block's copy of the workspace. Model eligibility
    // bounds q, dq and factor by 128, each moment table by 16 × 24,
    // projections and slopes by 32 per edge, harmonics by 24 per edge.
    static mut SCRATCH: SharedArray<f64, { 1152 + (32 + 32 + 24) * TILE }> = SharedArray::UNINIT;
    // SAFETY: One block owns the allocation. Barriers below separate
    // the unique producers and consumers of each region.
    let mem = Array::<f64>::at(unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCRATCH) } as u64);
    let mut p = *plan(v);
    let s = p.shape;
    p.q = mem;
    p.dq = mem.offset(128);
    p.factor = mem.offset(256);
    p.moment = mem.offset(384);
    p.adjoint = mem.offset(768);
    p.g = mem.offset(1152);
    p.dg = p.g.offset(32 * TILE);
    p.y = p.dg.offset(32 * TILE);
    p.coef = p.raw.offset(s.types * s.network() + 1);

    let i = v.begin + row;
    let active = p.active(row);
    let degree = p.retained(v, row);
    let t = thread::threadIdx_x() as usize;
    let mut base = 0;
    while base < degree {
        let count = (degree - base).min(TILE);
        if t < count {
            expand(&p, row, base + t, active, t);
        }
        thread::sync_threads();
        if t < s.nr {
            let mut q = if base == 0 { 0. } else { p.q.get(t) };
            for k in 0..count {
                q += p.g.get(t * TILE + k);
            }
            p.q.set(t, q);
        }
        let mut h = t;
        while h < s.na * s.nc {
            let start = (s.nr + h / s.nc) * TILE;
            let mut value = if base == 0 { 0. } else { p.moment.get(h) };
            for k in 0..active.saturating_sub(base).min(TILE) {
                let y = p.y.get(k * s.nc + h % s.nc);
                value = y.mul_add(p.g.get(start + k), value);
            }
            p.moment.set(h, value);
            h += BLOCK;
        }
        thread::sync_threads();
        base += TILE;
    }

    // The bias alone can request an accurate energy for an isolated
    // center. No tile initialized the shared descriptors in that case.
    if degree == 0 {
        if t < s.inputs {
            p.q.set(t, 0.);
        }
    } else if t < s.na && s.nc != 0 {
        bands::channel::<f64, false, 6>(s, t, p.moment.offset(t * s.nc), p.q, p.adjoint.offset(t));
    }
    thread::sync_threads();
    let weights = v.atom.get(i).species * s.network();
    if t < s.hidden {
        let neuron = weights + t * s.inputs;
        let mut x = 0.;
        for j in 0..s.inputs {
            x = p.raw.get(neuron + j).mul_add(p.q.get(j), x);
        }
        let bias = weights + s.inputs * s.hidden + t;
        let y = math::tanh(x - p.raw.get(bias));
        let out = p.raw.get(bias + s.hidden);
        p.factor.set(t, out * (1. - y * y));
        if need >= 2 {
            p.activation.set(row * s.hidden + t, y * out);
        }
    }
    if !derivatives || degree == 0 {
        return;
    }
    thread::sync_threads();
    if t < s.inputs {
        let mut dx = 0.;
        for j in 0..s.hidden {
            dx = p
                .raw
                .get(weights + j * s.inputs + t)
                .mul_add(p.factor.get(j), dx);
        }
        p.dq.set(t, dx);
    }
    thread::sync_threads();
    if t < s.na && s.nc != 0 {
        bands::channel::<f64, true, 6>(s, t, p.moment.offset(t * s.nc), p.dq, p.adjoint.offset(t));
    }
    thread::sync_threads();

    // Each column still holds the last bond that used it, even when
    // the final tile was partial. Visit that bond first and recompute
    // only the earlier ones. No lane reads another lane's column here.
    if t >= TILE || t >= degree {
        return;
    }
    let span = p.row.get(row);
    let local = Row {
        start: 0,
        pitch: TILE,
    };
    let mut pos = base - TILE + t;
    if pos >= degree {
        pos -= TILE;
    }
    loop {
        if pos + TILE < degree {
            expand(&p, row, pos, active, t);
        }
        let slot = span.start + edge(&p, span, pos, active).edge as usize;
        let count = if pos < active { active } else { 0 };
        let force = gradient::<24>(&p, 0, local, t, t, count, p.bond(slot));
        p.gradient.set(slot, force);
        if pos < TILE {
            break;
        }
        pos -= TILE;
    }
}
