//! Central rows are disjoint across ranks. A directed row includes both
//! signs of self images. A canonical direction owns the full energy/virial.
use super::{geometry::*, storage::*};
use crate::{
    Vec3,
    geometry::{add, direction, dot, mul},
};
use cuda_device::{thread, warp};
pub(super) mod slabs;

#[inline(always)]
pub(super) fn index() -> usize {
    thread::blockIdx_x() as usize * thread::blockDim_x() as usize + thread::threadIdx_x() as usize
}

/// Row number for launches that spread a single row across many lanes.
#[inline(always)]
pub(super) fn environment() -> usize {
    thread::blockIdx_y() as usize + thread::gridDim_y() as usize * thread::blockIdx_z() as usize
}

#[inline(always)]
pub(super) fn sum(mut x: f64) -> f64 {
    x += warp::shuffle_down_f64_sync(u32::MAX, x, 16);
    x += warp::shuffle_down_f64_sync(u32::MAX, x, 8);
    x += warp::shuffle_down_f64_sync(u32::MAX, x, 4);
    x += warp::shuffle_down_f64_sync(u32::MAX, x, 2);
    x += warp::shuffle_down_f64_sync(u32::MAX, x, 1);
    x
}

#[inline(always)]
pub(super) fn append(v: &View, i: usize, j: usize, pair: u32, image: Vec3, k: usize) {
    if k < v.stride {
        v.edge.set(
            (i - v.begin) * v.stride + k,
            Edge {
                target: j as u32,
                pair,
                shift: image,
            },
        );
    }
}

#[inline(always)]
pub(super) fn complete(v: &View, i: usize, count: usize) {
    if v.model.family == 2 {
        super::nep::reserve(v, i - v.begin, count);
    }
    v.degree.set(i, count as u32);
    if count > v.stride {
        v.flags.raise(REQUIRED, count as u32);
    }
    v.reference.set(i, v.p.get(i));
}

#[inline(always)]
fn rebuilding(v: &View) -> bool {
    // Only the single-device launch can consult the mutable failure
    // word here. Other ranks may already have reached the force kernels.
    !v.failed() && v.root.get(REBUILD) != 0 && (v.ranks != 1 || v.flags.get(ERROR) == 0)
}

// No admitted system can have this many images of one center.
const REPLAY: u32 = u32::MAX;

// If every slab is narrower than one period, its only possible
// integer is the nearest integer to its center. As in images(), use
// the full search for distant translations or an uncertain cutoff.
fn single_candidates(v: &View, c: &Cell, i: usize) {
    use crate::geometry::{INVERSE_PAD, sub};
    let axis = c.inv.map(|r| dot(r, r).sqrt());
    let norm = maxabs(axis);
    // Upper-bound slab() on all axes. The dot with abs(d) is at
    // most sqrt(3) * norm * maxabs(d). For |center| <= 1024 and
    // defect <= 1e-10, the remaining inverse pad at width < 1/2
    // is bounded by 2048 * defect. Round both contributions out.
    let limit =
        (c.cutoff + v.skin) * norm * (1. + 2. * INVERSE_PAD) + 2. * INVERSE_PAD + 2048. * c.defect;
    let a = v.p.get(i);
    let mut count = 0;
    let mut base = 0;
    let lane = warp::lane_id() as usize;
    let mut retry = c.defect > 1e-10 || limit >= 0.5;
    while base < v.n && !warp::any_sync(u32::MAX, retry) {
        let j = base + lane;
        let mut pair = 0;
        let mut active = false;
        let mut image = [0.; 3];
        if j < v.n && i != j {
            let b = v.p.get(j);
            let d = sub(b, a);
            // The pad allows for three products and two additions on
            // each axis. A fused pair reduces roundoff and instruction
            // count. A half-integer cannot pass the narrow slab test.
            let center = c
                .inv
                .map(|r| -r[2].mul_add(d[2], r[1].mul_add(d[1], r[0] * d[0])));
            let width = limit + 4. * INVERSE_PAD * norm * maxabs(d);
            if !finite(center) || maxabs(center) > 1024. || width >= 0.5 {
                retry = true;
            } else {
                image = center.map(f64::round_ties_even);
                if maxabs(sub(image, center)) <= width {
                    let cutoff;
                    (cutoff, pair) = super::nep::radius_and_pair(v, i, j);
                    if let Some(yes) = screen_list(c, a, b, image, cutoff, v.skin) {
                        active = yes;
                    } else {
                        retry = true;
                    }
                }
            }
        }
        let mask = warp::ballot_sync(u32::MAX, active);
        if active {
            append(
                v,
                i,
                j,
                pair,
                image,
                count + (mask & warp::lanemask_lt()).count_ones() as usize,
            );
        }
        count += mask.count_ones() as usize;
        base += 32;
    }
    let retry = warp::any_sync(u32::MAX, retry);
    if lane == 0 {
        if retry {
            v.degree.set(i, REPLAY);
        } else {
            complete(v, i, count);
        }
    }
}

// On magnitudes the upper word preserves order except for ties.
// Only reject entire words strictly inside the open exclusion band.
#[inline(always)]
fn high(x: f64) -> u32 {
    (x.abs().to_bits() >> 32) as u32
}

#[inline(always)]
fn peak(v: Vec3) -> u32 {
    high(v[0]).max(high(v[1])).max(high(v[2]))
}

#[inline(always)]
fn excluded(d: f64, inner: f64, outer: f64) -> bool {
    let first = high(inner) + 1;
    high(d).wrapping_sub(first) < high(outer).saturating_sub(first)
}

#[inline(always)]
fn uncertain(d2: f64, r: f64, r2: f64, bound: u32) -> bool {
    let normal = |x: u32| (x >> 20).wrapping_sub(1) < 2046;
    let a = high(d2);
    let b = high(r2);
    // If the coordinate bound is more than 16 exponent steps
    // above r, use the general test. Otherwise bound/r < 2^17.
    // Thus e/r < 2^-30 and the squared-distance ambiguity is less
    // than 2^-26 r². A gap of two high words spans at least one
    // complete word, over 2^-22 r² even across a binade boundary.
    // For neighboring words round the bound out before using it.
    let near = a.abs_diff(b) <= 1 && {
        let upper = f64::from_bits((u64::from(bound) + 1) << 32);
        let e = upper * (32. * f64::EPSILON);
        (d2 - r2).abs().to_bits() <= ((8. * r + 4. * e) * e).to_bits()
    };
    !normal(a) | !normal(b) | (bound > high(r) + (16 << 20)) | near
}

/// Classify ordinary rows without bringing any integer expansion
/// arrays into this kernel. On uncertainty, discard the entire partial row
/// and let the next kernel replay it in the same order. No host poll.
pub(super) fn candidate_rows<const INDEXED: bool>(v: &View) {
    let i = v.begin + index() / 32;
    if i >= v.end || !rebuilding(v) {
        return;
    }
    let c = v.cell.get(0);
    if c.single == 0 {
        return single_candidates(v, &c, i);
    }
    let lane = warp::lane_id() as usize;
    let h = [c.h[0][0], c.h[1][1], c.h[2][2]];
    let half = 0.5 * h[0].abs().min(h[1].abs()).min(h[2].abs());
    let limit = (c.cutoff + v.skin) * (1. + 4. * f64::EPSILON);
    // With at most eight periods of translation, the fractional error
    // is bounded by the inverse residual and the subtraction and product
    // roundoff. If this could change an in-range image, use the full test.
    if limit >= half * (1. - 64. * c.defect) {
        if lane == 0 {
            v.degree.set(i, REPLAY);
        }
        return;
    }
    // A component in (limit, |h| - limit) is far from every
    // periodic copy. Round both limits away from the rejection band.
    let outer = h.map(|x| (x.abs() - limit) * (1. - 4. * f64::EPSILON));
    let a = v.p.get(i);
    let mut count = 0;
    let mut candidates = slabs::Candidates::<INDEXED>::new(v, i);
    let mut replay = false;
    while let Some((j, admitted)) = candidates.next(lane) {
        let mut image = [0.; 3];
        let mut pair = 0;
        let mut active = false;
        if admitted && j < v.n && i != j {
            let b = v.p.get(j);
            let mut d = crate::geometry::sub(b, a);
            let far = |k: usize| excluded(d[k], limit, outer[k]);
            if !(far(0) || far(1) || far(2)) {
                let span = peak(d);
                let cutoff;
                (cutoff, pair) = super::nep::radius_and_pair(v, i, j);
                let r = cutoff + v.skin;
                let mut bound = high(r);
                if span >= high(half) {
                    for k in 0..3 {
                        // Ties are outside the padded half-cell guard.
                        image[k] = (-d[k] * c.inv[k][k]).round_ties_even();
                        d[k] = h[k].mul_add(image[k], d[k]);
                    }
                    // Integer images through eight are distinguishable
                    // in the top word. Bound the shift by eight periods.
                    replay |= peak(image) > high(8.);
                    bound = bound.max(peak(a)).max(peak(b)).max(peak(h) + (3 << 20));
                }
                let d2 = d[2].mul_add(d[2], d[1].mul_add(d[1], d[0] * d[0]));
                let r2 = r * r;
                replay |= uncertain(d2, r, r2, bound);
                active = d2.to_bits() < r2.to_bits();
            }
        }
        let mask = warp::ballot_sync(u32::MAX, active);
        if active {
            append(
                v,
                i,
                j,
                pair,
                image,
                count + (mask & warp::lanemask_lt()).count_ones() as usize,
            );
        }
        count += mask.count_ones() as usize;
    }
    let retry = warp::any_sync(u32::MAX, replay);
    if lane == 0 {
        if retry {
            v.degree.set(i, REPLAY);
        } else {
            complete(v, i, count);
        }
    }
}

/// With no skin, the warp building a pair row can screen it immediately.
/// Only publish a force here. A different row may still request a larger
/// list, so the kick must wait for the capacity and exact-image passes.
pub(super) fn slab_pair<const LJ: bool>(v: &View) {
    let i = v.begin + index() / 32;
    if i >= v.end || v.failed() {
        return;
    }
    let lane = warp::lane_id() as usize;
    if lane == 0 {
        v.order.set(i, 1);
    }
    if !rebuilding(v) {
        return;
    }
    candidate_rows::<true>(v);
    // The row and degree have writers in this warp only. Other warps
    // can still raise REQUIRED. Use the local degree, including REPLAY.
    warp::sync_mask(u32::MAX);
    let degree = v.degree.get(i) as usize;
    if degree > v.stride {
        return;
    }
    let a = v.p.get(i);
    let weights = v.pair.get(0);
    let mut force = [0.; 3];
    let mut retry = false;
    let mut k = lane;
    while k < degree {
        let edge = v.edge.get((i - v.begin) * v.stride + k);
        let b = v.p.get(edge.j());
        if let Some((inside, d, d2)) =
            screen_force(v.force_cell(), a, b, edge.shift, v.model.cutoff)
        {
            if inside && i != edge.j() {
                force = add(force, law::<LJ, true>(weights, d, d2).1);
            }
        } else {
            retry = true;
        }
        k += 32;
    }
    if warp::any_sync(u32::MAX, retry) {
        return;
    }
    let total = force.map(sum);
    if lane == 0 && finite(total) {
        v.f.set(i, total);
        v.order.set(i, 0);
    }
}

pub(super) fn build(v: &View, screened: bool) {
    if !rebuilding(v) {
        return;
    }
    // Invalidate both halves of a compact pair list before any
    // screened force launch, including when every row is ready.
    // The following force pass can be an unscreened full sample.
    if v.exchange != 0 && index() == 0 {
        v.flags.set(MAPPED, 0);
        v.flags.set(PAIRS, 0);
    }
    // A successful screen already published this row. Skip even the
    // cell load unless the warp has work in this pass.
    let i = v.begin + index() / 32;
    if i >= v.end || (screened && v.degree.get(i) != REPLAY) {
        return;
    }
    let cell = v.cell.get(0);
    let radius = cell.cutoff;
    if cell.single != 0 {
        // One warp compacts a row in input order without any atomics.
        let a = v.p.get(i);
        let lane = warp::lane_id() as usize;
        let mut count = 0;
        let mut base = 0;
        while base < v.n {
            let j = base + lane;
            let mut image = [0.; 3];
            let mut pair = 0;
            let mut active = false;
            if j < v.n && i != j {
                let b = v.p.get(j);
                image = nearest(&cell, a, b, radius + v.skin);
                let cutoff;
                (cutoff, pair) = super::nep::radius_and_pair(v, i, j);
                active = within(&cell, a, b, image, cutoff, v.skin);
            }
            let mask = warp::ballot_sync(u32::MAX, active);
            if active {
                append(
                    v,
                    i,
                    j,
                    pair,
                    image,
                    count + (mask & warp::lanemask_lt()).count_ones() as usize,
                );
            }
            count += mask.count_ones() as usize;
            base += 32;
        }
        if lane == 0 {
            complete(v, i, count);
        }
        return;
    }
    // One lane enumerates the translations of one neighbor. A prefix
    // sum preserves (j, x, y, z) order, including both self-image signs,
    // so the reverse NEP edge search is independent of warp scheduling.
    let lane = warp::lane_id();
    let a = v.p.get(i);
    let mut count = 0_u32;
    let mut base = 0;
    while base < v.n {
        let j = base + lane as usize;
        let mut offset = 0;
        let mut copy = false;
        loop {
            let mut size = 0_u32;
            let mut pair = 0;
            let mut first = [0.; 3];
            let mut last = [0.; 3];
            if j < v.n {
                let b = v.p.get(j);
                let radius_ij;
                (radius_ij, pair) = super::nep::radius_and_pair(v, i, j);
                let range = images(&cell, a, b, radius_ij + v.skin);
                for x in range.lo[0]..=range.hi[0] {
                    for y in range.lo[1]..=range.hi[1] {
                        for z in range.lo[2]..=range.hi[2] {
                            let image = add(range.origin, [x as f64, y as f64, z as f64]);
                            if i == j && maxabs(image) == 0. {
                                continue;
                            }
                            if within(&cell, a, b, image, radius_ij, v.skin) {
                                if copy {
                                    append(v, i, j, pair, image, (offset + size) as usize);
                                } else {
                                    if size == 0 {
                                        first = image;
                                    }
                                    last = image;
                                }
                                size += 1;
                            }
                        }
                    }
                }
            }
            if copy {
                break;
            }
            let mut end = size;
            for k in 0..5 {
                let shift = 1 << k;
                let other = warp::shuffle_up_sync(u32::MAX, end, shift);
                if lane >= shift {
                    end += other;
                }
            }
            offset = count + end - size;
            count += warp::shuffle_sync(u32::MAX, end, 31);
            if size <= 2 {
                if size != 0 {
                    append(v, i, j, pair, first, offset as usize);
                }
                if size == 2 {
                    append(v, i, j, pair, last, offset as usize + 1);
                }
                break;
            }
            // Only high-multiplicity pairs need a second visit.
            copy = true;
        }
        base += 32;
    }
    if lane == 0 {
        complete(v, i, count as usize);
    }
}

pub(super) fn prepare_pair(v: &View) {
    let p = v.model.p;
    let coefficients = if v.model.family == 0 {
        let [epsilon, sigma, _, _] = p;
        let sigma2 = sigma * sigma;
        [4. * epsilon, sigma2, 24. * epsilon / sigma2, sigma]
    } else {
        p
    };
    v.pair.set(0, coefficients);
}

#[inline(always)]
fn law<const LJ: bool, const SCREEN: bool>(p: [f64; 4], d: Vec3, d2: f64) -> (f64, Vec3) {
    if p[0] == 0. {
        return (0., [0.; 3]);
    }
    if SCREEN && !d2.is_normal() {
        return (0., [f64::NAN; 3]);
    }
    if LJ {
        let t = p[1] / d2;
        let t3 = t * t * t;
        let g = (t * t3) * (p[2] - 2. * p[2] * t3);
        // A nonfinite result in a screen retries the complete row.
        if SCREEN || (g.is_finite() && d2.is_normal()) {
            return (p[0] * t3 * (t3 - 1.), mul(d, g));
        }
        // The extra reciprocal in U'/r can overflow even though every
        // Cartesian force component is representable.
        let (r, unit) = direction(d);
        let x = (p[3] / r).powi(6);
        (
            p[0] * x * (x - 1.),
            mul(unit, 6. * p[0] * x * (1. - 2. * x) / r),
        )
    } else {
        let (r, unit) = if !SCREEN && d2 < f64::MIN_POSITIVE {
            direction(d)
        } else {
            let r = d2.sqrt();
            (r, mul(d, 1. / r))
        };
        let x = (p[1] * (p[2] - r)).exp();
        (
            p[0] * x * (x - 2.),
            mul(unit, 2. * p[0] * p[1] * x * (1. - x)),
        )
    }
}

#[inline(always)]
fn earlier(a: Edge, j: usize, image: Vec3) -> bool {
    a.j() < j
        || (a.j() == j
            && (a.shift[0] < image[0]
                || (a.shift[0] == image[0]
                    && (a.shift[1] < image[1]
                        || (a.shift[1] == image[1] && a.shift[2] < image[2])))))
}

// A single-image row has strictly increasing target indices. Keep
// both halves the same length so all lanes with the same row length
// make the same number of probes. In an odd-length row the midpoint
// belongs to both intervals. The caller verifies the final candidate.
#[inline(always)]
fn single_image_candidate(mut count: usize, i: usize, target: impl Fn(usize) -> usize) -> usize {
    let mut lo = 0;
    while count > 1 {
        let half = count / 2;
        let mid = lo + half;
        if target(mid) <= i {
            lo = mid;
        }
        count -= half;
    }
    lo
}

/// Find the reverse edge in a complete, lexicographically ordered
/// row. Pair forces use only local rows. NEP waits for the peer join.
#[inline(always)]
pub(super) fn reverse_slot(rank: &View, i: usize, edge: Edge) -> Option<usize> {
    let base = (edge.j() - rank.begin) * rank.stride;
    let image = mul(edge.shift, -1.);
    let count = rank.degree.get(edge.j()) as usize;
    let lo = if rank.force_cell().single != 0 {
        single_image_candidate(count, i, |k| rank.edge.get(base + k).j())
    } else {
        let mut lo = 0;
        let mut hi = count;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if earlier(rank.edge.get(base + mid), i, image) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    };
    if lo < count {
        let e = rank.edge.get(base + lo);
        if e.j() == i && e.shift == image {
            return Some(lo);
        }
    }
    None
}

/// Store aligned XY vectors followed by the Z components, then
/// pairs of slot indices. The rank can reuse this allocation for
/// any live extent within its capacity after rebuilding the list.
#[inline(always)]
fn capacity(v: &View) -> usize {
    (v.end - v.begin) * v.stride
}

#[inline(always)]
fn descriptor(v: &View, n: usize) -> Array<u64> {
    Array::at(v.exchange + (capacity(v) * 24 + n * 8) as u64)
}

#[inline(always)]
fn store_force(v: &View, t: usize, f: Vec3) {
    Array::<ForceXY>::at(v.exchange).set(t, ForceXY([f[0], f[1]]));
    Array::<f64>::at(v.exchange).set(2 * capacity(v) + t, f[2]);
}

#[inline(always)]
fn slot_force(v: &View, t: usize) -> Vec3 {
    let [x, y] = Array::<ForceXY>::at(v.exchange).get(t).0;
    [x, y, Array::<f64>::at(v.exchange).get(2 * capacity(v) + t)]
}

/// The first screened pass retains one entry per local pair in
/// increasing atom orientation. Cross-rank and self images have
/// one entry per direction. No descriptor order is required.
#[inline(always)]
fn remember(v: &View, slot: usize, reverse: u32) {
    let n = v.flags.reserve(PAIRS, 1);
    descriptor(v, n as usize).set(0, (u64::from(reverse) << 32) | slot as u64);
}

/// Only the rank owning a row reads or writes its force slots.
/// A NaN requests a retry with the full law in each affected row.
#[inline(always)]
fn exchange<const LJ: bool>(v: &View) {
    let row = environment();
    let lane = index();
    if row >= v.end - v.begin || lane >= v.stride {
        return;
    }
    let index = row * v.stride + lane;
    // Initial stride 64 and all resize strides are powers of two.
    let center = |t: u32| v.begin + (t >> v.stride.trailing_zeros()) as usize;
    let (slot, reverse, i, edge) = if v.flags.get(MAPPED) == 0 {
        let i = v.begin + row;
        if lane >= v.degree.get(i) as usize {
            return;
        }
        let edge = v.edge.get(index);
        if edge.j() >= v.begin && edge.j() < i {
            return;
        }
        let mut reverse = u32::MAX;
        if i < edge.j() && edge.j() < v.end {
            let Some(k) = reverse_slot(v, i, edge) else {
                v.fail(BAD_REVERSE);
                return;
            };
            reverse = ((edge.j() - v.begin) * v.stride + k) as u32;
        }
        remember(v, index, reverse);
        (index, reverse, i, edge)
    } else {
        if index >= v.flags.get(PAIRS) as usize {
            return;
        }
        let pair = descriptor(v, index).get(0);
        let t = pair as u32;
        (
            t as usize,
            (pair >> 32) as u32,
            center(t),
            v.edge.get(t as usize),
        )
    };
    let hit = screen_force(
        v.force_cell(),
        v.p.get(i),
        v.p.get(edge.j()),
        edge.shift,
        v.model.cutoff,
    );
    let f = match hit {
        None => [f64::NAN; 3],
        Some((true, d, d2)) if i != edge.j() => law::<LJ, true>(v.pair.get(0), d, d2).1,
        Some(_) => [0.; 3],
    };
    store_force(v, slot, f);
    if reverse != u32::MAX {
        store_force(v, reverse as usize, mul(f, -1.));
    }
}

#[inline(always)]
fn publish(v: &View, i: usize, total: Vec3, kick: Option<bool>) {
    v.f.set(i, total);
    if let Some(kinetic) = kick {
        super::dynamics::kick_at(v, i, total, kinetic);
    }
}

#[inline(always)]
fn reuse(v: &View, i: usize, lane: usize, kick: Option<bool>) -> bool {
    let mut k = lane;
    let mut f = [0.; 3];
    while k < v.degree.get(i) as usize {
        f = add(f, slot_force(v, (i - v.begin) * v.stride + k));
        k += 32;
    }
    let total = [sum(f[0]), sum(f[1]), sum(f[2])];
    // An unresolved edge is stored as NaN. Fall through to the exact
    // law for the complete row, retaining the original summation order.
    if warp::any_sync(u32::MAX, lane == 0 && !finite(total)) {
        return false;
    }
    if lane == 0 {
        publish(v, i, total, kick);
    }
    true
}

/// Keep the observable level constant inside the pair loop. The
/// sampled paths screen each image inline and also need kinetic energy.
#[inline(always)]
pub(super) fn sample_kick<const LJ: bool>(v: &View, need: u32) {
    match need {
        2 => pair::<LJ, false>(v, 2, false, Some(true)),
        _ => pair::<LJ, false>(v, 3, false, Some(true)),
    }
}

/// The first pass of a screened force evaluation gives the exact
/// kernel only unresolved rows. Both passes use the same summation
/// order. The order array is free outside an edit plan or output gather.
#[inline(always)]
pub(super) fn pair<const LJ: bool, const QUICK: bool>(
    v: &View,
    need: u32,
    screened: bool,
    kick: Option<bool>,
) {
    if v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    if QUICK && v.exchange != 0 {
        return exchange::<LJ>(v);
    }
    let i = v.begin + index() / 32;
    if i >= v.end {
        return;
    }
    let lane = warp::lane_id() as usize;
    if !QUICK {
        if v.exchange != 0 {
            // The preceding screen finished all descriptor writes.
            if screened && i == v.begin && lane == 0 {
                v.flags.set(MAPPED, 1);
            }
            if screened && reuse(v, i, lane, kick) {
                return;
            }
        } else if screened && v.order.get(i) == 0 {
            if lane == 0
                && let Some(kinetic) = kick
            {
                super::dynamics::kick_at(v, i, v.f.get(i), kinetic);
            }
            return;
        }
    }
    let a = v.p.get(i);
    let cell = v.force_cell();
    let mut k = lane;
    let coefficients = v.pair.get(0);
    let mut retry = false;
    let mut force = [0.; 3];
    let mut energy = 0.;
    let mut virial = [[0.; 3]; 3];
    while k < v.degree.get(i) as usize {
        let edge = v.edge.get((i - v.begin) * v.stride + k);
        let b = v.p.get(edge.j());
        // Energy and virial steps have no preceding screen. Apply
        // the same bounds here and resolve uncertainty edge by edge.
        // The separate screen must instead retry the whole row.
        let (inside, d, d2) = if (QUICK || need >= 2)
            && let Some(hit) = screen_force(cell, a, b, edge.shift, v.model.cutoff)
        {
            hit
        } else if QUICK {
            retry = true;
            (false, [0.; 3], 0.)
        } else {
            let (inside, d) = interaction::<true>(cell, a, b, edge.shift, v.model.cutoff, 0.);
            (inside, d, dot(d, d))
        };
        if inside {
            if maxabs(d) == 0. {
                v.fail(OVERLAP);
            } else {
                let (u, f) = law::<LJ, false>(coefficients, d, d2);
                if i != edge.j() {
                    force = add(force, f);
                }
                let [x, y, z] = edge.shift;
                let unique = i < edge.j()
                    || (i == edge.j() && (x > 0. || (x == 0. && (y > 0. || (y == 0. && z > 0.)))));
                if need >= 2 && unique {
                    energy += u;
                }
                if need >= 3 && unique {
                    for r in 0..3 {
                        for c in 0..3 {
                            virial[r][c] = (-d[r]).mul_add(f[c], virial[r][c]);
                        }
                    }
                }
            }
        }
        k += 32;
    }
    if QUICK {
        let replay = warp::any_sync(u32::MAX, retry);
        if lane == 0 {
            v.order.set(i, replay as usize);
        }
        if replay {
            return;
        }
    }
    let total = [sum(force[0]), sum(force[1]), sum(force[2])];
    if need >= 2 {
        energy = sum(energy);
    }
    if need >= 3 {
        for row in &mut virial {
            for x in row {
                *x = sum(*x);
            }
        }
    }
    if lane == 0 {
        if !finite(total) {
            v.fail(BAD_FORCE);
        }
        publish(v, i, total, kick);
        if need >= 2 {
            v.site.set(i, Site { energy, virial });
        }
    }
}

#[test]
fn diagonal_candidate_screen_contains_the_fp64_error_interval() {
    // Sweep normal squared cutoffs, including the smallest normal
    // binade. Straddle both the real shell and high-word boundaries.
    for exponent in 512_u64..=1534 {
        for fraction in [0, (1 << 32) - 1, (1 << 52) - 1] {
            let r = f64::from_bits((exponent << 52) + fraction);
            let r2 = r * r;
            for k in [0, 1, 8, 16, 17] {
                let bound = r * f64::from(1 << k);
                let e = bound * (32. * f64::EPSILON);
                let gap = (8. * r + 4. * e) * e;
                for pivot in [r2 - gap, r2, r2 + gap] {
                    let word = f64::from_bits(pivot.to_bits() & (!0_u64 << 32));
                    for x in [pivot, word] {
                        for d2 in [x.next_down(), x, x.next_up()] {
                            if !d2.is_normal() || k > 16 || (d2 - r2).abs() <= gap {
                                assert!(uncertain(d2, r, r2, high(bound)));
                            }
                        }
                    }
                }
            }
            for d2 in [0.75 * r2, 1.25 * r2] {
                assert_eq!(uncertain(d2, r, r2, high(r)), !d2.is_normal());
            }
        }
    }
    for limit in [1_f64, 1.5, 2.] {
        for d in [limit.next_down(), limit, limit.next_up()] {
            for x in [d, -d] {
                assert!(!excluded(x, limit, limit.next_up()));
                assert!(!excluded(x, limit.next_down(), limit));
                if excluded(x, 1., 2.) {
                    assert!(1. < d && d < 2.);
                }
            }
        }
    }
    assert!(excluded(-1.5, 1., 2.));
}

#[test]
fn single_image_search_finds_present_targets_across_row_lengths() {
    // Include empty, odd, warp-sized, padded and sparse rows. The
    // reverse lookup still needs a hit on both the ID and the shift.
    let target = |k: usize| 3 * k + 1;
    for n in 0..=133 {
        for i in 0..=target(n) {
            let k = single_image_candidate(n, i, |k| {
                assert!(k < n);
                target(k)
            });
            assert_eq!(k < n && target(k) == i, i % 3 == 1 && i < target(n));
        }
    }
}
