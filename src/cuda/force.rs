//! Central rows are disjoint across ranks. A directed row includes both
//! signs of self images. A canonical direction owns the full energy/virial.
use super::{geometry::*, storage::*};
use crate::{
    Vec3,
    geometry::{add, direction, dot, mul},
};
use cuda_device::{thread, warp};

#[inline(always)]
pub(super) fn index() -> usize {
    thread::blockIdx_x() as usize * thread::blockDim_x() as usize + thread::threadIdx_x() as usize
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
pub(super) fn append(v: &View, i: usize, j: usize, image: Vec3, k: usize) {
    if k < v.stride {
        v.edge
            .set((i - v.begin) * v.stride + k, Edge { j, shift: image });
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
                    let cutoff = super::nep::radius(v, i, j);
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

/// Classify ordinary rows without bringing any integer expansion
/// arrays into this kernel. On uncertainty, discard the entire partial row
/// and let the next kernel replay it in the same order. No host poll.
pub(super) fn candidate_rows(v: &View) {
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
    let mut base = 0;
    let mut replay = false;
    while base < v.n {
        let j = base + lane;
        let mut image = [0.; 3];
        let mut active = false;
        if j < v.n && i != j {
            let b = v.p.get(j);
            let mut d = crate::geometry::sub(b, a);
            let far = |k: usize| d[k].abs() > limit && d[k].abs() < outer[k];
            if !(far(0) || far(1) || far(2)) {
                let span = maxabs(d);
                let r = super::nep::radius(v, i, j) + v.skin;
                let mut bound = r;
                if span >= half {
                    for k in 0..3 {
                        // Ties are outside the padded half-cell guard.
                        image[k] = (-d[k] * c.inv[k][k]).round_ties_even();
                        d[k] += h[k] * image[k];
                    }
                    replay |= maxabs(image) > 8.;
                    bound = bound
                        .max(maxabs(a))
                        .max(maxabs(b))
                        .max(maxabs(h) * maxabs(image));
                }
                let d2 = d[2].mul_add(d[2], d[1].mul_add(d[1], d[0] * d[0]));
                let r2 = r * r;
                let e = 32. * f64::EPSILON * bound;
                replay |=
                    !d2.is_normal() || !r2.is_normal() || (d2 - r2).abs() <= (8. * r + 4. * e) * e;
                active = d2 < r2;
            }
        }
        let mask = warp::ballot_sync(u32::MAX, active);
        if active {
            append(
                v,
                i,
                j,
                image,
                count + (mask & warp::lanemask_lt()).count_ones() as usize,
            );
        }
        count += mask.count_ones() as usize;
        base += 32;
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

pub(super) fn build(v: &View, screened: bool) {
    if !rebuilding(v) {
        return;
    }
    let cell = v.cell.get(0);
    let radius = cell.cutoff;
    if cell.single != 0 {
        // One warp compacts a row in input order without any atomics.
        let i = v.begin + index() / 32;
        if i >= v.end || (screened && v.degree.get(i) != REPLAY) {
            return;
        }
        let a = v.p.get(i);
        let lane = warp::lane_id() as usize;
        let mut count = 0;
        let mut base = 0;
        while base < v.n {
            let j = base + lane;
            let mut image = [0.; 3];
            let mut active = false;
            if j < v.n && i != j {
                let b = v.p.get(j);
                image = nearest(&cell, a, b, radius + v.skin);
                active = within(&cell, a, b, image, super::nep::radius(v, i, j), v.skin);
            }
            let mask = warp::ballot_sync(u32::MAX, active);
            if active {
                append(
                    v,
                    i,
                    j,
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
    let i = v.begin + index() / 32;
    if i >= v.end || (screened && v.degree.get(i) != REPLAY) {
        return;
    }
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
            let mut first = [0.; 3];
            let mut last = [0.; 3];
            if j < v.n {
                let b = v.p.get(j);
                let radius_ij = super::nep::radius(v, i, j);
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
                                    append(v, i, j, image, (offset + size) as usize);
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
                    append(v, i, j, first, offset as usize);
                }
                if size == 2 {
                    append(v, i, j, last, offset as usize + 1);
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
fn law<const LJ: bool>(p: [f64; 4], d: Vec3) -> (f64, Vec3) {
    if p[0] == 0. {
        return (0., [0.; 3]);
    }
    let d2 = dot(d, d);
    if LJ {
        let t = p[1] / d2;
        let t3 = t * t * t;
        let g = (t * t3) * (p[2] - 2. * p[2] * t3);
        if g.is_finite() && d2.is_normal() {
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
        let (r, unit) = if d2 < f64::MIN_POSITIVE {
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
    a.j < j
        || (a.j == j
            && (a.shift[0] < image[0]
                || (a.shift[0] == image[0]
                    && (a.shift[1] < image[1]
                        || (a.shift[1] == image[1] && a.shift[2] < image[2])))))
}

/// Find the reverse edge in a complete, lexicographically ordered
/// row. Pair forces use only local rows. NEP waits for the peer join.
#[inline(always)]
pub(super) fn reverse_slot(rank: &View, i: usize, edge: Edge) -> Option<usize> {
    let base = (edge.j - rank.begin) * rank.stride;
    let image = mul(edge.shift, -1.);
    let count = rank.degree.get(edge.j) as usize;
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
    if lo < count {
        let e = rank.edge.get(base + lo);
        if e.j == i && e.shift == image {
            return Some(lo);
        }
    }
    None
}

// On this rank the lower index writes both signed forces. For a
// cross-rank pair each side computes just its own directed force.
// Self images have zero net force and still occupy their usual slots.
#[inline(always)]
fn deposit(v: &View, i: usize, t: usize, edge: Edge, force: Vec3) {
    let slots = Array::<Exchange>::at(v.exchange);
    let mut reverse = 0;
    if i < edge.j && edge.j < v.end {
        reverse = if v.root.get(REBUILD) != 0 || v.flags.get(MAPPED) == 0 {
            let Some(k) = reverse_slot(v, i, edge) else {
                v.fail(BAD_REVERSE);
                return;
            };
            (edge.j - v.begin) * v.stride + k
        } else {
            slots.get(t).reverse
        };
        slots.set(
            reverse,
            Exchange {
                force: mul(force, -1.),
                reverse: 0,
            },
        );
    }
    slots.set(t, Exchange { force, reverse });
}

#[inline(always)]
fn reuse(v: &View, i: usize, lane: usize) -> bool {
    let slots = Array::<Exchange>::at(v.exchange);
    let mut k = lane;
    let mut f = [0.; 3];
    while k < v.degree.get(i) as usize {
        f = add(f, slots.get((i - v.begin) * v.stride + k).force);
        k += 32;
    }
    let total = [sum(f[0]), sum(f[1]), sum(f[2])];
    // An unresolved edge is stored as NaN. Fall through to the exact
    // law for the complete row, retaining the original summation order.
    if warp::any_sync(u32::MAX, lane == 0 && !finite(total)) {
        return false;
    }
    if lane == 0 {
        v.f.set(i, total);
    }
    true
}

/// The first pass of a screened force evaluation gives the exact
/// kernel only unresolved rows. Both passes use the same summation
/// order. The order array is free outside an edit plan or output gather.
#[inline(always)]
pub(super) fn pair<const LJ: bool, const QUICK: bool>(v: &View, need: u32, screened: bool) {
    if v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    let i = v.begin + index() / 32;
    if i >= v.end {
        return;
    }
    let lane = warp::lane_id() as usize;
    if !QUICK {
        if v.exchange != 0 {
            // Only the preceding screen reads this flag. Invalidate the
            // map on a full rebuild and defer its construction until
            // the next screen. Other full evaluations leave it alone.
            if i == v.begin && lane == 0 && (screened || v.root.get(REBUILD) != 0) {
                v.flags.set(MAPPED, u32::from(screened));
            }
            if screened && reuse(v, i, lane) {
                return;
            }
        } else if screened && v.order.get(i) == 0 {
            return;
        }
    }
    let a = v.p.get(i);
    let cell = v.cell.get(0);
    let mut k = lane;
    let coefficients = v.pair.get(0);
    let mut retry = false;
    let mut force = [0.; 3];
    let mut energy = 0.;
    let mut virial = [[0.; 3]; 3];
    while k < v.degree.get(i) as usize {
        let edge = v.edge.get((i - v.begin) * v.stride + k);
        let share = QUICK && v.exchange != 0;
        if share && edge.j < i && edge.j >= v.begin {
            k += 32;
            continue;
        }
        let mut stored = [0.; 3];
        if share {
            retry = false;
        }
        let b = v.p.get(edge.j);
        let (inside, d) = if QUICK {
            if let Some(hit) = screen::<true>(&cell, a, b, edge.shift, v.model.cutoff, 0.) {
                hit
            } else {
                retry = true;
                (false, [0.; 3])
            }
        } else {
            interaction::<true>(&cell, a, b, edge.shift, v.model.cutoff, 0.)
        };
        if inside {
            if maxabs(d) == 0. {
                v.fail(OVERLAP);
            } else {
                let (u, f) = law::<LJ>(coefficients, d);
                if i != edge.j {
                    if share {
                        stored = f;
                    } else {
                        force = add(force, f);
                    }
                }
                let [x, y, z] = edge.shift;
                let unique = i < edge.j
                    || (i == edge.j && (x > 0. || (x == 0. && (y > 0. || (y == 0. && z > 0.)))));
                if need >= 2 && unique {
                    energy += u;
                }
                if need >= 3 && unique {
                    for r in 0..3 {
                        for c in 0..3 {
                            virial[r][c] -= d[r] * f[c];
                        }
                    }
                }
            }
        }
        if share {
            let value = if retry { [f64::NAN; 3] } else { stored };
            let t = (i - v.begin) * v.stride + k;
            deposit(v, i, t, edge, value);
        }
        k += 32;
    }
    if QUICK && v.exchange != 0 {
        return;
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
        v.f.set(i, total);
        if need >= 2 {
            v.site.set(i, Site { energy, virial });
        }
    }
}
