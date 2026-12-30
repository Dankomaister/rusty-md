//! A region program is a postorder tree with explicit links to parents.
//! Boolean evaluation short-circuits. Only periodic nodes need per-row
//! state, for the current lattice image and their enclosing translation.
pub(super) mod enclosure;
use super::{force::index, geometry::*, query::Table, storage::*};
use crate::{
    Tensor, Vec3, exact,
    geometry::{INVERSE_PAD, add, cross, dot, mul, sub},
    positive,
};
use cuda_core::DeviceCopy;
use cuda_device::{thread, warp};

pub(crate) const BLOCK: u32 = 1;
pub(crate) const CONE: u32 = 2;
pub(crate) const CYLINDER: u32 = 3;
pub(crate) const ELLIPSOID: u32 = 4;
pub(crate) const PLANE: u32 = 5;
pub(crate) const PRISM: u32 = 6;
pub(crate) const SPHERE: u32 = 7;
pub(crate) const UNION: u32 = 8;
pub(crate) const INTERSECT: u32 = 9;
pub(crate) const DIFFERENCE: u32 = 10;
pub(crate) const COMPLEMENT: u32 = 11;
pub(crate) const PERIODIC: u32 = 12;

pub(super) const REGION: u32 = 120;
pub(super) const UNBOUNDED: u32 = 140;
pub(super) const BAD_RANGE: u32 = 141;
pub(super) const TOO_MANY: u32 = 142;

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(crate) struct Spec {
    pub code: u32,
    pub guard: u32,
    pub a: usize,
    pub b: usize,
    pub parent: usize,
    pub period: usize,
    pub p: [f64; 12],
    pub register: [usize; 12],
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Shape {
    pub lo: Vec3,
    pub hi: Vec3,
    pub p: [f64; 12],
    pub inverse: Tensor,
    pub volume: f64,
    pub guard: [f64; 2],
    pub repeats: usize,
    pub pieces: [usize; 2],
}

impl Shape {
    pub fn xyz(&self, k: usize) -> Vec3 {
        [self.p[k], self.p[k + 1], self.p[k + 2]]
    }
    pub fn edges(&self) -> Tensor {
        [self.xyz(3), self.xyz(6), self.xyz(9)]
    }
    pub fn bounded(&self) -> bool {
        finite(self.lo) && finite(self.hi)
    }
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Cursor {
    saved: Vec3,
    lo: [i64; 3],
    hi: [i64; 3],
    n: [i64; 3],
}

impl Cursor {
    pub fn image(&self) -> Vec3 {
        self.n.map(|x| x as f64)
    }
    pub fn next(&mut self) -> bool {
        for k in (0..3).rev() {
            if self.n[k] < self.hi[k] {
                self.n[k] += 1;
                return true;
            }
            self.n[k] = self.lo[k];
        }
        false
    }
}

fn bounds(c: Vec3, r: Vec3) -> (Vec3, Vec3) {
    use crate::spatial::region::upper_sum;
    (
        std::array::from_fn(|k| -upper_sum(-c[k], r[k])),
        std::array::from_fn(|k| upper_sum(c[k], r[k])),
    )
}

fn resolve(t: &Table, spec: Spec) -> Shape {
    let mut s = Shape {
        p: spec.p,
        lo: [f64::NEG_INFINITY; 3],
        hi: [f64::INFINITY; 3],
        ..Shape::default()
    };
    for (x, k) in s.p.iter_mut().zip(spec.register) {
        if k != 0 {
            *x = t.values.get(k - 1).float();
        }
    }
    let a = s.xyz(0);
    let b = s.xyz(3);
    let mut valid = finite(a) && finite(b);
    match spec.code {
        BLOCK => {
            s.lo = a;
            s.hi = b;
            valid &= (0..3).all(|k| a[k] < b[k]);
        }
        SPHERE => {
            valid &= positive(b[0]) && positive(b[0] * b[0]);
            (s.lo, s.hi) = bounds(a, [b[0]; 3]);
        }
        ELLIPSOID => {
            valid &= b.into_iter().all(positive);
            (s.lo, s.hi) = bounds(a, b);
        }
        CONE | CYLINDER => {
            let r = s.p[6];
            if spec.code == CYLINDER {
                s.p[7] = r;
            }
            let end = s.p[7];
            let axis = sub(b, a);
            valid &= positive(dot(axis, axis)) && r >= 0. && end >= 0. && positive(r + end);
            let (lo, hi) = bounds(a, [r; 3]);
            let (lo2, hi2) = bounds(b, [end; 3]);
            for k in 0..3 {
                s.lo[k] = lo[k].min(lo2[k]);
                s.hi[k] = hi[k].max(hi2[k]);
            }
        }
        PLANE => {
            valid &= positive(dot(b, b));
            for k in 0..3 {
                if b[(k + 1) % 3] == 0. && b[(k + 2) % 3] == 0. {
                    if b[k] > 0. {
                        s.lo[k] = a[k];
                    } else {
                        s.hi[k] = a[k];
                    }
                }
            }
        }
        PRISM => {
            let h = s.edges();
            let cof = [cross(h[1], h[2]), cross(h[2], h[0]), cross(h[0], h[1])];
            let det = dot(h[0], cof[0]);
            let scale = h.into_iter().map(|u| dot(u, u).sqrt()).product::<f64>();
            valid &= det.is_finite() && scale.is_finite() && det.abs() > 1e-12 * scale;
            s.lo = a;
            s.hi = a;
            for e in h {
                for (k, x) in e.into_iter().enumerate() {
                    use crate::spatial::region::upper_sum;
                    s.lo[k] = -upper_sum(-s.lo[k], (-x).max(0.));
                    s.hi[k] = upper_sum(s.hi[k], x.max(0.));
                }
            }
            s.inverse = cof.map(|row| mul(row, 1. / det));
            s.volume = det.abs();
            valid &= s.inverse.into_iter().all(finite);
            let cell = crate::Cell::prepared(h, s.inverse, s.volume);
            let (size, defect) = cell.image_bounds(a.map(f64::abs));
            s.guard = [1., size].map(|extra| {
                let err = 4. * defect + INVERSE_PAD * extra;
                if err <= 0.25 { err } else { f64::INFINITY }
            });
        }
        PERIODIC => {
            let base = t.shapes.get(spec.a);
            if !base.bounded() {
                t.fail(UNBOUNDED);
            }
            s.repeats = 1;
        }
        COMPLEMENT => {
            s.repeats = t.shapes.get(spec.a).repeats;
        }
        _ => {
            let x = t.shapes.get(spec.a);
            let y = t.shapes.get(spec.b);
            s.repeats = x.repeats & y.repeats;
            for k in 0..3 {
                (s.lo[k], s.hi[k]) = match spec.code {
                    UNION => (x.lo[k].min(y.lo[k]), x.hi[k].max(y.hi[k])),
                    INTERSECT => (x.lo[k].max(y.lo[k]), x.hi[k].min(y.hi[k])),
                    _ => (x.lo[k], x.hi[k]),
                };
            }
        }
    }
    s.pieces = enclosure::counts(t, spec, s.bounded());
    if !valid || (spec.code < UNION && spec.code != PLANE && !s.bounded()) {
        t.fail(REGION + spec.code);
    }
    s
}

// Lane zero resolves shapes in program order. Only the independent
// projections use additional lanes. A barrier publishes the
// child shapes before a projection and its box before the next consumer.
pub(crate) const AXES: u32 = 3;
const WIDTH: u32 = 8;
pub(crate) const PROJECT_THREADS: u32 = WIDTH * AXES;
const SETUP: u32 = (1 << PROJECT_THREADS) - 1;
const LEADERS: u32 = 1 | (1 << WIDTH) | (1 << (2 * WIDTH));

pub(super) fn prepare(t: &Table, start: usize, end: usize, draw: u64, fixed: bool) {
    let leader = thread::threadIdx_x() == 0;
    // A program with no composite proposal or repeated composite needs
    // neither helpers nor the hull workspace.
    let project = thread::blockDim_x() == PROJECT_THREADS;
    let active = if project { SETUP } else { 1 };
    // Storage is zeroed and every resolved shape has at least one piece.
    // Reuse a constant unguarded range only after successful resolution.
    if fixed && warp::any_sync(active, leader && t.shapes.get(end - 1).pieces[0] != 0) {
        return;
    }
    for k in start..end {
        let spec = t.specs.get(k);
        if project && spec.code == PERIODIC {
            warp::sync_mask(SETUP);
            if warp::any_sync(SETUP, leader && t.active(spec.guard)) {
                enclosure::project(t, spec.a);
            }
            warp::sync_mask(SETUP);
        }
        if leader && t.active(spec.guard) {
            t.shapes.set(k, resolve(t, spec));
        }
    }
    if project && draw != 0 {
        warp::sync_mask(SETUP);
        if warp::any_sync(SETUP, leader && t.error.read(0) == 0) {
            super::placement::enclose(t, Array::at(draw));
        }
        warp::sync_mask(SETUP);
    }
    if leader && fixed && t.error.read(0) != 0 {
        t.shapes.set(end - 1, Shape::default());
    }
}

fn leaf<const SIMPLE: bool>(
    t: &Table,
    cell: &crate::Cell,
    s: &Shape,
    code: u32,
    p: Vec3,
    image: Vec3,
) -> bool {
    let exact = exact::regions::Point { p, image, cell };
    let shifted = maxabs(image) != 0.;
    let q = if shifted {
        exact::device_displacement([0.; 3], p, image, &cell.vectors())
    } else {
        p
    };
    let a = s.xyz(0);
    let b = s.xyz(3);
    let d = sub(q, a);
    let extra = if shifted { dot(a, a) } else { 0. };
    match code {
        BLOCK => {
            let mut edge = false;
            for k in 0..3 {
                if q[k] < a[k] || q[k] > b[k] {
                    return false;
                }
                edge |= q[k] == a[k] || q[k] == b[k];
            }
            !edge || !shifted || exact.block(a, b)
        }
        SPHERE => {
            let d2 = dot(d, d);
            let r2 = b[0] * b[0];
            if (d2 - r2).abs() <= 16. * f64::EPSILON * (r2 + extra) + f64::from_bits(4) {
                exact.sphere(a, b[0])
            } else {
                d2 <= r2
            }
        }
        // A sphere and block program never reaches the higher
        // degree predicates. Leave their exact integer arrays out
        // of the generated kernel, even at uncertain boundaries.
        _ if SIMPLE => {
            t.fail(REGION + code);
            false
        }
        ELLIPSOID => {
            let u = std::array::from_fn(|k| d[k] / b[k]);
            let scale = if shifted {
                let e = std::array::from_fn(|k| a[k] / b[k]);
                dot(e, e)
            } else {
                0.
            };
            let norm = dot(u, u);
            if (norm - 1.).abs() > 16. * f64::EPSILON * (1. + scale) {
                norm <= 1.
            } else {
                exact.ellipsoid(a, b)
            }
        }
        PLANE => {
            let proj = dot(d, b);
            let mut size = dot(d.map(f64::abs), b.map(f64::abs));
            if shifted {
                size += dot(a.map(f64::abs), b.map(f64::abs));
            }
            if proj.abs() > 8. * f64::EPSILON * size + f64::MIN_POSITIVE {
                proj >= 0.
            } else {
                exact.plane(a, b)
            }
        }
        PRISM => {
            let err = s.guard[shifted as usize];
            for row in s.inverse {
                let u = (dot(row, d) - 0.5).abs();
                if u > 0.5 + err {
                    return false;
                }
                if u >= 0.5 - err {
                    return exact.prism(a, &s.edges());
                }
            }
            true
        }
        _ => {
            let axis = sub(b, a);
            let start = s.p[6];
            let end = s.p[7];
            let u = dot(d, axis);
            let v = dot(axis, axis);
            let t = u / v;
            let radial = sub(d, mul(axis, t));
            let r = (1. - t) * start + t * end;
            let margin = r * r - dot(radial, radial);
            let error =
                64. * f64::EPSILON * (1. + (start + end).powi(2) / v) * (v + extra + dot(d, d))
                    + f64::MIN_POSITIVE;
            if u.abs() > error && (v - u).abs() > error && margin.abs() > error {
                u >= 0. && u <= v && margin >= 0.
            } else {
                exact.frustum(a, b, start, end)
            }
        }
    }
}

pub(super) fn cursor(
    t: &Table,
    c: &crate::Cell,
    s: &Shape,
    p: Vec3,
    saved: Vec3,
) -> Option<Cursor> {
    let half = mul(sub(s.hi, s.lo), 0.5);
    if half.into_iter().any(|r| r < 0.) {
        return None;
    }
    // Work relative to the query. An absolute midpoint can round past a
    // closed face when the point and box share a large translation.
    let d = add(sub(s.lo, p), half);
    let center = c.fractional(d);
    let extent = c.reciprocal.map(|row| dot(row.map(f64::abs), half));
    let (size, residual) = c.image_bounds(d.map(f64::abs));
    let pad = (size + maxabs(extent) + 1.) * (32. * f64::EPSILON + 4. * residual);
    if !pad.is_finite() || size > 4.5e15 || residual >= 0.5 {
        t.fail(BAD_RANGE);
        return None;
    }
    let mut work = 1_u64;
    let mut bounds = Cursor {
        saved,
        ..Cursor::default()
    };
    for k in 0..3 {
        let lo = (center[k] - extent[k] - pad).ceil() as i64;
        let hi = (center[k] + extent[k] + pad).floor() as i64;
        if hi < lo {
            return None;
        }
        work = work.saturating_mul(hi.saturating_sub(lo) as u64 + 1);
        if work > 10_000_000 {
            t.fail(TOO_MANY);
            return None;
        }
        bounds.lo[k] = lo;
        bounds.hi[k] = hi;
        bounds.n[k] = lo;
    }
    Some(bounds)
}

/// Traverse a Boolean expression without recursion or a fixed stack limit.
/// A periodic operand always restarts with the original unshifted point.
pub(super) fn contains<const SIMPLE: bool>(
    t: &Table,
    cell: &crate::Cell,
    root: usize,
    row: usize,
    p: Vec3,
    mut image: Vec3,
) -> bool {
    let mut k = root;
    loop {
        let mut matched;
        loop {
            let node = t.specs.get(k);
            if node.code < UNION {
                matched = leaf::<SIMPLE>(t, cell, &t.shapes.get(k), node.code, p, image);
                break;
            }
            if node.code == PERIODIC {
                let Some(range) = cursor(t, cell, &t.shapes.get(node.a), p, image) else {
                    matched = false;
                    break;
                };
                t.cursors.set(node.period * t.cap + row, range);
                image = range.image();
            }
            k = node.a;
        }
        loop {
            if k == root {
                return matched;
            }
            let parent = t.specs.get(k).parent;
            let node = t.specs.get(parent);
            if node.code == PERIODIC {
                let slot = node.period * t.cap + row;
                let mut range = t.cursors.get(slot);
                if !matched && range.next() {
                    t.cursors.set(slot, range);
                    image = range.image();
                    k = node.a;
                    break;
                }
                image = range.saved;
            } else if node.code == COMPLEMENT {
                matched = !matched;
            } else if k == node.a {
                if matched != (node.code == UNION) {
                    k = node.b;
                    break;
                }
            } else if node.code == DIFFERENCE {
                matched = !matched;
            }
            k = parent;
        }
    }
}

pub(super) fn select<const SIMPLE: bool>(v: &View, t: &Table, slot: usize) {
    let i = index();
    if i >= v.n || v.failed() {
        return;
    }
    let op = t.ops.get(slot);
    if t.skip(op) {
        return;
    }
    let c = v.cell.get(0);
    let cell = crate::Cell::prepared(c.h, c.inv, c.volume);
    let yes = contains::<SIMPLE>(t, &cell, op.a, i, v.p.get(i), [0.; 3]);
    t.mask(op.c).set(i, yes as u8);
}
