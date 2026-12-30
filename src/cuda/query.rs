//! Device instruction records for prepared queries. Dispatch and dependency
//! order are fixed at preparation. Registers, masks and captured IDs persist
//! across calls. No per-atom allocation or recursion is needed.
use super::reduction::{LANES, MASK, count, sum};
use super::{force::index, geometry::*, storage::*};
use crate::{
    KB, MASS_VELOCITY_TO_EV, Vec3, exact,
    geometry::{add, dot, mul, sub},
    positive,
};
use cuda_core::DeviceCopy;
use cuda_device::warp;

pub(crate) const ALL: u32 = 1;
pub(crate) const ELEMENT: u32 = 2;
pub(crate) const ID: u32 = 3;
pub(crate) const IDS: u32 = 4;
pub(crate) const PROPERTY: u32 = 5;
pub(crate) const WITHIN: u32 = 6;
pub(crate) const NOT: u32 = 7;
pub(crate) const AND: u32 = 8;
pub(crate) const OR: u32 = 9;
pub(crate) const INSIDE: u32 = 10;

pub(super) const EMPTY: u32 = 101;
pub(super) const SPAN: u32 = 102;
pub(super) const MOMENT: u32 = 103;
pub(super) const DISTANCE: u32 = 104;
pub(super) const INVALID_ID: u32 = 105;
pub(super) const INVALID_RADIUS: u32 = 106;

#[repr(C)]
#[derive(Clone, Copy, Default, DeviceCopy)]
pub(crate) struct Scalar {
    pub lo: u64,
    pub hi: u64,
    pub real: u64,
}

impl Scalar {
    pub fn integer(i: i128) -> Self {
        Self {
            lo: i as u64,
            hi: (i >> 64) as u64,
            real: 0,
        }
    }
    pub fn number(x: f64) -> Self {
        Self {
            lo: x.to_bits(),
            hi: 0,
            real: 1,
        }
    }
    pub fn int(self) -> i128 {
        ((self.hi as i128) << 64) | self.lo as i128
    }
    pub fn float(self) -> f64 {
        if self.real != 0 {
            return f64::from_bits(self.lo);
        }
        crate::exact::device_integer(self.int())
    }
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(crate) struct Op {
    pub code: u32,
    pub guard: u32,
    pub a: usize,
    pub b: usize,
    pub c: usize,
    pub d: usize,
    pub literal: Scalar,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(crate) struct Summary {
    pub n: usize,
    pub temperature: f64,
    pub kinetic: f64,
    pub anchor: usize,
    pub mass: f64,
    pub center: Vec3,
    pub radius: f64,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct Table {
    pub ops: Array<Op>,
    pub specs: Array<super::region::Spec>,
    pub shapes: Array<super::region::Shape>,
    pub cursors: Array<super::region::Cursor>,
    pub jobs: Array<super::region::enclosure::Job>,
    pub planes: Array<crate::exact::clipping::Plane>,
    pub reduced: Array<crate::exact::clipping::Row>,
    pub values: Array<Scalar>,
    pub detail: Array<Scalar>,
    pub isolated: Array<Observation>,
    pub masks: Array<u8>,
    pub cap: usize,
    pub sums: Array<Summary>,
    pub error: Array<u32>,
}

impl Table {
    pub fn mask(&self, slot: usize) -> Array<u8> {
        self.masks.offset(self.cap * slot)
    }
    pub fn fail(&self, err: u32) {
        self.error.raise(0, err);
    }
    pub fn active(&self, guard: u32) -> bool {
        self.error.read(0) == 0 && (guard == 0 || self.values.get(guard as usize - 1).lo != 0)
    }
    pub fn skip(&self, op: Op) -> bool {
        self.error.read(0) != 0 || (op.guard != 0 && self.values.get(op.guard as usize - 1).lo == 0)
    }
    pub fn operand(&self, op: Op) -> Scalar {
        if op.d == 0 {
            op.literal
        } else {
            self.values.get(op.d - 1)
        }
    }
}

pub(super) fn table(address: u64) -> &'static Table {
    // SAFETY: The owning prepared query outlives every launch, including
    // graph replay. Only its data buffers are writable from the device.
    unsafe { &*(address as *const Table) }
}

fn compare<T: PartialOrd>(kind: usize, a: T, b: T) -> bool {
    match kind {
        0 => a < b,
        1 => a <= b,
        2 => a == b,
        3 => a != b,
        4 => a >= b,
        _ => a > b,
    }
}

fn property(v: &View, i: usize, kind: usize) -> f64 {
    match kind {
        0 => v.atom.get(i).mass,
        1..=3 => v.p.get(i)[kind - 1],
        4..=6 => v.v.get(i)[kind - 4],
        7..=9 => v.f.get(i)[kind - 7],
        10 => {
            let u = v.v.get(i);
            dot(u, u).sqrt()
        }
        11 => {
            let f = v.f.get(i);
            dot(f, f).sqrt()
        }
        _ => {
            let u = v.v.get(i);
            0.5 * MASS_VELOCITY_TO_EV * v.atom.get(i).mass * dot(u, u)
        }
    }
}

fn inside_distance(v: &View, t: &Table, i: usize, mask: Array<u8>, r: f64) -> bool {
    if !positive(r) || !positive(r * r) {
        t.fail(INVALID_RADIUS);
        return false;
    }
    let c = v.cell.get(0);
    let a = v.p.get(i);
    for j in 0..v.n {
        if j == i || mask.get(j) == 0 {
            continue;
        }
        let b = v.p.get(j);
        if c.single != 0 {
            let image = nearest(&c, a, b, r);
            if within(&c, a, b, image, r, 0.) {
                return true;
            }
            continue;
        }
        let range = images(&c, a, b, r);
        let mut count = 1_u64;
        for k in 0..3 {
            count = count.saturating_mul(range.hi[k].saturating_sub(range.lo[k]).max(0) as u64 + 1);
        }
        if count > 10_000_000 {
            let shift = fractional(&c, sub(a, b)).map(f64::round);
            if within(&c, a, b, shift, r, 0.) {
                return true;
            }
            t.fail(DISTANCE);
            return false;
        }
        for x in range.lo[0]..=range.hi[0] {
            for y in range.lo[1]..=range.hi[1] {
                for z in range.lo[2]..=range.hi[2] {
                    let shift = add(range.origin, [x as f64, y as f64, z as f64]);
                    if within(&c, a, b, shift, r, 0.) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

pub(super) fn select(v: &View, t: &Table, slot: usize) {
    let i = index();
    if i >= v.n || v.failed() {
        return;
    }
    let o = t.ops.get(slot);
    if t.skip(o) {
        return;
    }
    let yes = match o.code {
        ALL => true,
        ELEMENT => v.atom.get(i).species == o.a,
        ID => {
            let x = t.operand(o);
            let f = x.float();
            let id = if x.real == 0 {
                x.int() as i64
            } else {
                f as i64
            };
            if (x.real == 0 && id as i128 != x.int())
                || (x.real != 0 && (id as f64 != f || f >= i64::MAX as f64))
            {
                t.fail(INVALID_ID);
            }
            compare(o.b, v.atom.get(i).id, id)
        }
        IDS => {
            let ids = Array::<i64>::at(o.a as u64);
            let id = v.atom.get(i).id;
            let mut found = false;
            for k in 0..ids.get(0) as usize {
                if ids.get(k + 1) == id {
                    found = true;
                    break;
                }
            }
            found
        }
        PROPERTY => compare(o.b, property(v, i, o.a), t.operand(o).float()),
        NOT => t.mask(o.a).get(i) == 0,
        AND => t.mask(o.a).get(i) != 0 && t.mask(o.b).get(i) != 0,
        OR => t.mask(o.a).get(i) != 0 || t.mask(o.b).get(i) != 0,
        WITHIN => inside_distance(v, t, i, t.mask(o.a), t.operand(o).float()),
        _ => false,
    };
    t.mask(o.c).set(i, yes as u8);
}

/// Capture in resident order. The first entry carries the length. The
/// backing array still has room for every atom even when the mask is empty.
pub(super) fn capture(v: &View, t: &Table, slot: usize, ids: Array<i64>) {
    let mask = t.mask(slot);
    let mut n = 0;
    let lane = warp::lane_id() as usize;
    let mut base = 0;
    while base < v.n {
        let i = base + lane;
        let member = i < v.n && mask.get(i) != 0;
        let ballot = warp::ballot_sync(u32::MAX, member);
        if member {
            let at = (ballot & warp::lanemask_lt()).count_ones() as usize;
            ids.set(n + at + 1, v.atom.get(i).id);
        }
        n += ballot.count_ones() as usize;
        base += 32;
    }
    if lane == 0 {
        ids.set(0, n as i64);
    }
}

pub(super) fn reduce(v: &View, t: &Table, slot: usize) {
    let mask = t.mask(slot);
    let mut n = 0;
    let mut k = 0.;
    let mut id = i64::MAX;
    let mut anchor = u32::MAX;
    let lane = warp::lane_id() as usize;
    let mut i = lane;
    while i < v.n {
        if mask.get(i) != 0 {
            let a = v.atom.get(i);
            if a.id < id || n == 0 {
                anchor = i as u32;
                id = a.id;
            }
            n += 1;
            let u = v.v.get(i);
            k += a.mass * dot(u, u);
        }
        i += LANES;
    }
    // A real i64::MAX ID must win against an empty lane.
    for delta in [4, 2, 1] {
        let other_id = warp::shuffle_xor_u64_sync(MASK, id as u64, delta) as i64;
        let other = warp::shuffle_xor_sync(MASK, anchor, delta);
        if other_id < id || (other_id == id && other < anchor) {
            anchor = other;
            id = other_id;
        }
    }
    let n = count(n);
    let kinetic = 0.5 * MASS_VELOCITY_TO_EV * sum(k);
    if lane == 0 {
        t.sums.set(
            slot,
            Summary {
                n,
                kinetic,
                anchor: if n == 0 { 0 } else { anchor as usize },
                temperature: if n == 0 {
                    0.
                } else {
                    kinetic / (1.5 * KB * n as f64)
                },
                ..Summary::default()
            },
        );
    }
}

fn offset(c: &Cell, origin: Vec3, p: Vec3, precise: bool) -> (Vec3, Vec3) {
    let d = sub(p, origin);
    let f = fractional(c, d);
    if !precise && maxabs(f) < 0.5 {
        return (d, f);
    }
    let mut image = f.map(|x| -x.round());
    if precise {
        let mut local = exact::regions::reduced(origin, p, &c.h, image);
        if maxabs(local) > 0.5 {
            image = sub(image, local.map(f64::round));
            local = exact::regions::reduced(origin, p, &c.h, image);
        }
        return (exact::device_displacement(origin, p, image, &c.h), local);
    }
    let d = exact::device_displacement(origin, p, image, &c.h);
    (d, fractional(c, d))
}

/// Compute the compact image once per member and reuse it in both
/// reduction passes. No output gather can interleave these launches on
/// the primary stream. Zero mass identifies an unselected scratch row.
pub(super) fn offsets(v: &View, t: &Table, slot: usize) {
    let i = index();
    if i >= v.n {
        return;
    }
    let mut row = Input::default();
    if t.mask(slot).get(i) != 0 {
        let c = v.cell.get(0);
        let origin = v.p.get(t.sums.get(slot).anchor);
        (row.p, row.v) = offset(&c, origin, v.p.get(i), false);
        row.mass = v.atom.get(i).mass;
    }
    v.packed.set(i, row);
}

pub(super) fn moments(v: &View, t: &Table, slot: usize) {
    let mut s = t.sums.get(slot);
    let lane = warp::lane_id() as usize;
    if s.n == 0 {
        if lane == 0 {
            t.fail(EMPTY);
        }
        return;
    }
    let c = v.cell.get(0);
    let origin = v.p.get(s.anchor);
    const LIMIT: f64 = 0.5 - 16. * f64::EPSILON;
    for replay in 0..2 {
        let precise = replay != 0;
        if precise {
            // Complete the exceptional replay before reducing. This keeps
            // the mass, spans and first moments out of the determinant
            // computation. Each lane still reads only its own scratch.
            let mut i = lane;
            while i < v.n {
                let mut row = v.packed.get(i);
                if row.mass != 0. {
                    (row.p, row.v) = offset(&c, origin, v.p.get(i), true);
                    v.packed.set(i, row);
                }
                i += LANES;
            }
        }
        let mut mass = 0.;
        let mut first = [0.; 3];
        let mut lo = [0_f64; 3];
        let mut hi = [0_f64; 3];
        let mut i = lane;
        while i < v.n {
            let row = v.packed.get(i);
            let m = row.mass;
            if m != 0. {
                let (d, f) = (row.p, row.v);
                mass += m;
                for k in 0..3 {
                    lo[k] = lo[k].min(f[k]);
                    hi[k] = hi[k].max(f[k]);
                    first[k] += d[k] * m;
                }
            }
            i += LANES;
        }
        // Every lane must take the same precision branch.
        for delta in [4, 2, 1] {
            for k in 0..3 {
                lo[k] = lo[k].min(warp::shuffle_xor_f64_sync(MASK, lo[k], delta));
                hi[k] = hi[k].max(warp::shuffle_xor_f64_sync(MASK, hi[k], delta));
            }
        }
        let span = maxabs(sub(hi, lo));
        if !precise && span >= LIMIT - 4. * c.defect {
            continue;
        }
        if span >= LIMIT {
            if lane == 0 {
                t.fail(SPAN);
            }
            return;
        }
        s.mass = sum(mass);
        let mean = mul(first.map(sum), 1. / s.mass);
        let mut variance = 0.;
        let mut i = lane;
        while i < v.n {
            let row = v.packed.get(i);
            if row.mass != 0. {
                let d = sub(row.p, mean);
                variance += row.mass * dot(d, d);
            }
            i += LANES;
        }
        let variance = sum(variance);
        warp::sync_mask(MASK);
        if lane == 0 {
            s.center = add(origin, mean);
            s.radius = (variance / s.mass).sqrt();
            if !positive(s.mass) || !s.radius.is_finite() || !finite(s.center) {
                t.fail(MOMENT);
            }
            t.sums.set(slot, s);
        }
        break;
    }
}
