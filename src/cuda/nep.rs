//! NEP4 device program. Setup folds scales into both orders of the
//! network weights and repacks pair coefficients. After this one-time step
//! all parameter tables are immutable across steps, edits and trials.
//! A bond is always indexed from its center. Forward and reverse sweeps
//! use the same harmonic and higher-order polynomials as both CPU kernels.
use super::{
    force::{index, sum},
    geometry::*,
    storage::*,
};
use crate::{
    Vec3,
    geometry::{add, direction, dot, mul, sub},
    math,
};
use cuda_core::DeviceCopy;
use cuda_device::{thread, warp};

// Specialize the generated scalar polynomials with explicit binary64
// fused products. The geometric predicates still disable contraction.
mod angular {
    use crate::Vec3;
    const FUSED: bool = true;
    include!(concat!(env!("OUT_DIR"), "/device_angular.rs"));
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct Shape {
    pub types: usize,
    pub nr: usize,
    pub na: usize,
    pub br: usize,
    pub ba: usize,
    pub degree: usize,
    pub nc: usize,
    pub extra: u32,
    pub inputs: usize,
    pub hidden: usize,
    pub inner: f64,
    pub outer: f64,
    pub raw_len: usize,
}

impl Shape {
    #[inline(always)]
    pub fn coeffs(self) -> usize {
        self.br * self.nr + self.ba * self.na
    }
    #[inline(always)]
    pub fn network(self) -> usize {
        (self.inputs + 2) * self.hidden
    }
    #[inline(always)]
    pub fn channels(self) -> usize {
        self.nr + self.na
    }
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Pair {
    radial: f64,
    angular: f64,
    inv_radial: f64,
    inv_angular: f64,
    pub radius: f64,
    coulomb: f64,
    screening: f64,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Bond {
    d: Vec3,
    unit: Vec3,
    inverse: f64,
    zbl: f64,
    derivative: f64,
    r: f64,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct Row {
    start: usize,
    pitch: usize,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct Plan {
    pub shape: Shape,
    pub raw: Array<f64>,
    pub elements: Array<Vec3>,
    pub pair: Array<Pair>,
    pub coef: Array<f64>,
    pub w: Array<f64>,
    pub invalid: Array<u32>,
    pub capacity: usize,
    pub used: Array<u64>,
    pub row: Array<Row>,
    pub work: Array<u32>,
    pub bond: Array<Bond>,
    pub g: Array<f64>,
    pub dg: Array<f64>,
    pub y: Array<f64>,
    pub moment: Array<f64>,
    pub adjoint: Array<f64>,
    pub q: Array<f64>,
    pub dq: Array<f64>,
    pub activation: Array<f64>,
    pub factor: Array<f64>,
    pub gradient: Array<Vec3>,
    pub reverse: Array<Array<Vec3>>,
    pub angles: Array<u32>,
    pub permutation: Array<u32>,
}

#[inline(always)]
pub(super) fn plan(v: &View) -> &Plan {
    // SAFETY: Only NEP launches access this table. It lives alongside the
    // rank view and shares the same stream and allocation lifetime.
    unsafe { &*(v.fit as *const Plan) }
}

// Four device words cover reservation and the last successful layout.
// Host resizing reads only DEMAND on an overflow. The next geometry pass
// publishes the remaining information before either edge kernel runs.
pub(super) const COUNTERS: usize = 4;
pub(super) const DEMAND: usize = 0;
const OCCUPIED: usize = 1;
const NONEMPTY: usize = 2;
const SHORT_ROWS: usize = 3;

#[inline(always)]
pub(super) fn clear_reservation(v: &View) {
    let used = plan(v).used;
    used.set(DEMAND, 0);
    used.set(NONEMPTY, 0);
}

/// Reserve one warp-aligned span in the compact NEP scratch. Physical
/// placement may vary, while every logical reduction retains its original
/// central atom and edge order. Only rebuilds touch the allocator.
#[inline(always)]
pub(super) fn reserve(v: &View, row: usize, count: usize) {
    let p = plan(v);
    let pitch = count.next_multiple_of(32);
    if pitch == 0 {
        p.row.set(row, Row { start: 0, pitch });
        return;
    }
    p.used.reserve(NONEMPTY, 1);
    let start = p.used.reserve(DEMAND, pitch as u64) as usize;
    if start + pitch > p.capacity {
        v.flags.raise(REQUIRED, v.stride as u32);
        return;
    }
    p.row.set(row, Row { start, pitch });
    for block in (start / 32)..((start + pitch) / 32) {
        p.work.set(block, row as u32);
    }
}

/// Mixed radii are arithmetic means per channel. A bound for the
/// admitted species is the maximum of their diagonal entries, including
/// the universal ZBL range. An unused file entry cannot enlarge it.
#[inline(always)]
pub(super) fn include(v: &View, cutoff: f64, species: usize) -> f64 {
    if v.model.family != 2 {
        return cutoff;
    }
    let p = plan(v);
    cutoff.max(p.pair.get(species * (p.shape.types + 1)).radius)
}

#[inline(always)]
pub(super) fn radius(v: &View, i: usize, j: usize) -> f64 {
    if v.model.family != 2 {
        return v.model.cutoff;
    }
    let p = plan(v);
    p.pair
        .get(v.atom.get(i).species * p.shape.types + v.atom.get(j).species)
        .radius
}

#[inline(always)]
fn invalid_parameter(p: &Plan, slot: usize, code: u32) {
    let n = p.shape.types;
    p.invalid.raise(slot, code);
    p.invalid.raise(n + n * n, 1);
}

/// All species are prepared up front. Flag an unrepresentable scale on
/// its file entry and reject it only when that species is actually used.
pub(super) fn prepare(v: &View) {
    let p = plan(v);
    let s = p.shape;
    let t = index();
    let pairs = s.types * s.types;
    if t < pairs {
        let a = p.elements.get(t / s.types);
        let b = p.elements.get(t % s.types);
        let radial = 0.5 * (a[0] + b[0]);
        let angular = 0.5 * (a[1] + b[1]);
        p.pair.set(
            t,
            Pair {
                radial,
                angular,
                inv_radial: 1. / radial,
                inv_angular: 1. / angular,
                radius: radial.max(angular).max(s.outer),
                coulomb: 14.399645 * a[2] * b[2],
                screening: 2.134563 * (a[2].powf(0.23) + b[2].powf(0.23)),
            },
        );
    }
    if t < s.types * s.hidden * s.inputs {
        let neuron = t % s.hidden;
        let q = (t / s.hidden) % s.inputs;
        let species = t / (s.hidden * s.inputs);
        let a = p.raw.get(species * s.network() + neuron * s.inputs + q);
        let b = p.raw.get(s.raw_len - s.inputs + q);
        let w = a * b;
        if !w.is_finite() || (w == 0. && a != 0. && b != 0.) {
            invalid_parameter(p, species, BAD_WEIGHT);
        }
        // This kernel is the sole reader of the original weight. Keep the
        // normalized row in place for the adjoint, and its transpose for
        // contiguous loads by adjacent hidden neurons in the forward pass.
        p.raw.set(species * s.network() + neuron * s.inputs + q, w);
        p.w.set(t, w);
    }
    if t < pairs * s.channels() {
        let pair = t / s.channels();
        let n = t % s.channels();
        let (offset, basis) = if n < s.nr {
            (n * s.br, s.br)
        } else {
            (s.nr * s.br + (n - s.nr) * s.ba, s.ba)
        };
        let src = s.types * s.network() + 1 + offset * pairs + pair;
        let dst = pair * s.coeffs() + offset;
        let mut terms = [0.; 32];
        terms[0] = p.raw.get(src);
        for (k, term) in terms.iter_mut().enumerate().take(basis).skip(1) {
            let w = p.raw.get(src + k * pairs);
            let half = 0.5 * w;
            if 2. * half != w {
                invalid_parameter(p, s.types + pair, BAD_COEFFICIENT);
            }
            *term = half;
            p.coef.set(dst + k, half);
        }
        let first = crate::exact::sum(terms[..basis].iter().copied());
        if !first.is_finite() {
            invalid_parameter(p, s.types + pair, BAD_COEFFICIENT);
        }
        p.coef.set(dst, first);
    }
}

pub(super) fn check(v: &View) {
    let p = plan(v);
    let i = index();
    let n = p.shape.types;
    // The final slot records whether preparation found any invalid file
    // entry. Only these exceptional fits need a search over live pairs.
    if i >= v.n || p.invalid.get(n + n * n) == 0 {
        return;
    }
    let a = v.atom.get(i).species;
    let mut fail = p.invalid.get(a);
    for j in 0..v.n {
        let b = v.atom.get(j).species;
        fail = fail.max(p.invalid.get(p.shape.types + a * p.shape.types + b));
    }
    if fail != 0 {
        v.fail(fail);
    }
}

#[inline(always)]
fn repulsion(s: Shape, p: Pair, r: f64) -> (f64, f64) {
    let x = r * p.screening;
    let mut phi = 0.;
    let mut slope = 0.;
    for (a, b) in [
        (0.18175, 3.1998),
        (0.50986, 0.94229),
        (0.28022, 0.4029),
        (0.02817, 0.20162),
    ] {
        let term = a * (-b * x).exp();
        phi += term;
        slope -= b * term;
    }
    let scale = 0.5 * p.coulomb / r;
    let u = scale * phi;
    let du = scale * slope * p.screening - u / r;
    if r <= s.inner {
        return (u, du);
    }
    let width = s.outer - s.inner;
    let (fc, df) = math::cutoff((r - s.inner) / width);
    (fc * u, fc * du + df * u / width)
}

#[inline(always)]
fn project<const N: usize>(
    p: &Plan,
    (slot, stride): (usize, usize),
    base: usize,
    r: f64,
    inv: f64,
    (basis, n): (usize, usize),
    (other, pitch): (usize, usize),
) {
    let t = r * inv;
    let (mut prev, deriv) = math::cutoff_variant::<true>(t);
    let mut dprev = deriv * inv;
    let x = (2. * (t - 1.)).mul_add(t - 1., -1.);
    let dx = 4. * (t - 1.) * inv;
    let mut cur = prev * x;
    let mut dcur = prev.mul_add(dx, dprev * x);
    let mut f = [0.; N];
    let mut df = [0.; N];
    f[0] = prev;
    df[0] = dprev;
    // Bounded chunks unroll without local-memory indexing. The setup
    // chooses N >= basis. The long form evaluates just the active orders.
    macro_rules! orders {
        ($first:literal, $k:ident, $op:block) => {
            if N == 32 {
                for $k in $first..basis $op
            } else {
                for $k in $first..9 $op
                if N >= 13 {
                    for $k in 9..13 $op
                }
                if N >= 17 {
                    for $k in 13..17 $op
                }
            }
        };
    }
    orders!(1, k, {
        f[k] = cur;
        df[k] = dcur;
        (dprev, dcur) = (dcur, (2. * dx).mul_add(cur, (2. * x).mul_add(dcur, -dprev)));
        (prev, cur) = (cur, (2. * x).mul_add(cur, -prev));
    });
    for ch in 0..n {
        let mut value = 0.;
        let mut slope = 0.;
        orders!(0, k, {
            if k < basis {
                let w = p.coef.get(base + ch * basis + k);
                value = w.mul_add(f[k], value);
                slope = w.mul_add(df[k], slope);
            }
        });
        p.g.set(slot + ch * stride, value);
        p.dg.set(slot + ch * stride, slope);
        if pitch != 0 {
            p.g.set(other + ch * pitch, value);
            p.dg.set(other + ch * pitch, slope);
        }
    }
}

#[inline(always)]
fn zero_channels(p: &Plan, slot: usize, stride: usize, n: usize) {
    for ch in 0..n {
        p.g.set(slot + ch * stride, 0.);
        p.dg.set(slot + ch * stride, 0.);
    }
}

const CONTACT: f64 = 18_446_744_073_709_551_616.;

/// Resolve ambiguous coordinates in a separate pass so the exact integer
/// work arrays do not constrain occupancy in the projection kernel.
#[inline(always)]
fn resolve(v: &View, p: &Plan, i: usize, t: usize, slot: usize) -> bool {
    let s = p.shape;
    let e = v.edge.get(t);
    let pair = v.atom.get(i).species * s.types + v.atom.get(e.j).species;
    let rc = p.pair.get(pair);
    let cell = v.cell.get(0);
    let a = v.p.get(i);
    let b = v.p.get(e.j);
    let (inside, d) = interaction(&cell, a, b, e.shift, rc.radius, 0.);
    let mut bond = Bond::default();
    if !inside || maxabs(d) == 0. {
        if inside {
            v.fail(OVERLAP);
        }
        p.bond.set(slot, bond);
        return false;
    }
    let d2 = dot(d, d);
    let (r, unit, inverse) = if d2 < f64::MIN_POSITIVE {
        let (len, unit) = direction(mul(d, CONTACT));
        (len / CONTACT, unit, 1. / len)
    } else {
        let len = d2.sqrt();
        (len, mul(d, 1. / len), 1. / len)
    };
    bond.d = d;
    bond.unit = unit;
    bond.inverse = inverse;
    if s.outer > 0. && r < s.outer {
        (bond.zbl, bond.derivative) = repulsion(s, rc, r);
    }
    bond.r = r;
    p.bond.set(slot, bond);
    s.nc != 0 && r < rc.angular
}

/// One warp per center, in directed neighbor order. Store angular entries
/// from the left and other entries from the right, with no host count or
/// global atomics. Each directed edge has a unique position in this map.
pub(super) fn geometry(v: &View) {
    let row = index() / 32;
    let i = v.begin + row;
    if i >= v.end || v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    let p = plan(v);
    if index() == 0 && v.root.get(REBUILD) != 0 {
        let used = p.used.get(DEMAND);
        // Decide once per rebuild from live row lengths. Exclude empty
        // rows so a compact cluster surrounded by vacuum stays dense.
        // Below 1.5 warps per nonempty row, most rows fit one warp.
        p.used
            .set(SHORT_ROWS, u64::from(used < p.used.get(NONEMPTY) * 48));
        p.used.set(OCCUPIED, used);
        clear_reservation(v);
    }
    let span = p.row.get(row);
    let degree = v.degree.get(i) as usize;
    let lane = warp::lane_id() as usize;
    let mut active = 0;
    let mut base = 0;
    while base < degree {
        let k = base + lane;
        let included = k < degree && resolve(v, p, i, row * v.stride + k, span.start + k);
        let bits = warp::ballot_sync(u32::MAX, included);
        if k < degree {
            let before = (bits & warp::lanemask_lt()).count_ones() as usize + active;
            let dest = if included {
                before
            } else {
                span.pitch - 1 - (k - before)
            };
            p.permutation.set(span.start + dest, k as u32);
        }
        active += bits.count_ones() as usize;
        base += 32;
    }
    if lane == 0 {
        p.angles.set(row, active as u32);
    }
}

#[inline(always)]
fn edge(p: &Plan, span: Row, pos: usize, active: usize) -> usize {
    let slot = if pos < active {
        pos
    } else {
        span.pitch - 1 - (pos - active)
    };
    p.permutation.get(span.start + slot) as usize
}

// Permute 8 warp-aligned groups to handle their first four bonds
// together. This keeps more lanes active on angular work when rows
// are short, with one writer per edge and unchanged summation order.
#[inline(always)]
fn work_index(p: &Plan) -> usize {
    let i = index();
    if p.used.get(SHORT_ROWS) != 0 {
        (i & !255) | (i & 3) | ((i & 28) << 3) | ((i & 224) >> 3)
    } else {
        i
    }
}

#[inline(always)]
fn edge_task(v: &View, p: &Plan) -> Option<(usize, Row, usize)> {
    if v.begin == v.end || v.failed() || v.flags.get(REQUIRED) != 0 {
        return None;
    }
    let used = p.used.get(OCCUPIED) as usize;
    let thread = work_index(p);
    if thread >= used {
        return None;
    }
    let row = p.work.get(thread / 32) as usize;
    let span = p.row.get(row);
    let pos = thread - span.start;
    let i = v.begin + row;
    if pos >= v.degree.get(i) as usize {
        return None;
    }
    Some((row, span, pos))
}

/// Keep the radial channels in original order and the angular channels
/// compact. Their cutoffs and species ranges are independent.
pub(super) fn bonds<const N: usize, const MONO: bool>(v: &View) {
    let p = plan(v);
    let Some((row, span, pos)) = edge_task(v, p) else {
        return;
    };
    let s = p.shape;
    let active = p.angles.get(row) as usize;
    let k = edge(p, span, pos, active);
    let t = span.start + k;
    let e = v.edge.get(row * v.stride + k);
    let pair = if MONO {
        0
    } else {
        v.atom.get(v.begin + row).species * s.types + v.atom.get(e.j).species
    };
    let rc = p.pair.get(pair);
    let bond = p.bond.get(t);
    let r = bond.r;
    let start = pair * s.coeffs();
    let base = span.start * s.channels();
    if r > 0. && r < rc.radial {
        // A one-element fit has the same radial law in both directions.
        // On a buffered step the primary already cached the reverse slots
        // in assemble. In a local pair only the lower index writes both.
        // Reversing a bond negates the displacement, so both sides
        // take the same radius branch. Short rows, self images, rebuilds
        // and cross-rank pairs retain one writer per directed edge.
        let i = v.begin + row;
        let shared = MONO
            && p.used.get(SHORT_ROWS) == 0
            && v.root.get(REBUILD) == 0
            && i != e.j
            && e.j >= v.begin
            && e.j < v.end;
        if !shared || i < e.j {
            let other = if shared {
                let reverse = p.reverse.get(t).index_from(p.gradient);
                let b = p.row.get(e.j - v.begin);
                (b.start * s.channels() + (reverse - b.start), b.pitch)
            } else {
                (0, 0)
            };
            project::<N>(
                p,
                (base + k, span.pitch),
                start,
                r,
                rc.inv_radial,
                (s.br, s.nr),
                other,
            );
        }
    } else {
        zero_channels(p, base + k, span.pitch, s.nr);
    }
    if pos < active {
        project::<N>(
            p,
            (base + s.nr * span.pitch + pos, span.pitch),
            start + s.nr * s.br,
            r,
            rc.inv_angular,
            (s.ba, s.na),
            (0, 0),
        );
        let mut target = p.y.offset((span.start + pos) * s.nc);
        // SAFETY: Each active edge owns nc contiguous initialized elements.
        // Angular moments read them only after this launch has completed.
        let y = unsafe { target.slice_mut(s.nc) };
        angular::harmonics(bond.unit, s.degree, y);
    }
}

#[inline(always)]
fn environment() -> usize {
    thread::blockIdx_y() as usize + thread::gridDim_y() as usize * thread::blockIdx_z() as usize
}

/// One warp per radial channel. Angular work is split over harmonics
/// and groups of four channels so each lane can reuse the same direction.
pub(super) fn moments(v: &View) {
    let p = plan(v);
    let s = p.shape;
    let row = environment();
    let t = index();
    let i = v.begin + row;
    let radial = s.nr * 32;
    if i >= v.end
        || t >= radial + s.na.div_ceil(4) * s.nc
        || v.failed()
        || v.flags.get(REQUIRED) != 0
    {
        return;
    }
    let span = p.row.get(row);
    let slot = span.start * s.channels();
    if t < radial {
        let q = t / 32;
        let lane = warp::lane_id() as usize;
        let mut k = lane;
        let mut total = 0.;
        let degree = v.degree.get(i) as usize;
        while k < degree {
            total += p.g.get(slot + k + q * span.pitch);
            k += 32;
        }
        total = sum(total);
        if lane == 0 {
            p.q.set(row * s.inputs + q, total);
        }
    } else {
        let q = (t - radial) / s.nc * 4;
        let m = (t - radial) % s.nc;
        let base = (row * s.na + q) * s.nc + m;
        let first = slot + (s.nr + q) * span.pitch;
        let mut t = [0.; 4];
        let count = p.angles.get(row) as usize;
        for k in 0..count {
            let y = p.y.get((span.start + k) * s.nc + m);
            t[0] = y.mul_add(p.g.get(first + k), t[0]);
            if q + 1 < s.na {
                t[1] = y.mul_add(p.g.get(first + span.pitch + k), t[1]);
            }
            if q + 2 < s.na {
                t[2] = y.mul_add(p.g.get(first + 2 * span.pitch + k), t[2]);
            }
            if q + 3 < s.na {
                t[3] = y.mul_add(p.g.get(first + 3 * span.pitch + k), t[3]);
            }
        }
        p.moment.set(base, t[0]);
        if q + 1 < s.na {
            p.moment.set(base + s.nc, t[1]);
        }
        if q + 2 < s.na {
            p.moment.set(base + 2 * s.nc, t[2]);
        }
        if q + 3 < s.na {
            p.moment.set(base + 3 * s.nc, t[3]);
        }
    }
}

pub(super) fn invariants<const BACK: bool, const TERMS: usize>(v: &View) {
    let p = plan(v);
    let s = p.shape;
    let t = index();
    let row = t / s.na;
    let n = t % s.na;
    if row + v.begin >= v.end || v.failed() || v.flags.get(REQUIRED) != 0 || s.nc == 0 {
        return;
    }
    // Higher-body terms couple only degrees through four. Give each
    // such band compile-time indices for its moment and adjoint. Higher
    // degrees need just their squared norms, without any local arrays.
    let mut m = [0.; 24];
    let mut g = [0.; 24];
    let source = p.moment.offset(t * s.nc);
    let output = p.adjoint.offset(t * s.nc);
    let mut q = row * s.inputs + s.nr + n;
    macro_rules! band {
        ($l:literal) => {
            if s.degree >= $l {
                let mut norm = 0.;
                let scale = if BACK { 2. * p.dq.get(q) } else { 0. };
                for k in ($l * $l - 1)..($l * ($l + 2)) {
                    let h = source.get(k);
                    m[k] = h;
                    if BACK {
                        g[k] = scale * h;
                    } else {
                        norm = h.mul_add(h, norm);
                    }
                }
                if !BACK {
                    p.q.set(q, norm);
                }
                q += s.na;
            }
        };
    }
    band!(1);
    band!(2);
    band!(3);
    band!(4);
    for l in 5..=s.degree {
        let mut norm = 0.;
        let scale = if BACK { 2. * p.dq.get(q) } else { 0. };
        for k in l * l - 1..l * (l + 2) {
            let h = source.get(k);
            if BACK {
                output.set(k, scale * h);
            } else {
                norm = h.mul_add(h, norm);
            }
        }
        if !BACK {
            p.q.set(q, norm);
        }
        q += s.na;
    }
    // Exclude unsupported couplings from the compiled reverse program.
    // Terms through 112 use degrees one and two, and 123 adds degree three.
    for term in 0..TERMS {
        if s.extra & (1 << term) != 0 {
            let scale = if BACK { p.dq.get(q) } else { 0. };
            let value = angular::extra::<BACK>(term, &m, &mut g, scale);
            if !BACK {
                p.q.set(q, value);
            }
            q += s.na;
        }
    }
    if BACK {
        macro_rules! store_band {
            ($l:literal) => {
                if s.degree >= $l {
                    for k in ($l * $l - 1)..($l * ($l + 2)) {
                        output.set(k, g[k]);
                    }
                }
            };
        }
        store_band!(1);
        store_band!(2);
        store_band!(3);
        store_band!(4);
    }
}

pub(super) fn neural(v: &View, need: u32) {
    let p = plan(v);
    let s = p.shape;
    let t = index();
    let row = t / s.hidden;
    let h = t % s.hidden;
    if v.begin + row >= v.end || v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    let a = v.atom.get(v.begin + row).species;
    let bias = a * s.network() + s.inputs * s.hidden + h;
    let mut x = 0.;
    for j in 0..s.inputs {
        x =
            p.w.get((a * s.inputs + j) * s.hidden + h)
                .mul_add(p.q.get(row * s.inputs + j), x);
    }
    let y = math::tanh(x - p.raw.get(bias));
    let out = p.raw.get(bias + s.hidden);
    p.factor.set(t, out * (1. - y * y));
    if need >= 2 {
        p.activation.set(t, y * out);
    }
}

/// One thread per input. The lanes share the neuron factor and read
/// consecutive columns from its normalized row. Independent partial sums
/// expose parallelism without a warp reduction for every derivative.
pub(super) fn derivatives(v: &View) {
    let p = plan(v);
    let s = p.shape;
    let row = environment();
    let q = index();
    if v.begin + row >= v.end || q >= s.inputs || v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    let a = v.atom.get(v.begin + row).species;
    let start = a * s.network() + q;
    let factors = p.factor.offset(row * s.hidden);
    let mut h = 0;
    let mut t = [0.; 4];
    while h + 3 < s.hidden {
        let w = p.raw.offset(start + h * s.inputs);
        t[0] = w.get(0).mul_add(factors.get(h), t[0]);
        t[1] = w.get(s.inputs).mul_add(factors.get(h + 1), t[1]);
        t[2] = w.get(2 * s.inputs).mul_add(factors.get(h + 2), t[2]);
        t[3] = w.get(3 * s.inputs).mul_add(factors.get(h + 3), t[3]);
        h += 4;
    }
    let mut total = (t[0] + t[1]) + (t[2] + t[3]);
    while h < s.hidden {
        total = p
            .raw
            .get(start + h * s.inputs)
            .mul_add(factors.get(h), total);
        h += 1;
    }
    p.dq.set(row * s.inputs + q, total);
}

pub(super) fn backward<const C: usize>(v: &View) {
    let p = plan(v);
    let Some((row, span, pos)) = edge_task(v, p) else {
        return;
    };
    let s = p.shape;
    let active = p.angles.get(row) as usize;
    let k = edge(p, span, pos, active);
    let t = span.start + k;
    let bond = p.bond.get(t);
    let start = span.start * s.channels() + k;
    let mut radial = bond.derivative;
    for n in 0..s.nr {
        radial =
            p.dg.get(start + n * span.pitch)
                .mul_add(p.dq.get(row * s.inputs + n), radial);
    }
    let mut tangent = [0.; 3];
    if pos < active {
        let start = span.start * s.channels() + pos;
        let harmonics = p.y.offset((span.start + pos) * s.nc);
        // SAFETY: This bond has nc consecutive harmonics from the completed
        // forward pass. No other write to y occurs until the next iteration.
        let y = unsafe { harmonics.slice(s.nc) };
        let mut g = [0.; C];
        let weight = if dot(bond.d, bond.d) < f64::MIN_POSITIVE {
            CONTACT
        } else {
            1.
        };
        // A radial value and its derivative are shared across adjacent
        // harmonic components. Keep the order of both contractions fixed.
        macro_rules! contract {
            ($first:expr,$width:literal) => {{
                let m = $first;
                let mut dr = [0.; $width];
                let mut dy = [0.; $width];
                for n in 0..s.na {
                    let idx = start + (s.nr + n) * span.pitch;
                    let slope = p.dg.get(idx);
                    let value = p.g.get(idx);
                    let base = (row * s.na + n) * s.nc + m;
                    for k in 0..$width {
                        let w = p.adjoint.get(base + k);
                        dr[k] = w.mul_add(slope, dr[k]);
                        dy[k] = w.mul_add(value, dy[k]);
                    }
                }
                for k in 0..$width {
                    radial = dr[k].mul_add(y[m + k], radial);
                    g[m + k] = dy[k] * weight;
                }
            }};
        }
        // A degree through four has 3, 8, 15 or 24 harmonic components.
        // Use fixed blocks for the short adjoint to bound thread-local storage.
        if C == 24 {
            if s.nc == 3 {
                contract!(0, 3);
            } else {
                contract!(0, 4);
                contract!(4, 4);
                if s.nc > 8 {
                    contract!(8, 4);
                    if s.nc == 15 {
                        contract!(12, 3);
                    } else {
                        contract!(12, 4);
                        contract!(16, 4);
                        contract!(20, 4);
                    }
                }
            }
        } else {
            let mut m = 0;
            while m + 3 < s.nc {
                contract!(m, 4);
                m += 4;
            }
            if m < s.nc {
                // l*(l+2) has residue 0 or 3 modulo four.
                contract!(m, 3);
            }
        }
        if active > 1 {
            tangent = angular::angular_gradient(bond.unit, bond.inverse, y, &g, s.degree);
        }
    }
    p.gradient.set(t, add(mul(bond.unit, radial), tangent));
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

/// Reverse lookup is needed only on rebuild. All ranks have finished
/// constructing their rows before this kernel starts on the primary.
fn reverse(v: &View, i: usize, edge: Edge) -> Array<Vec3> {
    let remote = owner(v, edge.j);
    let base = (edge.j - remote.begin) * remote.stride;
    let image = mul(edge.shift, -1.);
    let count = v.degree.get(edge.j) as usize;
    let mut lo = 0;
    let mut hi = count;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if earlier(remote.edge.get(base + mid), i, image) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < count {
        let e = remote.edge.get(base + lo);
        if e.j == i && e.shift == image {
            let p = plan(remote);
            return p
                .gradient
                .offset(p.row.get(edge.j - remote.begin).start + lo);
        }
    }
    v.fail(BAD_REVERSE);
    plan(remote).gradient
}

/// G_ij is the derivative of the site energy at i with respect to r_ij.
/// Gather G_ij - G_ji in the same row order on every decomposition.
pub(super) fn assemble(v: &View, need: u32) {
    let i = index() / 32;
    if i >= v.n || v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    let rank = owner(v, i);
    let row = i - rank.begin;
    let p = plan(rank);
    let s = p.shape;
    let lane = warp::lane_id() as usize;
    let mut f = [0.; 3];
    let mut energy = 0.;
    let mut virial = [[0.; 3]; 3];
    let mut k = lane;
    let span = p.row.get(row);
    while k < v.degree.get(i) as usize {
        let t = span.start + k;
        let edge = rank.edge.get(row * rank.stride + k);
        if v.flags.get(REBUILD) != 0 {
            p.reverse.set(t, reverse(v, i, edge));
        }
        let g = p.gradient.get(t);
        if edge.j != i {
            f = add(f, sub(g, p.reverse.get(t).get(0)));
        }
        if need >= 2 {
            let b = p.bond.get(t);
            energy += b.zbl;
            if need >= 3 {
                for (line, d) in virial.iter_mut().zip(b.d) {
                    *line = sub(*line, mul(g, d));
                }
            }
        }
        k += 32;
    }
    let total = [sum(f[0]), sum(f[1]), sum(f[2])];
    if need >= 2 {
        let mut h = lane;
        while h < s.hidden {
            energy += p.activation.get(row * s.hidden + h);
            h += 32;
        }
        energy = sum(energy) - p.raw.get(s.types * s.network());
    }
    if need >= 3 {
        for line in &mut virial {
            for x in line {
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
