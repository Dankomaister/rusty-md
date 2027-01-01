//! NEP4 device program. Setup folds scales into both orders of the
//! network weights and repacks pair coefficients. After this one-time step
//! all parameter tables are immutable across steps, edits and trials.
//! A bond is always indexed from its center. Forward and reverse sweeps
//! use the same harmonic and higher-order polynomials as both CPU kernels.
use super::{
    force::{environment, index, sum},
    geometry::*,
    storage::*,
};
use crate::{
    Vec3,
    geometry::{add, direction, dot, mul, sub},
    math,
};
use cuda_core::DeviceCopy;
use cuda_device::warp;

mod bands;
pub(super) mod batch;
mod gram;
pub(super) mod mixed;
pub(super) mod refine;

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
    pub batch: u16,
    pub radial_map: u16,
    pub inputs: usize,
    pub hidden: usize,
    pub inner: f64,
    pub outer: f64,
    pub raw_len: usize,
    pub tile: usize,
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

    /// One species has the same radial matrix C for all edges. Factor
    /// C out of the sum when its transpose fits in the radial adjoints.
    #[inline(always)]
    pub fn factored(self) -> bool {
        self.tile != 0 && self.types == 1 && self.br <= self.nr
    }

    /// The factored network has one species and uses the row index directly.
    #[inline(always)]
    pub fn grouped(self) -> bool {
        self.batch != 0 && !self.factored()
    }

    /// Full FP64 projections normally store a plane for each output
    /// channel. A separate radial transform needs just the basis.
    /// Corrections to mixed rows always use the full channel layout.
    #[inline(always)]
    pub fn radial_planes(self) -> usize {
        if self.radial_map != 0 {
            self.br
        } else {
            self.nr
        }
    }

    #[inline(always)]
    fn stored_radial(self) -> usize {
        if self.factored() {
            0
        } else {
            self.radial_planes()
        }
    }

    #[inline(always)]
    pub fn edge_channels(self) -> usize {
        self.stored_radial() + self.na
    }
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Pair {
    radial: f64,
    angular: f64,
    inv_radial: f64,
    inv_angular: f64,
    short: f64,
    // High words for screening distances far from either squared cutoff.
    radial2: u32,
    angular2: u32,
    pub radius: f64,
    coulomb: f64,
    screening: f64,
}

/// Both projections need the pair and distance before they need the
/// direction. Store them in angular order to avoid a dependent radius
/// load. The remaining fields in the bond planes stay in list order.
#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct Slot {
    edge: u32,
    pair: u32,
    radius: f64,
}

#[derive(Default)]
struct Resolved {
    included: bool,
    close: bool,
    radius: f64,
    pair: u32,
}

#[derive(Default)]
struct Bond {
    d: Vec3,
    unit: Vec3,
    inverse: f64,
    zbl: f64,
    derivative: f64,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
#[cfg_attr(test, derive(Default))]
pub(super) struct Row {
    start: usize,
    pitch: usize,
}

#[cfg(test)]
impl Row {
    pub(super) fn slots(self, degree: u32) -> std::ops::Range<usize> {
        assert!(degree as usize <= self.pitch);
        self.start..self.start + degree as usize
    }
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct Plan {
    pub shape: Shape,
    pub mixed: mixed::Storage,
    pub raw: Array<f64>,
    pub elements: Array<Vec3>,
    pub pair: Array<Pair>,
    pub coef: Array<f64>,
    pub w: Array<f64>,
    pub invalid: Array<u32>,
    pub capacity: usize,
    pub used: Array<u64>,
    pub order: Array<u32>,
    pub row: Array<Row>,
    pub work: Array<u32>,
    pub bond: Array<f64>,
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
    // Two planes indexed by the live local row count. The first holds
    // angular counts, the second the total number of permuted entries.
    // At most 2^27 images per row by configure_search, so the high bit
    // of an angular count can request FP64 correction.
    pub angles: Array<u32>,
    pub permutation: Array<Slot>,
}

impl Plan {
    #[inline(always)]
    fn active(&self, row: usize) -> usize {
        (self.angles.get(row) & !refine::TAG) as usize
    }

    #[inline(always)]
    fn retained(&self, v: &View, row: usize) -> usize {
        self.angles.get(v.end - v.begin + row) as usize
    }

    // Consecutive lanes usually need the same field of adjacent bonds.
    // Inlining drops unused planes, e.g. the displacement when no
    // virial is requested. Only ZBL models own the last two planes.
    #[inline(always)]
    fn set_bond<const FACTORED: bool>(
        &self,
        slot: usize,
        radius: f64,
        b: Bond,
        rc: Pair,
        virial: bool,
        sums: &mut mixed::Sums,
    ) {
        mixed::accumulate::<FACTORED>(self.shape, radius, &b, rc, sums);
        let w = self.capacity;
        for k in 0..3 {
            // Only a full observation reads the displacement. Force
            // and energy passes need the unit vector and radius.
            if virial {
                self.bond.set(slot + k * w, b.d[k]);
            }
            self.bond.set(slot + (k + 3) * w, b.unit[k]);
        }
        self.bond.set(slot + 6 * w, b.inverse);
        if self.shape.outer > 0. {
            self.bond.set(slot + 7 * w, b.zbl);
            self.bond.set(slot + 8 * w, b.derivative);
        }
    }

    #[inline(always)]
    fn bond(&self, slot: usize) -> Bond {
        let field = |k| self.bond.get(slot + k * self.capacity);
        let zbl = self.shape.outer > 0.;
        Bond {
            d: std::array::from_fn(field),
            unit: std::array::from_fn(|k| field(k + 3)),
            inverse: field(6),
            zbl: if zbl { field(7) } else { 0. },
            derivative: if zbl { field(8) } else { 0. },
        }
    }
}

#[inline(always)]
pub(super) fn plan(v: &View) -> &Plan {
    // SAFETY: Only NEP launches access this table. It lives alongside the
    // rank view and shares the same stream and allocation lifetime.
    unsafe { &*(v.fit as *const Plan) }
}

// Reservation grows inward from opposite ends of the same workspace.
// Four-lane groups pack molecular rows without misaligning dense rows.
// The host reads only DEMAND, and only after a failed reservation.
pub(super) const GROUP: usize = 4;
pub(super) const COUNTERS: usize = 7;
pub(super) const DEMAND: usize = 0;
const OCCUPIED: usize = 1;
const NONEMPTY: usize = 2;
const SHORT_ROWS: usize = 3;
const FRONT: usize = 4;
const BACK: usize = 5;
const SPLIT: usize = 6;

#[inline(always)]
pub(super) fn clear_reservation(v: &View) {
    let p = plan(v);
    let used = p.used;
    used.set(DEMAND, 0);
    used.set(NONEMPTY, 0);
    used.set(FRONT, 0);
    used.set(BACK, 0);
    if p.shape.grouped() {
        for a in 0..p.shape.types {
            used.set(COUNTERS + a, 0);
        }
    }
}

/// The first atomic grants a capacity budget before either cursor can
/// advance. Even on overflow no successful writers overlap. Physical
/// placement can vary without changing any neighbor or reduction order.
#[inline(always)]
pub(super) fn reserve(v: &View, row: usize, count: usize) {
    let p = plan(v);
    if p.shape.grouped() {
        // The network evaluates isolated centers too. Each column in a
        // product is independent, so the order of reservation is immaterial.
        let a = v.atom.get(v.begin + row).species;
        let slot = p.used.reserve(COUNTERS + a, 1) as usize;
        let rows = v.end - v.begin;
        if slot >= rows {
            v.fail(BAD_FORCE);
            return;
        }
        p.order.set(a * rows + slot, row as u32);
    }
    let pitch = count.next_multiple_of(if count <= GROUP { GROUP } else { 32 });
    if pitch == 0 {
        p.row.set(row, Row { start: 0, pitch });
        return;
    }
    p.used.reserve(NONEMPTY, 1);
    let reserved = p.used.reserve(DEMAND, pitch as u64) as usize;
    if reserved + pitch > p.capacity {
        v.flags.raise(REQUIRED, v.stride as u32);
        return;
    }
    let start = if count <= GROUP {
        p.capacity - pitch - p.used.reserve(BACK, pitch as u64) as usize
    } else {
        p.used.reserve(FRONT, pitch as u64) as usize
    };
    p.row.set(row, Row { start, pitch });
    if count <= GROUP {
        // A nonempty short row has exactly one group. Number groups
        // from the back so the front cursor can still advance.
        let group = (p.capacity - start) / GROUP - 1;
        p.work.set(p.capacity / 32 + group, row as u32);
    } else {
        for block in (start / 32)..((start + pitch) / 32) {
            p.work.set(block, row as u32);
        }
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
pub(super) fn radius_and_pair(v: &View, i: usize, j: usize) -> (f64, u32) {
    if v.model.family != 2 {
        return (v.model.cutoff, 0);
    }
    let p = plan(v);
    let pair = v.atom.get(i).species * p.shape.types + v.atom.get(j).species;
    (p.pair.get(pair).radius, pair as u32)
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
                // Exact power-of-two scales throughout the mixed cutoff range.
                short: (angular * (1. / 16.)).max(radial * (1. / 8.)),
                radial2: ((radial * radial).to_bits() >> 32) as u32,
                angular2: ((angular * angular).to_bits() >> 32) as u32,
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
        // Only this thread reads the unscaled weight. Keep the FP64
        // row in place for the adjoint or for short-contact corrections.
        p.raw.set(species * s.network() + neuron * s.inputs + q, w);
        if s.tile == 0 {
            p.w.set(t, w);
        } else {
            // The allocator zeroes all padding. Lay out both directions
            // in the read order of the selected matrix product.
            let side = s.tile;
            let block = 2 * species * side * side;
            let index = |row, col| {
                if s.batch != 0 {
                    batch::weight_index(side, row, col)
                } else {
                    mixed::weight_index(side, row, col)
                }
            };
            let w = if s.batch != 0 {
                batch::weight(w as f32)
            } else {
                w as f32
            };
            p.mixed.w.set(block + index(neuron, q), w);
            p.mixed.w.set(block + side * side + index(q, neuron), w);
        }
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
        let store = |k, x: f64| {
            if s.tile == 0 {
                p.coef.set(dst + k, x);
            } else {
                // This thread owns all the orders of one pair/channel.
                // Retain the folded FP64 values without a second table.
                p.raw.set(src + k * pairs, x);
                p.mixed
                    .coef
                    .set(mixed::coefficient(s, pair, n, k), x as f32);
            }
        };
        let mut terms = [0.; 32];
        terms[0] = p.raw.get(src);
        for (k, term) in terms.iter_mut().enumerate().take(basis).skip(1) {
            let w = p.raw.get(src + k * pairs);
            let half = 0.5 * w;
            if 2. * half != w {
                invalid_parameter(p, s.types + pair, BAD_COEFFICIENT);
            }
            *term = half;
            store(k, half);
        }
        let first = crate::exact::sum(terms[..basis].iter().copied());
        if !first.is_finite() {
            invalid_parameter(p, s.types + pair, BAD_COEFFICIENT);
        }
        store(0, first);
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
fn project<const N: usize, const TILE: usize, const MONO_RADIAL: bool>(
    p: &Plan,
    (slot, stride): (usize, usize),
    (base, step): (usize, usize),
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
    if MONO_RADIAL && p.shape.radial_map != 0 {
        orders!(0, k, {
            if k < basis {
                p.g.set(slot + k * stride, f[k]);
                p.dg.set(slot + k * stride, df[k]);
            }
        });
        return;
    }
    // The long form loads a basis value and slope from local memory
    // once for four channels. Shorter forms keep the basis in registers
    // with one channel at a time. Preserve coefficient order in each
    // sum and guard the final partial group for arbitrary widths.
    let mut ch = 0;
    while ch < n {
        let mut value = [0.; TILE];
        let mut slope = [0.; TILE];
        orders!(0, k, {
            if k < basis {
                for j in 0..TILE {
                    if j == 0 || ch + j < n {
                        let w = p.coef.get(base + ((ch + j) * basis + k) * step);
                        value[j] = w.mul_add(f[k], value[j]);
                        slope[j] = w.mul_add(df[k], slope[j]);
                    }
                }
            }
        });
        for j in 0..TILE {
            if j == 0 || ch + j < n {
                p.g.set(slot + (ch + j) * stride, value[j]);
                p.dg.set(slot + (ch + j) * stride, slope[j]);
                if pitch != 0 {
                    p.g.set(other + (ch + j) * pitch, value[j]);
                    p.dg.set(other + (ch + j) * pitch, slope[j]);
                }
            }
        }
        ch += TILE;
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
fn resolve<const FACTORED: bool>(
    v: &View,
    p: &Plan,
    i: usize,
    t: usize,
    slot: usize,
    virial: bool,
    sums: &mut mixed::Sums,
) -> Resolved {
    let s = p.shape;
    let e = v.edge.get(t);
    let pair = if FACTORED { 0 } else { e.pair as usize };
    let rc = p.pair.get(pair);
    // At short range, cancellation between site energies can expose
    // errors even with the stabilized radial recurrence. Correct the
    // whole site throughout that interval. Keep the separate angular
    // guard for fits with a longer angular cutoff and a large 1/r.
    let classify = |r: f64| Resolved {
        included: s.nc != 0 && mixed::within(r, rc.angular),
        close: s.tile != 0 && mixed::within(r, rc.short),
        radius: r,
        pair: pair as u32,
    };
    let cell = v.force_cell();
    let a = v.p.get(i);
    let b = v.p.get(e.j());
    if s.tile != 0
        && let Some((r, bond)) = mixed::bounded(cell, a, b, e.shift, rc, s.outer)
    {
        p.set_bond::<FACTORED>(slot, r, bond, rc, virial, sums);
        return classify(r);
    }
    // Retaining the shift table's high and low words across the
    // comparison reduces occupancy in this larger kernel.
    let (inside, d) = interaction::<false>(cell, a, b, e.shift, rc.radius, 0.);
    let mut bond = Bond::default();
    if !inside || maxabs(d) == 0. {
        if inside {
            v.fail(OVERLAP);
        }
        p.set_bond::<FACTORED>(slot, 0., bond, rc, virial, sums);
        return classify(0.);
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
    // A negative reciprocal tags the scaled subnormal path. This avoids
    // rereading all three displacements to repeat the test in reverse.
    bond.inverse = if d2 < f64::MIN_POSITIVE {
        -inverse
    } else {
        inverse
    };
    if s.outer > 0. && r < s.outer {
        (bond.zbl, bond.derivative) = repulsion(s, rc, r);
    }
    p.set_bond::<FACTORED>(slot, r, bond, rc, virial, sums);
    classify(r)
}

/// Large grids have enough centers to fill warps with short rows. Round
/// the first region to a whole warp so no ballot crosses the boundary.
#[inline(always)]
pub(super) fn short_lanes(rows: usize) -> usize {
    if rows < 32 * 32 {
        0
    } else {
        (rows * GROUP).next_multiple_of(32)
    }
}

/// Cover the short groups and one warp per possible long row.
/// For isolated selections the live count can be smaller than capacity.
pub(super) fn assembly_lanes(rows: usize) -> usize {
    rows * 32 + short_lanes(rows)
}

/// One group per center, in directed neighbor order. Store angular entries
/// from the left and other entries from the right, with no host count or
/// global atomics. Each retained edge has a unique position in this map.
/// Only the factored single-species entry needs radial accumulators
/// live across the loop over neighbors.
pub(super) fn geometry<const FACTORED: bool>(v: &View, p: &Plan, virial: bool) {
    let rows = v.end - v.begin;
    if rows == 0 || v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    if index() == 0 && v.root.get(REBUILD) != 0 {
        let used = p.used.get(DEMAND);
        // Decide once per rebuild from live row lengths. Exclude empty
        // rows so a compact cluster surrounded by vacuum stays dense.
        // Below 1.5 warps per nonempty row, most rows fit one warp.
        p.used
            .set(SHORT_ROWS, u64::from(used < p.used.get(NONEMPTY) * 48));
        p.used.set(OCCUPIED, used);
        p.used.set(SPLIT, p.used.get(FRONT));
        if p.shape.grouped() {
            // Publish counts for this list before resetting the cursors.
            for a in 0..p.shape.types {
                p.used
                    .set(COUNTERS + p.shape.types + a, p.used.get(COUNTERS + a));
            }
        }
        clear_reservation(v);
    }
    let split = short_lanes(rows);
    if index() < split {
        let row = index() / GROUP;
        let i = v.begin + row;
        let lane = index() % GROUP;
        // Even padding and the groups for long rows must join the ballot.
        let degree = if row < rows {
            v.degree.get(i) as usize
        } else {
            GROUP + 1
        };
        let short = degree <= GROUP;
        let span = if short {
            p.row.get(row)
        } else {
            Row { start: 0, pitch: 0 }
        };
        let mut sums = mixed::Sums::default();
        let bond = if short && lane < degree {
            resolve::<FACTORED>(
                v,
                p,
                i,
                row * v.stride + lane,
                span.start + lane,
                virial,
                &mut sums,
            )
        } else {
            Resolved::default()
        };
        let first = warp::lane_id() as usize - lane;
        let repeated = mixed::short_quartet(p.shape, bond.radius, ((1 << GROUP) - 1) << first);
        let mask = warp::ballot_sync(u32::MAX, bond.included);
        let flagged = warp::ballot_sync(u32::MAX, bond.close | repeated);
        let symmetric = mixed::symmetric::<GROUP>(p.shape, &sums);
        if short {
            if FACTORED {
                mixed::store_radial::<true>(p, row, lane, &sums);
            }
            let bits = (mask >> first) & ((1 << GROUP) - 1);
            if lane < degree {
                let before = (bits & ((1 << lane) - 1)).count_ones() as usize;
                let dest = if bond.included {
                    before
                } else {
                    span.pitch - 1 - (lane - before)
                };
                p.permutation.set(
                    span.start + dest,
                    Slot {
                        edge: lane as u32,
                        pair: bond.pair,
                        radius: bond.radius,
                    },
                );
            }
            if lane == 0 {
                p.angles.set(row + rows, degree as u32);
                let retry = (flagged >> first) & ((1 << GROUP) - 1) != 0;
                p.angles
                    .set(row, refine::tag(bits.count_ones(), retry || symmetric));
            }
        }
        return;
    }
    let row = (index() - split) / 32;
    let i = v.begin + row;
    if row >= rows || (split != 0 && v.degree.get(i) as usize <= GROUP) {
        return;
    }
    let span = p.row.get(row);
    let degree = v.degree.get(i) as usize;
    let lane = warp::lane_id() as usize;
    let mut active = 0;
    let mut retained = 0_u32;
    let mut sums = mixed::Sums::default();
    let mut retry = false;
    let mut repeated = false;
    let mut previous = mixed::RadiusGroup::default();
    let mut base = 0;
    while base < degree {
        let k = base + lane;
        let bond = if k < degree {
            resolve::<FACTORED>(
                v,
                p,
                i,
                row * v.stride + k,
                span.start + k,
                virial,
                &mut sums,
            )
        } else {
            Resolved::default()
        };
        retry |= bond.close;
        let bits = warp::ballot_sync(u32::MAX, bond.included);
        // Zero marks a buffered image outside all three interactions.
        // In the mixed layout even the radial projection follows the
        // permutation. Omit these entries from both passes and explicitly
        // clear their gradients for the gather over the original list.
        let include = p.shape.tile == 0 || bond.radius.to_bits() != 0;
        let live = warp::ballot_sync(u32::MAX, k < degree && include);
        if !repeated {
            repeated = mixed::shell_quartet(
                p.shape,
                bond.radius,
                retained,
                live,
                degree,
                base + 32 >= degree,
                &mut previous,
            );
        }
        if k < degree && !include {
            p.gradient.set(span.start + k, [0.; 3]);
        } else if k < degree {
            let seen = ((live & warp::lanemask_lt()).count_ones() + retained) as usize;
            let before = (bits & warp::lanemask_lt()).count_ones() as usize + active;
            let dest = if bond.included {
                before
            } else {
                span.pitch - 1 - (seen - before)
            };
            p.permutation.set(
                span.start + dest,
                Slot {
                    edge: k as u32,
                    pair: bond.pair,
                    radius: bond.radius,
                },
            );
        }
        active += bits.count_ones() as usize;
        retained += live.count_ones();
        base += 32;
    }
    if FACTORED {
        mixed::store_radial::<false>(p, row, lane, &sums);
    }
    let flagged = warp::any_sync(u32::MAX, retry) || repeated;
    let symmetric = mixed::symmetric::<32>(p.shape, &sums);
    if lane == 0 {
        p.angles.set(rows + row, retained);
        p.angles
            .set(row, refine::tag(active as u32, flagged || symmetric));
    }
}

#[inline(always)]
fn edge(p: &Plan, span: Row, pos: usize, active: usize) -> Slot {
    let slot = if pos < active {
        pos
    } else {
        span.pitch - 1 - (pos - active)
    };
    p.permutation.get(span.start + slot)
}

#[inline(always)]
fn edge_task<const PROJECT: bool>(v: &View, p: &Plan) -> Option<(usize, Row, usize)> {
    if v.begin == v.end || v.failed() || v.flags.get(REQUIRED) != 0 {
        return None;
    }
    let used = p.used.get(OCCUPIED) as usize;
    let thread = index();
    if thread >= used {
        return None;
    }
    // Skip the unused gap. The split between the two runs is warp-aligned.
    let (slot, block) = if thread < p.used.get(SPLIT) as usize {
        (thread, thread / 32)
    } else {
        // The last active thread maps to the final physical slot.
        let group = (used - 1 - thread) / GROUP;
        (thread + (p.capacity - used), p.capacity / 32 + group)
    };
    let row = p.work.get(block) as usize;
    let span = p.row.get(row);
    let pos = slot - span.start;
    // On one rank the ordered rows are complete before projection.
    // Use all edge lanes to map the original slots, including inactive
    // neighbors that have no work in the projection permutation.
    if PROJECT && v.ranks == 1 && v.flags.get(REBUILD) != 0 {
        let i = v.begin + row;
        if pos < v.degree.get(i) as usize {
            let neighbor = v.edge.get(row * v.stride + pos);
            p.reverse.set(slot, reverse(v, i, neighbor, v, p));
        }
    }
    if pos >= p.retained(v, row) {
        return None;
    }
    Some((row, span, pos))
}

/// Keep the radial channels in original order and the angular channels
/// compact. Their cutoffs and species ranges are independent.
pub(super) fn bonds<const N: usize, const MONO: bool, const TILE: usize>(v: &View) {
    let p = plan(v);
    let Some((row, span, pos)) = edge_task::<true>(v, p) else {
        return;
    };
    let s = p.shape;
    let active = p.angles.get(row) as usize;
    let location = edge(p, span, pos, active);
    let k = location.edge as usize;
    let t = span.start + k;
    let e = v.edge.get(row * v.stride + k);
    let pair = if MONO { 0 } else { location.pair as usize };
    let rc = p.pair.get(pair);
    let bond = p.bond(t);
    let r = location.radius;
    let start = pair * s.coeffs();
    let base = span.start * s.edge_channels();
    if r > 0. && r < rc.radial {
        // A one-element fit has the same radial law in both directions.
        // On a buffered step the reverse slots are already available.
        // In a local pair only the lower index writes both.
        // Reversing a bond negates the displacement, so both sides
        // take the same radius branch. Short rows, self images, rebuilds
        // and cross-rank pairs retain one writer per directed edge.
        let i = v.begin + row;
        let shared = MONO
            && s.radial_map == 0
            && p.used.get(SHORT_ROWS) == 0
            && v.root.get(REBUILD) == 0
            && i != e.j()
            && e.j() >= v.begin
            && e.j() < v.end;
        if !shared || i < e.j() {
            let other = if shared {
                let reverse = p.reverse.get(t).index_from(p.gradient);
                let b = p.row.get(e.j() - v.begin);
                (b.start * s.channels() + (reverse - b.start), b.pitch)
            } else {
                (0, 0)
            };
            project::<N, TILE, MONO>(
                p,
                (base + k, span.pitch),
                (start, 1),
                r,
                rc.inv_radial,
                (s.br, s.nr),
                other,
            );
        }
    } else {
        zero_channels(p, base + k, span.pitch, s.radial_planes());
    }
    if pos < active {
        project::<N, TILE, false>(
            p,
            (base + s.radial_planes() * span.pitch + pos, span.pitch),
            (start + s.nr * s.br, 1),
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

/// One warp per radial channel. Angular work is split over harmonics
/// and groups of four channels so each lane can reuse the same direction.
pub(super) fn moments(v: &View) {
    let p = plan(v);
    let s = p.shape;
    let row = environment();
    let t = index();
    let i = v.begin + row;
    let radial = s.radial_planes() * 32;
    if i >= v.end
        || t >= radial + s.na.div_ceil(2) * s.nc
        || v.failed()
        || v.flags.get(REQUIRED) != 0
    {
        return;
    }
    let span = p.row.get(row);
    let slot = span.start * s.edge_channels();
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
        let q = (t - radial) / s.nc * 2;
        let m = (t - radial) % s.nc;
        let base = (row * s.na + q) * s.nc + m;
        let first = slot + (s.radial_planes() + q) * span.pitch;
        let mut t = [0.; 2];
        let count = p.angles.get(row) as usize;
        for k in 0..count {
            let y = p.y.get((span.start + k) * s.nc + m);
            t[0] = y.mul_add(p.g.get(first + k), t[0]);
            if q + 1 < s.na {
                t[1] = y.mul_add(p.g.get(first + span.pitch + k), t[1]);
            }
        }
        p.moment.set(base, t[0]);
        if q + 1 < s.na {
            p.moment.set(base + s.nc, t[1]);
        }
    }
}

/// A single-species matrix C is the same on every bond. Apply C to
/// each center's basis sums and Cᵀ to the corresponding adjoints.
/// Both vectors fit in the radial prefix of a row and in one warp.
pub(super) fn radial_map(v: &View, back: bool) {
    let row = index() / 32;
    if row >= v.end - v.begin || v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    let p = plan(v);
    let s = p.shape;
    let (data, input, output) = if back {
        (p.dq, s.nr, s.br)
    } else {
        (p.q, s.br, s.nr)
    };
    let lane = warp::lane_id() as usize;
    let slot = row * s.inputs + lane;
    let x = if lane < input { data.get(slot) } else { 0. };
    // Padded lanes also take part in each shuffle.
    let n = if lane < output { lane } else { 0 };
    let mut sum = 0.;
    for k in 0..input {
        let w = p.coef.get(if back { k * s.br + n } else { n * s.br + k });
        let value = warp::shuffle_f64_sync(u32::MAX, x, k as u32);
        sum = w.mul_add(value, sum);
    }
    // Finish all reads before overwriting the vector in place.
    warp::sync_mask(u32::MAX);
    if lane < output {
        data.set(slot, sum);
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
    let q = if BACK { p.dq } else { p.q };
    bands::channel::<f64, BACK, TERMS>(
        s,
        n,
        p.moment.offset(t * s.nc),
        q.offset(row * s.inputs),
        p.adjoint.offset(row * s.na * s.nc + n),
    );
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
    let t = index();
    let row = t / s.inputs;
    let q = t % s.inputs;
    if v.begin + row >= v.end || v.failed() || v.flags.get(REQUIRED) != 0 {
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
    let Some((row, span, pos)) = edge_task::<false>(v, p) else {
        return;
    };
    let active = p.angles.get(row) as usize;
    let k = edge(p, span, pos, active).edge as usize;
    let t = span.start + k;
    let angular = if pos < active { active } else { 0 };
    p.gradient
        .set(t, gradient::<C>(p, row, span, k, pos, angular, p.bond(t)));
}

/// The full FP64 workspace and the correction kernel's shared tile
/// use the same chain rule. An angular count of zero marks a radial
/// edge. A lone angular neighbor has no tangential contribution.
#[inline(always)]
fn gradient<const C: usize>(
    p: &Plan,
    row: usize,
    span: Row,
    k: usize,
    pos: usize,
    angular: usize,
    bond: Bond,
) -> Vec3 {
    let s = p.shape;
    let channels = s.radial_planes() + s.na;
    let start = span.start * channels + k;
    let mut radial = bond.derivative;
    for n in 0..s.radial_planes() {
        radial =
            p.dg.get(start + n * span.pitch)
                .mul_add(p.dq.get(row * s.inputs + n), radial);
    }
    let mut tangent = [0.; 3];
    if angular != 0 {
        let start = span.start * channels + s.radial_planes() * span.pitch + pos;
        let harmonics = p.y.offset((span.start + pos) * s.nc);
        // SAFETY: This bond has nc consecutive harmonics from the completed
        // forward pass. No other write to y occurs until the next iteration.
        let y = unsafe { harmonics.slice(s.nc) };
        let weight = if bond.inverse < 0. { CONTACT } else { 1. };
        let g = bands::contract::<f64, C, false>(
            s,
            span.pitch,
            |i| (p.g.get(start + i), p.dg.get(start + i)),
            p.adjoint.offset(row * s.na * s.nc),
            y,
            &mut radial,
            weight,
        );
        if angular > 1 {
            tangent = angular::angular_gradient(bond.unit, bond.inverse.abs(), y, &g, s.degree);
        }
    }
    add(mul(bond.unit, radial), tangent)
}

/// Only read the opposite row after its owner has finished building
/// the list. With peers, wait until the primary gathers the gradients.
/// Check the reverse image even for a self edge. Its force is exactly
/// zero, so a cached null address suppresses the subtraction.
#[inline(always)]
fn reverse(primary: &View, i: usize, edge: Edge, remote: &View, p: &Plan) -> Array<Vec3> {
    let Some(k) = super::force::reverse_slot(remote, i, edge) else {
        primary.fail(BAD_REVERSE);
        return Array::default();
    };
    if i == edge.j() {
        return Array::default();
    }
    p.gradient
        .offset(p.row.get(edge.j() - remote.begin).start + k)
}

/// G_ij is the derivative of the site energy at i with respect to r_ij.
/// Return G_ij for the virial and G_ij - G_ji for the atomic force.
#[inline(always)]
fn gather(v: &View, p: &Plan, i: usize, t: usize, edge: impl FnOnce() -> Edge) -> (Vec3, Vec3) {
    let other = if v.ranks != 1 && v.flags.get(REBUILD) != 0 {
        let e = edge();
        let remote = owner(v, e.j());
        let target = reverse(v, i, e, remote, plan(remote));
        p.reverse.set(t, target);
        target
    } else {
        p.reverse.get(t)
    };
    let g = p.gradient.get(t);
    (g, difference(g, other))
}

#[inline(always)]
fn difference(g: Vec3, other: Array<Vec3>) -> Vec3 {
    if other.is_null() {
        [0.; 3]
    } else {
        sub(g, other.get(0))
    }
}

#[inline(always)]
fn publish<const KICK: bool>(v: &View, i: usize, total: Vec3, kinetic: bool) {
    if !finite(total) {
        v.fail(BAD_FORCE);
    }
    v.f.set(i, total);
    if KICK {
        super::dynamics::kick_at(v, i, total, kinetic);
    }
}

#[inline(always)]
fn add_observables(site: &mut Site, bond: Bond, g: Vec3, need: u32) {
    site.energy += bond.zbl;
    if need >= 3 {
        for (line, d) in site.virial.iter_mut().zip(bond.d) {
            *line = std::array::from_fn(|j| (-d).mul_add(g[j], line[j]));
        }
    }
}

/// A short row uses the same FP64 sum as a warp. Each lane first
/// handles its share of the 32 partial energies, including the ZBL
/// term in the first group. Fold the upper stages of the warp sum
/// locally. The last stages exchange values between the group lanes.
#[inline(always)]
fn short_energy(p: &Plan, row: usize, lane: usize, zbl: f64) -> f64 {
    const PARTS: usize = 32 / GROUP;
    let width = p.shape.hidden;
    let mut parts = [0.; PARTS];
    parts[0] = zbl;
    let mut h = lane;
    while h < width {
        for (j, x) in parts.iter_mut().enumerate() {
            if h + j * GROUP < width {
                *x += p.activation.get(row * width + h + j * GROUP);
            }
        }
        h += 32;
    }
    let mut stride = PARTS / 2;
    while stride != 0 {
        for i in 0..stride {
            parts[i] += parts[i + stride];
        }
        stride /= 2;
    }
    parts[0]
}

#[inline(always)]
fn group_sum(mut x: f64) -> f64 {
    let mut shift = GROUP as u32 / 2;
    while shift > 0 {
        x += warp::shuffle_down_f64_sync(u32::MAX, x, shift);
        shift /= 2;
    }
    x
}

/// Inactive groups and padding must still join the shuffles.
#[inline(always)]
fn assemble_short<const KICK: bool>(v: &View, need: u32, kinetic: bool) {
    let i = index() / GROUP;
    let lane = index() % GROUP;
    let degree = if i < v.n {
        v.degree.get(i) as usize
    } else {
        GROUP + 1
    };
    let mut f = [0.; 3];
    let mut site = Site::default();
    let mut bias = 0.;
    if degree <= GROUP {
        let rank = owner(v, i);
        let row = i - rank.begin;
        let p = plan(rank);
        if lane < degree {
            let edge = || rank.edge.get(row * rank.stride + lane);
            let t = p.row.get(row).start + lane;
            let (g, force) = gather(v, p, i, t, edge);
            f = add(f, force);
            if need >= 2 {
                add_observables(&mut site, p.bond(t), g, need);
            }
        }
        if need >= 2 {
            site.energy = short_energy(p, row, lane, site.energy);
            bias = p.raw.get(p.shape.types * p.shape.network());
        }
    }
    f = f.map(group_sum);
    if need >= 2 {
        site.energy = group_sum(site.energy) - bias;
    }
    if need >= 3 {
        for line in &mut site.virial {
            *line = line.map(group_sum);
        }
    }
    if degree <= GROUP && lane == 0 {
        publish::<KICK>(v, i, f, kinetic);
        if need >= 2 {
            v.site.set(i, site);
        }
    }
}

/// On one rank, projection supplies reverse slots even on a rebuild.
/// Short groups and rows on other ranks retain their own indexing.
#[inline(always)]
pub(super) fn kick(v: &View, p: &Plan, address: u64, kinetic: bool) {
    let split = short_lanes(v.n);
    if v.ranks != 1 || index() < split {
        return assemble::<true, true>(view(address), 0, kinetic);
    }
    let i = (index() - split) / 32;
    if i >= v.n || v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    let degree = v.degree.get(i) as usize;
    if split != 0 && degree <= GROUP {
        return;
    }
    let start = p.row.get(i).start;
    let read = |k| difference(p.gradient.get(start + k), p.reverse.get(start + k));
    let mut k = warp::lane_id() as usize;
    let mut f = [0.; 3];
    // Issue two independent pairs of reads before either dependent
    // addition. Keep the order of the single-warp reduction unchanged.
    while k + 32 < degree {
        let a = read(k);
        let b = read(k + 32);
        f = add(add(f, a), b);
        k += 64;
    }
    if k < degree {
        f = add(f, read(k));
    }
    let total = [sum(f[0]), sum(f[1]), sum(f[2])];
    if warp::lane_id() == 0 {
        publish::<true>(v, i, total, kinetic);
    }
}

/// Gather in the same row order on every decomposition. The force-only
/// variant also handles the second kick and optional kinetic terms.
#[inline(always)]
pub(super) fn assemble<const KICK: bool, const GROUPS: bool>(v: &View, need: u32, kinetic: bool) {
    if v.failed() || v.flags.get(REQUIRED) != 0 {
        return;
    }
    let split = if GROUPS { short_lanes(v.n) } else { 0 };
    if index() < split {
        return assemble_short::<KICK>(v, need, kinetic);
    }
    let i = (index() - split) / 32;
    if i >= v.n || (split != 0 && v.degree.get(i) as usize <= GROUP) {
        return;
    }
    let rank = owner(v, i);
    let row = i - rank.begin;
    let p = plan(rank);
    let s = p.shape;
    let lane = warp::lane_id() as usize;
    let mut f = [0.; 3];
    let mut site = Site::default();
    let mut k = lane;
    let span = p.row.get(row);
    while k < v.degree.get(i) as usize {
        let t = span.start + k;
        let edge = || rank.edge.get(row * rank.stride + k);
        let (g, force) = gather(v, p, i, t, edge);
        f = add(f, force);
        if need >= 2 {
            add_observables(&mut site, p.bond(t), g, need);
        }
        k += 32;
    }
    let total = [sum(f[0]), sum(f[1]), sum(f[2])];
    if need >= 2 {
        let mut h = lane;
        while h < s.hidden {
            site.energy += p.activation.get(row * s.hidden + h);
            h += 32;
        }
        site.energy = sum(site.energy) - p.raw.get(s.types * s.network());
    }
    if need >= 3 {
        for line in &mut site.virial {
            for x in line {
                *x = sum(*x);
            }
        }
    }
    if lane == 0 {
        publish::<KICK>(v, i, total, kinetic);
        if need >= 2 {
            v.site.set(i, site);
        }
    }
}
