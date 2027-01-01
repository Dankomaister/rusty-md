//! Scalar instructions compiled from the protocol AST. Each straight-line
//! range runs in one lane. Predicate masks, history reads and controller
//! updates all consume device registers. Integer operands retain 128 bits.
mod trig;
use super::{analysis::Record, query::*, storage::*};
use crate::protocol::expr::{Binary, Field, math};
use cuda_device::{SharedArray, warp};
use std::cmp::Ordering;

pub(crate) const LITERAL: u32 = 20;
pub(crate) const LOAD: u32 = 21;
pub(crate) const NEGATE: u32 = 22;
pub(crate) const TRUTH: u32 = 23;
pub(crate) const GROUP: u32 = 24;
pub(crate) const ATOM: u32 = 25;
pub(crate) const MATH: u32 = 26;
pub(crate) const ABS: u32 = 27;
pub(crate) const MIN: u32 = 28;
pub(crate) const MAX: u32 = 29;
pub(crate) const READ: u32 = 30;
pub(crate) const FIELD: u32 = 31;
pub(crate) const BINARY: u32 = 32;
pub(super) const FORWARD: u32 = 33;
pub(super) const INSERT_ROW: u32 = 34;
pub(super) const DELETE_ROW: u32 = 35;
pub(super) const ROW_STATUS: u32 = 36;

pub(super) const NONFINITE: u32 = 201;
pub(super) const OVERFLOW: u32 = 202;
pub(super) const DIV_ZERO: u32 = 203;
pub(super) const EMPTY_LAST: u32 = 204;
pub(super) const EMPTY_TEMP: u32 = 205;
pub(super) const EMPTY_THERMO: u32 = 206;
pub(super) const NO_SAMPLE: u32 = 207;
pub(super) const NO_ID: u32 = 208;
pub(super) const BAD_INDEX: u32 = 209;
pub(super) const BAD_BIN: u32 = 210;
pub(super) const INDEX_TYPE: u32 = 211;
pub(super) const BIN_TYPE: u32 = 212;
pub(super) const MISSING: u32 = 213;

impl Scalar {
    pub fn truth(self) -> bool {
        if self.real == 0 {
            self.lo != 0 || self.hi != 0
        } else {
            self.float() != 0.
        }
    }
    fn boolean(b: bool) -> Self {
        Self::integer(b as i128)
    }
    // Truncation for mixed comparisons and integer-only arguments. The
    // caller first excludes real operands outside the signed 128-bit range.
    fn truncated(self) -> i128 {
        if self.real == 0 {
            return self.int();
        }
        let exp = ((self.lo >> 52) & 2047) as i32 - 1023;
        if exp < 0 {
            return 0;
        }
        let mant = (self.lo & ((1u64 << 52) - 1)) | 1 << 52;
        let x = if exp <= 52 {
            (mant >> (52 - exp)) as i128
        } else {
            (mant as i128) << (exp - 52)
        };
        if self.lo >> 63 != 0 {
            x.wrapping_neg()
        } else {
            x
        }
    }
    pub fn whole(self) -> bool {
        if self.real == 0 {
            return true;
        }
        let f = self.float();
        f >= -2f64.powi(127) && f < 2f64.powi(127) && f.trunc() == f
    }
    pub fn unsigned(self) -> bool {
        if self.real == 0 {
            self.hi == 0
        } else {
            self.whole() && self.float() >= 0. && self.float() < 2f64.powi(64)
        }
    }
    pub fn signed(self) -> bool {
        if self.real == 0 {
            self.int() == self.lo as i64 as i128
        } else {
            self.whole() && self.float() >= -2f64.powi(63) && self.float() < 2f64.powi(63)
        }
    }
    pub fn bits(self) -> u64 {
        self.truncated() as u64
    }
    fn mixed(self, b: Self) -> Ordering {
        let r = b.float();
        if r >= 2f64.powi(127) {
            return Ordering::Less;
        }
        if r < -2f64.powi(127) {
            return Ordering::Greater;
        }
        let cmp = self.int().cmp(&b.truncated());
        if cmp != Ordering::Equal {
            return cmp;
        }
        if r > r.trunc() {
            Ordering::Less
        } else if r < r.trunc() {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }
    fn cmp(self, y: Self) -> Ordering {
        if self.real == 0 {
            if y.real == 0 {
                self.int().cmp(&y.int())
            } else {
                self.mixed(y)
            }
        } else if y.real == 0 {
            y.mixed(self).reverse()
        } else {
            let (a, b) = (self.float(), y.float());
            if a < b {
                Ordering::Less
            } else if a > b {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

// Only lane zero evaluates the scalar range. Earlier reductions and
// later consumers use the table's atomic word at kernel boundaries.
// Preserve the same maximum within the range, including ROW_STATUS.
struct Evaluation<'a> {
    table: &'a Table,
    error: core::cell::Cell<u32>,
}

impl Evaluation<'_> {
    fn fail(&self, code: u32) {
        self.error.set(self.error.get().max(code));
    }
}

fn report(t: &Evaluation<'_>, code: u32, x: Scalar) -> Scalar {
    t.table.detail.set(0, x);
    t.fail(code);
    Scalar::default()
}

fn overflow(t: &Evaluation<'_>, (x, bad): (i128, bool)) -> Scalar {
    if bad {
        t.fail(OVERFLOW);
    }
    Scalar::integer(x)
}

fn product(t: &Evaluation<'_>, i: i128, j: i128) -> Scalar {
    let (a, b) = (i.unsigned_abs(), j.unsigned_abs());
    let (lo, hi) = (a as u64 as u128, a >> 64);
    let (low, high) = (b as u64 as u128, b >> 64);
    if hi != 0 && high != 0 {
        t.fail(OVERFLOW);
        return Scalar::default();
    }
    let cross = lo * high + hi * low;
    let (v, carry) = (lo * low).overflowing_add(cross << 64);
    let neg = (i < 0) != (j < 0);
    if cross >> 64 != 0 || carry || v > (i128::MAX as u128 + neg as u128) {
        t.fail(OVERFLOW);
    }
    Scalar::integer(if neg {
        (v as i128).wrapping_neg()
    } else {
        v as i128
    })
}

// NVPTX has no native 128-bit divide. Word-sized positive magnitudes cover
// the common index arithmetic. Long division preserves the remainder when
// a signed ID or literal occupies both limbs.
fn quotient(a: u128, b: u128) -> (u128, u128) {
    if a < b {
        return (0, a);
    }
    if a >> 64 == 0 {
        return ((a as u64 / b as u64) as u128, (a as u64 % b as u64) as u128);
    }
    let mut r = a;
    let mut q = 0;
    for k in (0..=b.leading_zeros() - a.leading_zeros()).rev() {
        let d = b << k;
        if r >= d {
            r -= d;
            q |= 1u128 << k;
        }
    }
    (q, r)
}

fn binary(t: &Evaluation<'_>, op: usize, x: Scalar, y: Scalar) -> Scalar {
    use Binary::*;
    let (a, b) = (x.float(), y.float());
    if (op == Div as usize || op == Rem as usize) && b == 0. {
        return report(t, DIV_ZERO, y);
    }
    if x.real == 0 && y.real == 0 {
        let (i, j) = (x.int(), y.int());
        if op == Add as usize {
            return overflow(t, i.overflowing_add(j));
        }
        if op == Sub as usize {
            return overflow(t, i.overflowing_sub(j));
        }
        if op == Mul as usize {
            return product(t, i, j);
        }
        if op == Div as usize || op == Rem as usize {
            if i == i128::MIN && j == -1 {
                if op == Rem as usize {
                    return report(t, OVERFLOW, x);
                }
                return Scalar::number(a / b);
            }
            let (q, r) = quotient(i.unsigned_abs(), j.unsigned_abs());
            if op == Rem as usize {
                return Scalar::integer(if i < 0 { -(r as i128) } else { r as i128 });
            }
            if r == 0 {
                return Scalar::integer(if (i < 0) != (j < 0) {
                    (q as i128).wrapping_neg()
                } else {
                    q as i128
                });
            }
        }
    }
    if op == And as usize {
        return Scalar::boolean(x.truth() && y.truth());
    }
    if op == Or as usize {
        return Scalar::boolean(x.truth() || y.truth());
    }
    if op >= Eq as usize {
        let cmp = x.cmp(y);
        return Scalar::boolean(match op {
            k if k == Eq as usize => cmp.is_eq(),
            k if k == Ne as usize => cmp.is_ne(),
            k if k == Lt as usize => cmp.is_lt(),
            k if k == Le as usize => cmp.is_le(),
            k if k == Gt as usize => cmp.is_gt(),
            _ => cmp.is_ge(),
        });
    }
    Scalar::number(match op {
        k if k == Add as usize => a + b,
        k if k == Sub as usize => a - b,
        k if k == Mul as usize => a * b,
        k if k == Div as usize => a / b,
        k if k == Rem as usize => a % b,
        _ => a.powf(b),
    })
}

fn field(v: &View, t: &Evaluation<'_>, o: Op) -> Scalar {
    use Field::*;
    let obs = v.obs.get(0);
    let scope = o.c != 0;
    let s = if scope {
        t.table.sums.get(o.c - 1)
    } else {
        Summary::default()
    };
    let selected = |i| !scope || t.table.mask(o.c - 1).get(i) != 0;
    let f = o.a;
    if !scope && o.d > o.b {
        t.fail(MISSING);
        return Scalar::default();
    }
    match f {
        k if k == HasChain as usize => return Scalar::boolean(o.b != 0 && v.bath.get(0).mode == 1),
        k if k == HasVirial as usize => return Scalar::boolean(o.b == 3),
        k if k >= Wxx as usize && k <= Wzz as usize => {
            let i = k - Wxx as usize;
            return Scalar::number(obs.virial[i / 3][i % 3]);
        }
        k if k == Step as usize => return Scalar::integer(obs.step as i128),
        k if k == Builds as usize => return Scalar::integer(v.counters.get(0).builds as i128),
        k if k == Evaluations as usize => return Scalar::integer(v.counters.get(0).forces as i128),
        k if k == Edits as usize => return Scalar::integer(v.counters.get(0).edits as i128),
        k if k == Atoms as usize => return Scalar::integer(if scope { s.n } else { v.n } as i128),
        k if k == LastId as usize => {
            for i in (0..v.n).rev() {
                if selected(i) {
                    return Scalar::integer(v.atom.get(i).id as i128);
                }
            }
            t.fail(EMPTY_LAST);
            return Scalar::default();
        }
        _ => {}
    }
    Scalar::number(match f {
        k if k == Time as usize => obs.time,
        k if k == Timestep as usize => v.dt,
        k if k == Skin as usize => v.skin,
        k if k == TargetTemperature as usize => obs.target,
        k if k == Volume as usize => v.cell.get(0).volume,
        k if k == Temperature as usize => {
            if scope {
                if s.n == 0 {
                    t.fail(EMPTY_TEMP);
                }
                s.temperature
            } else {
                obs.temperature
            }
        }
        k if k == Kinetic as usize => {
            if scope {
                s.kinetic
            } else {
                obs.kinetic
            }
        }
        _ => {
            if scope && s.n == 0 {
                t.fail(EMPTY_THERMO);
                return Scalar::default();
            }
            let q = if scope { t.table.isolated.get(0) } else { obs };
            if f == Potential as usize {
                q.potential
            } else if f == Total as usize {
                q.potential + q.kinetic
            } else {
                (2. * q.kinetic + q.virial[0][0] + q.virial[1][1] + q.virial[2][2])
                    / (3. * v.cell.get(0).volume)
            }
        }
    })
}

fn atom(v: &View, t: &Evaluation<'_>, o: Op, x: Scalar) -> Scalar {
    let by_index = o.b == 0;
    if by_index && !x.unsigned() {
        return report(t, INDEX_TYPE, x);
    }
    if !by_index && !x.signed() {
        return report(t, INVALID_ID, x);
    }
    let key = x.bits();
    let mut row = 0;
    for i in 0..v.n {
        if o.c != 0 && t.table.mask(o.c - 1).get(i) == 0 {
            continue;
        }
        let a = v.atom.get(i);
        if by_index {
            if row == key {
                return Scalar::integer(a.id as i128);
            }
            row += 1;
        } else if a.id == key as i64 {
            return Scalar::number(match o.b {
                1 => a.mass,
                2..=4 => v.p.get(i)[o.b - 2],
                5..=7 => v.v.get(i)[o.b - 5],
                _ => v.f.get(i)[o.b - 8],
            });
        }
    }
    report(t, if by_index { BAD_INDEX } else { NO_ID }, x)
}

fn result(t: &Evaluation<'_>, o: Op) -> Scalar {
    let r = Array::<Record>::at(o.a as u64).get(0);
    let code = o.literal.lo;
    if code == 2 {
        return Scalar::integer(r.samples as i128);
    }
    if r.samples == 0 {
        return report(t, NO_SAMPLE, Scalar::default());
    }
    match code {
        0 => {
            if r.exact != 0 {
                r.scalar
            } else {
                Scalar::number(Array::<f64>::at(o.b as u64).get(0))
            }
        }
        1 => {
            let x = t.table.values.get(o.d);
            if !x.unsigned() {
                return report(t, BIN_TYPE, x);
            }
            let k = x.bits() as usize;
            if k >= o.c {
                return report(t, BAD_BIN, x);
            }
            Scalar::number(Array::<f64>::at(o.b as u64).get(k))
        }
        3 => Scalar::number(r.time),
        4 => Scalar::number(r.lag),
        _ => Scalar::integer(r.atoms as i128),
    }
}
fn evaluate(v: &View, t: &Evaluation<'_>, o: Op) -> Scalar {
    match o.code {
        LITERAL => return o.literal,
        FIELD => return field(v, t, o),
        LOAD => return Array::<Scalar>::at(o.a as u64).get(0),
        READ => return result(t, o),
        GROUP => {
            let s = t.table.sums.get(o.a);
            return match o.b {
                0 => Scalar::integer(s.n as i128),
                1..=3 => Scalar::number(s.center[o.b - 1]),
                4 => Scalar::number(s.radius),
                5 => {
                    if s.n == 0 {
                        t.fail(EMPTY_TEMP);
                    }
                    Scalar::number(s.temperature)
                }
                _ => Scalar::number(s.kinetic),
            };
        }
        _ => {}
    }
    let x = t.table.values.get(o.a);
    match o.code {
        FORWARD => x,
        INSERT_ROW => {
            let at = |i: usize| t.table.values.get(o.a + i).float();
            v.input.set(
                0,
                Input {
                    p: [at(0), at(1), at(2)],
                    v: [at(3), at(4), at(5)],
                    mass: at(6),
                    id: 0,
                    species: o.b,
                },
            );
            x
        }
        DELETE_ROW => {
            if !x.signed() {
                t.fail(INVALID_ID);
            } else {
                v.input.set(
                    0,
                    Input {
                        id: x.bits() as i64,
                        ..Input::default()
                    },
                );
            }
            x
        }
        NEGATE => Scalar::boolean(!x.truth()),
        TRUTH => Scalar::boolean(x.truth()),
        ATOM => atom(v, t, o, x),
        ABS => {
            if x.real == 0 {
                overflow(t, x.int().overflowing_abs())
            } else {
                Scalar::number(x.float().abs())
            }
        }
        MIN | MAX => {
            let y = t.table.values.get(o.b);
            let ord = x.cmp(y);
            if (o.code == MIN && ord.is_gt()) || (o.code == MAX && ord.is_lt()) {
                y
            } else {
                x
            }
        }
        MATH => {
            let op = o.c as u32;
            if x.real == 0 && (math::FLOOR..=math::TRUNC).contains(&op) {
                x
            } else if op == math::SIN || op == math::COS {
                Scalar::number(trig::wave(x.float(), op == math::COS))
            } else {
                Scalar::number(math::evaluate(
                    op,
                    x.float(),
                    t.table.values.get(o.b).float(),
                ))
            }
        }
        _ => binary(t, o.c, x, t.table.values.get(o.b)),
    }
}

/// A force maximum is a separate instruction between scalar ranges.
/// Its guard may depend on the result of the preceding range.
#[inline(always)]
pub(super) fn peak(v: &View, t: &Table, slot: usize) {
    if v.failed() {
        return;
    }
    let op = t.ops.get(slot);
    let lead = super::force::index() == 0;
    if t.skip(op) {
        if lead {
            t.values.set(slot, Scalar::default());
        }
        return;
    }
    let value = super::reduction::max_force(v, |i| op.c == 0 || t.mask(op.c - 1).get(i) != 0);
    if lead {
        if !value.is_finite() {
            t.fail(NONFINITE);
        }
        t.values.set(slot, Scalar::number(value));
    }
}

pub(super) fn scalar(v: &View, t: &Table, start: usize, end: usize) {
    if v.failed() {
        return;
    }
    let lane = warp::lane_id() as usize;
    static mut PROGRAM: SharedArray<Op, 32> = SharedArray::UNINIT;
    // SAFETY: Exactly one warp. Lane i fills slot i of the instruction
    // buffer. Both barriers are warp-uniform, including a partial tail.
    let ops = Array::<Op>::at(unsafe { SharedArray::as_raw_mut_ptr(&raw mut PROGRAM) } as u64);
    let run = Evaluation {
        table: t,
        error: core::cell::Cell::new(if lane == 0 { t.error.read(0) } else { 0 }),
    };
    let mut base = start;
    while base < end {
        let n = (end - base).min(32);
        if lane < n {
            ops.set(lane, t.ops.get(base + lane));
        }
        warp::sync_mask(u32::MAX);
        // Only the instructions are independent. Lane zero reads guards,
        // operands and errors in order, even across buffer boundaries.
        if lane == 0 {
            for i in 0..n {
                let op = ops.get(i);
                let x = if op.code == ROW_STATUS {
                    Scalar::integer(run.error.get() as i128)
                } else if run.error.get() != 0 || !t.enabled(op.guard) {
                    Scalar::default()
                } else {
                    evaluate(v, &run, op)
                };
                if x.real != 0 && !x.float().is_finite() {
                    run.fail(NONFINITE);
                }
                t.values.set(base + i, x);
            }
        }
        base += n;
        if base < end {
            warp::sync_mask(u32::MAX);
        }
    }
    if lane == 0 && run.error.get() != 0 {
        t.fail(run.error.get());
    }
}

/// Publish an integer or real result without converting through a host
/// scalar. The allocation remains stable for all dependent expressions.
pub(super) fn publish(
    v: &View,
    t: &Table,
    slot: usize,
    scope: usize,
    record: Array<Record>,
    values: Array<f64>,
    sample: u32,
) {
    if v.failed() {
        return;
    }
    if t.error.read(0) != 0 {
        // A synchronous caller checks the query directly. Only a
        // queued sample carries a registration code for the step.
        if sample != 0 {
            v.fail_sample(sample);
        }
        return;
    }
    let x = t.values.get(slot);
    let mut r = record.get(0);
    r.scalar = x;
    r.value = x.float();
    r.exact = 1;
    r.samples += 1;
    r.time = v.obs.get(0).time;
    r.atoms = if scope == 0 {
        v.n
    } else {
        t.sums.get(scope - 1).n
    };
    record.set(0, r);
    values.set(0, r.value);
}
