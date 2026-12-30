//! Conservative bounds of an intersection of clipping planes. Fourier–Motzkin
//! elimination needs only two rounds in 3D. Keep the original planes until
//! the final division. In particular, do not round n · p before subtracting
//! the offsets of two oblique faces at a large common translation.
use super::{N, Vec3, product_term};

const MAX_ROWS: usize = 65_536;

// n · (x - p) <= 0
#[derive(Clone, Copy)]
#[cfg_attr(feature = "cuda", repr(C), derive(cuda_core::DeviceCopy))]
pub(crate) struct Plane {
    pub(crate) n: Vec3,
    p: Vec3,
    rhs: Interval,
}

impl Plane {
    #[inline(always)]
    pub fn new(n: Vec3, p: Vec3) -> Self {
        let term = |i: usize| Interval::number(n[i]).mul(Interval::number(p[i]));
        let rhs = term(0).add(term(1)).add(term(2));
        Self { n, p, rhs }
    }
}

// One row of the first elimination. Equal indices denote an original
// plane parallel to the eliminated axis. Otherwise the two multipliers
// are the opposite plane's (absolute) normal component, both exact.
#[derive(Clone, Copy, Default)]
#[cfg_attr(feature = "cuda", repr(C), derive(cuda_core::DeviceCopy))]
struct Sources {
    i: usize,
    j: usize,
}

#[derive(Clone, Copy, Default)]
#[cfg_attr(feature = "cuda", repr(C), derive(cuda_core::DeviceCopy))]
pub(crate) struct Row {
    key: Sources,
    // x is retained. The next elimination removes y.
    x: Interval,
    y: Interval,
    rhs: Interval,
    pub(crate) sign: i64,
}

// Keep one signed residual before bounding the remaining rounding errors.
// TwoSum renormalizes value + tail exactly. An interval whose radius
// exceeds a quarter of the smaller adjacent spacing is never used for
// a division. In particular cancellation and underflow can force replay.
#[derive(Clone, Copy, Default)]
#[cfg_attr(feature = "cuda", repr(C), derive(cuda_core::DeviceCopy))]
struct Interval {
    value: f64,
    tail: f64,
    error: f64,
}

#[inline(always)]
fn two_sum(x: f64, y: f64) -> (f64, f64) {
    let v = x + y;
    let u = v - x;
    (v, (x - (v - u)) + (y - u))
}

impl Interval {
    fn number(value: f64) -> Self {
        Self {
            value,
            tail: 0.,
            error: 0.,
        }
    }
    fn negated(self) -> Self {
        Self {
            value: -self.value,
            tail: -self.tail,
            error: self.error,
        }
    }

    // Only take endpoints or signs from a tight interval.
    fn sign(self) -> i64 {
        i64::from(self.value > 0.) - i64::from(self.value < 0.)
    }

    fn high(self) -> f64 {
        if self.tail <= -self.error {
            self.value
        } else {
            self.value.next_up()
        }
    }
    fn low(self) -> f64 {
        if self.tail >= self.error {
            self.value
        } else {
            self.value.next_down()
        }
    }
    fn tight(self) -> bool {
        self.value.is_finite()
            && self.tail.is_finite()
            && self.error <= (0.125 * f64::EPSILON) * self.value.abs()
    }
    // The correction is the sum of two rounded operations. Each rounding
    // costs at most epsilon times its result plus one least subnormal.
    // The positive error estimate below has fewer than 16 operations.
    // Inflate for their rounding and cover gradual underflow separately.
    #[inline(always)]
    fn finish(v: f64, u: f64, w: f64, delta: f64) -> Self {
        let (value, tail) = two_sum(v, w);
        let e = delta + f64::EPSILON * (u.abs() + w.abs());
        let error = e * (1. + 16. * f64::EPSILON) + f64::MIN_POSITIVE;
        Self { value, tail, error }
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        let (v, t) = two_sum(self.value, b.value);
        if self.tail == 0. && b.tail == 0. && self.error == 0. && b.error == 0. {
            return Self {
                value: v,
                tail: t,
                error: 0.,
            };
        }
        let u = self.tail + b.tail;
        Self::finish(v, u, u + t, self.error + b.error)
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        let value = self.value * b.value;
        let tail = self.value.mul_add(b.value, -value);
        // FMA recovers all 106 product bits above this threshold.
        if self.tail == 0.
            && b.tail == 0.
            && self.error == 0.
            && b.error == 0.
            && (value.abs() >= f64::from_bits(55 << 52) || self.value == 0. || b.value == 0.)
        {
            return Self {
                value,
                tail,
                error: 0.,
            };
        }
        let u = self.value.mul_add(b.tail, tail);
        let w = self.tail.mul_add(b.value, u);
        let delta = (self.tail * b.tail).abs()
            + self.error * (b.value.abs() + b.tail.abs() + b.error)
            + b.error * (self.value.abs() + self.tail.abs());
        Self::finish(value, u, w, delta)
    }
}

pub(crate) fn capacity(n: usize) -> usize {
    // With z parallel planes there are at most z + (n-z)^2/4
    // reduced rows. This convex quadratic is largest at an endpoint.
    n.max(n.saturating_mul(n) / 4).min(MAX_ROWS)
}

impl Sources {
    fn terms(self, h: &[Plane], axis: usize) -> [(usize, f64); 2] {
        let Self { i, j } = self;
        if i == j {
            [(i, 1.), (i, 0.)]
        } else {
            [(i, -h[j].n[axis]), (j, h[i].n[axis])]
        }
    }
}

// The largest expression has eight signed terms of three weights times
// a dot product. At most 24 products of five inputs fit in 5*N limbs.
const WORDS: usize = 5 * N;

#[derive(Clone, Copy)]
struct Constraint<'a> {
    planes: &'a [Plane],
    first: usize,
    second: usize,
    a: Sources,
    b: Option<Sources>,
}

impl Constraint<'_> {
    // Emit either one final coefficient or the right hand side. If the
    // second axis has both signs, eliminate it using A_y B - B_y A.
    // Expand both multipliers into their original terms before rounding.
    fn products(self, axis: Option<usize>, mut add: impl FnMut([f64; 5])) {
        let h = self.planes;
        let mut term = |i: usize, x: f64, y: f64, z: f64| {
            if x == 0. || y == 0. || z == 0. {
                return;
            }
            let p = h[i];
            if let Some(k) = axis {
                add([x, y, z, p.n[k], 1.]);
            } else {
                for k in 0..3 {
                    if p.n[k] != 0. && p.p[k] != 0. {
                        add([x, y, z, p.n[k], p.p[k]]);
                    }
                }
            }
        };
        for (i, x) in self.a.terms(h, self.first) {
            if let Some(b) = self.b {
                for (j, y) in b.terms(h, self.first) {
                    term(j, x, y, h[i].n[self.second]);
                    term(i, x, y, -h[j].n[self.second]);
                }
            } else {
                term(i, x, 1., 1.);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn replay(self, axis: Option<usize>) -> Leading {
        let mut sum = [0; WORDS];
        self.products(axis, |xs| product_term::<6, _, _>(&mut sum, 1, xs));
        // Normalize in place. Only the leading two words and the
        // lowest nonzero bit are needed to bound a final quotient.
        let mut low = WORDS;
        let mut carry = 0;
        for (i, w) in sum.iter_mut().enumerate() {
            *w += carry;
            carry = *w >> 64;
            if low == WORDS && *w as u64 != 0 {
                low = i;
            }
        }
        if low == WORDS {
            return Leading::default();
        }
        let word = |i: usize| {
            let w = sum[i] as u64;
            if carry >= 0 {
                w
            } else if i == low {
                w.wrapping_neg()
            } else {
                !w
            }
        };
        let mut i = WORDS - 1;
        while word(i) == 0 {
            i -= 1;
        }
        let shift = word(i).leading_zeros();
        let mut head = word(i) << shift;
        if i > low && shift > 0 {
            head |= word(i - 1) >> (64 - shift);
        }
        let m = (head >> 11) as f64;
        let exponent = 64 * i as i32 + 11 - shift as i32;
        // The lowest set bit is unchanged by two's complement.
        let last = 64 * low as i32 + (sum[low] as u64).trailing_zeros() as i32;
        Leading {
            value: if carry < 0 { -m } else { m },
            exponent: exponent - 5 * 1074,
            extra: if last < exponent { 1. } else { 0. },
        }
    }
}

// Signed significand in [2^52, 2^53) in magnitude, and its binary
// exponent. Keep the scale separate even for unrepresentable products.
#[derive(Default)]
struct Leading {
    value: f64,
    exponent: i32,
    extra: f64,
}
impl Leading {
    // For c*x <= b take the larger magnitude of b/c if b is positive
    // and the smaller otherwise. Both scaled operands are exact normals
    // so only the division needs a final outward rounding step.
    fn bound(&self, c: &Self) -> f64 {
        if self.value == 0. {
            return 0.;
        }
        let mut b = self.value.abs();
        let mut a = c.value.abs();
        if self.value > 0. {
            b += self.extra;
        } else {
            a += c.extra;
        }
        let power = self.exponent - c.exponent;
        let mag = if power > 1024 {
            f64::INFINITY
        } else if power < -1075 {
            0.
        } else {
            let scale = |p: i32| f64::from_bits(((1023 + p) as u64) << 52);
            let half = power / 2;
            (b * scale(half)) / (a * scale(half - power))
        };
        if (self.value < 0.) == (c.value < 0.) {
            mag
        } else {
            -mag
        }
    }
}

// One original parallel plane (i == j) or two with opposite first signs.
#[inline(always)]
pub(crate) fn reduce(h: &[Plane], k: usize, i: usize, j: usize) -> Row {
    let first = (k + 1) % 3;
    let second = (k + 2) % 3;
    let p = &h[i];
    let x = p.n[first];
    let key = Sources { i, j };
    let other = h[j];
    let reduce = {
        #[inline(always)]
        |a: Interval, b: Interval| {
            if i == j {
                a
            } else {
                Interval::number(-other.n[first])
                    .mul(a)
                    .add(Interval::number(x).mul(b))
            }
        }
    };
    let normal = {
        #[inline(always)]
        |d: usize| reduce(Interval::number(p.n[d]), Interval::number(other.n[d]))
    };
    let mut a = Row {
        key,
        x: normal(k),
        y: normal(second),
        rhs: reduce(p.rhs, other.rhs),
        sign: 0,
    };
    a.sign = if a.y.tight() {
        a.y.sign()
    } else if p.n == h[j].n.map(|v| -v) {
        0
    } else {
        let v = Constraint {
            planes: h,
            first,
            second,
            a: key,
            b: None,
        }
        .replay(Some(second))
        .value;
        i64::from(v > 0.) - i64::from(v < 0.)
    };

    a
}

// A projected interval, plus the radius on which deferred rows are
// guaranteed not to tighten it. Independent subranges intersect.
#[derive(Clone, Copy)]
pub(crate) struct Slab {
    pub(crate) lo: f64,
    pub(crate) hi: f64,
    pub(crate) certified: f64,
}

impl Slab {
    pub const FULL: Self = Self {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
        certified: f64::INFINITY,
    };

    // Return false for a contradiction independent of the retained coordinate.
    #[inline(always)]
    pub fn constrain(&mut self, h: &[Plane], k: usize, a: Row, b: Row, retry: bool) -> bool {
        let first = (k + 1) % 3;
        let second = (k + 2) % 3;
        let pair = a.sign > 0;
        let combine = {
            #[inline(always)]
            |x: Interval, y: Interval| {
                if pair {
                    a.y.mul(y).add(b.y.negated().mul(x))
                } else {
                    x
                }
            }
        };
        let c = combine(a.x, b.x);
        let d = combine(a.rhs, b.rhs);
        if !retry
            && !c.tight()
            && c.value.is_finite()
            && c.tail.is_finite()
            && c.error.is_finite()
            && d.tight()
            && d.low() > 0.
        {
            // A nearly cancelling normal is often just a redundant
            // parallel pair. Certify the radius on which c*x <= d
            // holds regardless of its sign, and verify it below.
            let radius = (d.low() / ((c.value.abs() + c.tail.abs()).next_up() + c.error).next_up())
                .next_down();
            self.certified = self.certified.min(radius);
            return true;
        }
        // For c*x <= d, use the upper endpoint of d. For positive c
        // maximize d/c, for negative c minimize it. A tight, nonzero
        // c cannot straddle zero. Replay uncertain rows exactly.
        let (sign, x) = if c.tight() && d.tight() {
            let sign = c.sign();
            if sign == 0 {
                if d.high() < 0. {
                    return false;
                }
                return true;
            }
            let top = d.high();
            let bottom = if (top >= 0.) == (sign > 0) {
                c.low()
            } else {
                c.high()
            };
            (sign, top / bottom)
        } else {
            let q = Constraint {
                planes: h,
                first,
                second,
                a: a.key,
                b: pair.then_some(b.key),
            };
            let c = q.replay(Some(k));
            let rhs = q.replay(None);
            if c.value == 0. {
                if rhs.value < 0. {
                    return false;
                }
                return true;
            }
            (if c.value > 0. { 1 } else { -1 }, rhs.bound(&c))
        };
        if sign > 0 {
            self.hi = self.hi.min(x.next_up());
        } else {
            self.lo = self.lo.max(x.next_down());
        }

        true
    }

    pub fn result(self, retry: bool) -> Option<[f64; 2]> {
        // A row we left out cannot tighten this slab if it admits the whole
        // slab. Otherwise rerun the second elimination with no deferral.
        if !retry && (self.lo < -self.certified || self.hi > self.certified) {
            None
        } else {
            Some([self.lo, self.hi])
        }
    }
}

#[inline(always)]
fn bound(rows: &[Row], h: &[Plane], k: usize, retry: bool) -> Option<[f64; 2]> {
    let mut slab = Slab::FULL;
    let mut count = 0;
    for &a in rows {
        if a.sign < 0 {
            continue;
        }
        let pair = a.sign > 0;
        let end = if pair { rows.len() } else { 1 };
        for &b in &rows[..end] {
            if pair && b.sign >= 0 {
                continue;
            }
            count += 1;
            if count > MAX_ROWS {
                return None;
            }

            if !slab.constrain(h, k, a, b, retry) {
                return Some([f64::INFINITY, f64::NEG_INFINITY]);
            }
        }
    }
    slab.result(retry)
}

// The portable calculation uses f64::mul_add to retain every product
// residual. Keep the same rounding on x86-64 while avoiding a libm
// call per product when the CPU and OS support native FMA.
pub(crate) fn project(h: &[Plane], scratch: &mut [Row]) -> Option<[[f64; 2]; 3]> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        #[target_feature(enable = "fma")]
        fn hardware(h: &[Plane], scratch: &mut [Row]) -> Option<[[f64; 2]; 3]> {
            project_three(h, scratch)
        }
        // SAFETY: Runtime detection above includes OS AVX state support.
        return unsafe { hardware(h, scratch) };
    }
    project_three(h, scratch)
}

#[inline(always)]
fn project_three(h: &[Plane], scratch: &mut [Row]) -> Option<[[f64; 2]; 3]> {
    let mut slab = [[f64::NEG_INFINITY, f64::INFINITY]; 3];
    for (k, bounds) in slab.iter_mut().enumerate() {
        *bounds = axis(h, scratch, k)?;
        if bounds[0] > bounds[1] {
            return Some([[f64::INFINITY, f64::NEG_INFINITY]; 3]);
        }
    }
    Some(slab)
}

// Independent Cartesian projections share original planes, but no
// intermediate rows. They can run concurrently in three GPU lanes.
#[inline(always)]
pub(crate) fn axis(h: &[Plane], scratch: &mut [Row], k: usize) -> Option<[f64; 2]> {
    let first = (k + 1) % 3;
    let mut n = 0;
    for (i, p) in h.iter().enumerate() {
        let x = p.n[first];
        if x < 0. {
            continue;
        }
        let js = if x == 0. { i..i + 1 } else { 0..h.len() };
        for j in js {
            if x != 0. && h[j].n[first] >= 0. {
                continue;
            }
            let a = reduce(h, k, i, j);
            *scratch.get_mut(n)? = a;
            n += 1;
        }
    }
    let rows = &scratch[..n];
    if let Some(answer) = bound(rows, h, k, false) {
        Some(answer)
    } else {
        bound(rows, h, k, true)
    }
}
