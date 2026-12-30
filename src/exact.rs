//! Exact distance and cell-face comparisons, translations and coefficient sums.
//!
//! Every finite binary64 value is an integer times 2^-1074. A relative
//! image component is an integer smaller than 2^53. Even after multiplying
//! by this integer and adding five terms, the coordinate fits in 2154 bits.
//! Use 34 stack words and 68 for sums of squares. This also covers cancellation
//! across very different exponents, subnormals and exact equality.
use crate::{Tensor, Vec3};
use std::cmp::Ordering;

pub(crate) mod clipping;
pub(crate) mod regions;

const N: usize = 34;
type Square = [u64; 2 * N];

// |x| in units of 2^-1074 is significand << shift.
fn parts(x: f64) -> (u64, usize) {
    debug_assert!(x.is_finite());
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 2047) as usize;
    let significand = bits & ((1 << 52) - 1) | (u64::from(exp != 0) << 52);
    (significand, exp.saturating_sub(1))
}

type Coordinate = Fixed<N>;

struct Fixed<const W: usize> {
    words: [u64; W],
    negative: bool,
}

impl<const W: usize> Fixed<W> {
    fn normalize(slots: &[i128; W]) -> Self {
        let mut carry = 0;
        let mut words = [0; W];
        for (word, &slot) in words.iter_mut().zip(slots) {
            let sum = slot + carry;
            carry = sum >> 64;
            *word = sum as u64;
        }
        let negative = carry < 0;
        if negative {
            // Two's complement to magnitude, least significant word first.
            let mut add_one = true;
            for x in &mut words {
                (*x, add_one) = (!*x).overflowing_add(u64::from(add_one));
            }
        }
        Self { words, negative }
    }

    fn add_square<const L: usize>(&self, sum: &mut [u64; L]) {
        debug_assert_eq!(L, 2 * W);
        let w = &self.words;
        let Some(lo) = w.iter().position(|&x| x != 0) else {
            return;
        };
        let hi = w.iter().rposition(|&x| x != 0).unwrap();
        for i in lo..=hi {
            let x = w[i] as u128;
            if x == 0 {
                continue;
            }
            let mut carry = 0u128;
            for j in lo..=hi {
                let v = x * w[j] as u128 + sum[i + j] as u128 + carry;
                sum[i + j] = v as u64;
                carry = v >> 64;
            }
            let mut k = i + hi + 1;
            while carry != 0 {
                let v = sum[k] as u128 + carry;
                sum[k] = v as u64;
                carry = v >> 64;
                k += 1;
            }
        }
    }
}

impl Coordinate {
    fn sum(terms: &[(f64, i64)]) -> Self {
        Self::from_terms(terms.iter().copied())
    }

    fn from_terms(terms: impl Iterator<Item = (f64, i64)>) -> Self {
        // Shift each 53-bit mantissa across two consecutive words first.
        // Signed products and sums then need at most 121 bits per slot.
        let mut slots = [0i128; N];
        for (x, count) in terms {
            if count == 0 || x == 0. {
                continue;
            }
            debug_assert!(count.unsigned_abs() <= 1 << 53);
            let (significand, shift) = parts(x);
            let m = (significand as u128) << (shift % 64);
            let factor = if x < 0. { -count } else { count } as i128;
            slots[shift / 64] += factor * i128::from(m as u64);
            slots[shift / 64 + 1] += factor * (m >> 64) as i128;
        }
        Self::normalize(&slots)
    }

    // Only the force law needs a rounded displacement. Never use this
    // rounding to classify the distance. Round once, nearest, ties to even.
    fn rounded(&self) -> f64 {
        let w = &self.words;
        let Some(i) = w.iter().rposition(|&x| x != 0) else {
            return 0.;
        };
        let top = 64 * i + 63 - w[i].leading_zeros() as usize;
        let magnitude = if top <= 52 {
            // Subnormal or lowest normal binade.
            f64::from_bits(w[0])
        } else if top > 2097 {
            f64::INFINITY
        } else {
            // Extract the leading 53 bits and one rounding bit.
            let k = (top - 53) / 64;
            let shift = (top - 53) % 64;
            let pair = w[k] as u128 | ((w[k + 1] as u128) << 64);
            let high = (pair >> shift) as u64;
            let sticky = w[k] & ((1 << shift) - 1) != 0 || w[..k].iter().any(|&v| v != 0);
            let up = high & 1 != 0 && (high & 2 != 0 || sticky);
            // The leading bit of the significand contributes one to the
            // biased exponent, including a possible carry from rounding.
            f64::from_bits((((top - 52) as u64) << 52) + (high >> 1) + u64::from(up))
        };
        if self.negative { -magnitude } else { magnitude }
    }
}

/// Round once after adding the constant terms of a finite expansion.
/// With unit multipliers, even 32 terms need only 70 bits in each slot.
pub(crate) fn sum(values: impl Iterator<Item = f64>) -> f64 {
    Coordinate::from_terms(values.map(|x| (x, 1))).rounded()
}

fn compare(d2: &Square, radius: Coordinate) -> Ordering {
    let mut r2 = [0; 2 * N];
    radius.add_square(&mut r2);
    d2.iter().rev().cmp(r2.iter().rev())
}

fn separation_terms(a: Vec3, b: Vec3, image: Vec3, h: &Tensor, k: usize) -> [(f64, i64); 5] {
    [
        (b[k], 1),
        (a[k], -1),
        (h[0][k], image[0] as i64),
        (h[1][k], image[1] as i64),
        (h[2][k], image[2] as i64),
    ]
}

fn component(a: Vec3, b: Vec3, image: Vec3, h: &Tensor, k: usize) -> Coordinate {
    Coordinate::sum(&separation_terms(a, b, image, h, k))
}

fn biased_exponent(x: f64) -> u32 {
    ((x.to_bits() >> 52) & 2047) as u32
}

fn signed_significand(x: f64) -> i64 {
    debug_assert!(x.is_normal());
    let m = ((x.to_bits() & ((1 << 52) - 1)) | 1 << 52) as i64;
    if x < 0. { -m } else { m }
}

// For one point or a displacement, at most five terms share a grid.
// Magnitudes below 2^124 leave room for their sum and the sign in i128.
// Otherwise fall back to the full binary64 range.
#[inline]
fn narrow_translation<const M: usize>(terms: &[(f64, i64); M]) -> Option<f64> {
    narrow_with(terms, |x| x as f64)
}

#[inline]
fn narrow_with<const M: usize>(
    terms: &[(f64, i64); M],
    round: impl FnOnce(i128) -> f64,
) -> Option<f64> {
    const { assert!(M <= 5) };
    let low = terms
        .iter()
        .filter(|&&(x, n)| x != 0. && n != 0)
        .map(|&(x, _)| biased_exponent(x))
        .min()?;
    // Keep the unit of the least significant bit normal so the final
    // scaling introduces no second rounding at the subnormal boundary.
    if low <= 52 {
        return None;
    }
    let mut total = 0_i128;
    for &(x, n) in terms {
        if n == 0 || x == 0. {
            continue;
        }
        let shift = biased_exponent(x) - low;
        let count_bits = n.unsigned_abs().ilog2() + 1;
        if shift + 53 + count_bits > 124 {
            return None;
        }
        total += (i128::from(signed_significand(x)) * i128::from(n)) << shift;
    }
    // Nearest-even conversion followed by an exact power of two.
    Some(round(total) * f64::from_bits(u64::from(low - 52) << 52))
}

/// Round b - a + image H only once. When no threshold is being tested,
/// skip the exact squared norm and comparison performed by `distance`.
pub(crate) fn displacement(a: Vec3, b: Vec3, image: Vec3, h: &Tensor) -> Vec3 {
    std::array::from_fn(|k| {
        let terms = separation_terms(a, b, image, h, k);
        narrow_translation(&terms).unwrap_or_else(|| Coordinate::sum(&terms).rounded())
    })
}

// The pinned device compiler cannot lower an i128-to-f64 cast.
// Normalize to 64 bits, folding discarded bits into the sticky bit.
#[cfg(feature = "cuda")]
#[inline]
pub(crate) fn device_integer(i: i128) -> f64 {
    let mag = i.unsigned_abs();
    let shift = 64u32.saturating_sub(mag.leading_zeros());
    let w = (mag >> shift) as u64 | u64::from((mag >> shift) << shift != mag);
    let x = w as f64 * f64::from_bits((1023 + shift as u64) << 52);
    if i < 0 { -x } else { x }
}

/// Use the same exact grid on the GPU. Fall back to the full binary64
/// accumulator only for a wide exponent spread or subnormal coordinates.
#[cfg(feature = "cuda")]
pub(crate) fn device_displacement(a: Vec3, b: Vec3, image: Vec3, h: &Tensor) -> Vec3 {
    if image == [0.; 3] {
        return std::array::from_fn(|k| b[k] - a[k]);
    }
    std::array::from_fn(|k| {
        let terms = separation_terms(a, b, image, h, k);
        narrow_with(&terms, device_integer).unwrap_or_else(|| Coordinate::sum(&terms).rounded())
    })
}

/// Align the nine fixed lattice coefficients once for a batch of translations.
/// The grid is exact or we defer to the per-coordinate calculation below.
pub(crate) struct TranslationGrid {
    pub(crate) h: [[i64; 3]; 3],
    pub(crate) low: u32,
    pub(crate) unit: f64,
}

impl TranslationGrid {
    pub fn new(cell: &Tensor) -> Option<Self> {
        if matches!(*cell, [[_, 0., 0.], [0., _, 0.], [0., 0., _]]) {
            return None;
        }
        Self::for_offsets(cell)
    }

    // Two moving endpoints need the full sum even in a rectangular
    // cell. Only a single translated point can use one FMA per axis.
    pub fn for_offsets(cell: &Tensor) -> Option<Self> {
        let high = cell.iter().flatten().map(|&x| biased_exponent(x)).max()?;
        // Shift a 53-bit significand by at most eight bits and keep
        // the unit normal. Smaller entries must round-trip exactly.
        if high <= 52 + 8 {
            return None;
        }
        let low = high - 8;
        let unit = f64::from_bits(u64::from(low - 52) << 52);
        let mut h = [[0_i64; 3]; 3];
        for (c, a) in h.iter_mut().flatten().zip(cell.iter().flatten()) {
            *c = (*a / unit) as i64;
            if *c as f64 * unit != *a {
                return None;
            }
        }
        Some(Self { h, low, unit })
    }

    #[inline]
    pub fn translate(&self, p: Vec3, image: Vec3) -> Option<Vec3> {
        self.relative([0.; 3], p, image)
    }

    /// Round p - a + image H after the five aligned terms cancel.
    #[inline]
    pub fn relative(&self, a: Vec3, p: Vec3, image: Vec3) -> Option<Vec3> {
        let n = image.map(|v| v as i64);
        let mut q = [0.; 3];
        for (k, &x) in p.iter().enumerate() {
            // Each term has magnitude < 2^124, including the products
            // of a 61-bit lattice coefficient and a signed i64.
            // A smaller exponent wraps outside the supported window.
            let lift = |x: f64| {
                let shift = biased_exponent(x).wrapping_sub(self.low);
                if shift <= 124 - 53 {
                    Some(i128::from(signed_significand(x)) << shift)
                } else if x == 0. {
                    Some(0)
                } else {
                    None
                }
            };
            let mut total = lift(x)? - lift(a[k])?;
            for (&count, row) in n.iter().zip(&self.h) {
                total += i128::from(count) * i128::from(row[k]);
            }
            q[k] = total as f64 * self.unit;
        }
        Some(q)
    }
}

/// Round p + image H only after the large terms cancel.
#[inline]
pub(crate) fn translated(p: Vec3, image: Vec3, h: &Tensor) -> Vec3 {
    if matches!(*h, [[_, 0., 0.], [0., _, 0.], [0., 0., _]]) {
        // A single fused operation per axis gives exactly this rounding.
        return std::array::from_fn(|k| h[k][k].mul_add(image[k], p[k]));
    }
    std::array::from_fn(|k| {
        let terms = [
            (p[k], 1),
            (h[0][k], image[0] as i64),
            (h[1][k], image[1] as i64),
            (h[2][k], image[2] as i64),
        ];
        narrow_translation(&terms).unwrap_or_else(|| Coordinate::sum(&terms).rounded())
    })
}

// Signed volume in units of 2^-3222. An image count and three 53-bit
// significands fit in four limbs. The signed terms of the three
// determinants leave ample space to delay carries until the final sum.
fn volume_term(sum: &mut [i128; 3 * N], count: i64, v: Vec3) {
    product_term::<4, _, _>(sum, count, v);
}

// Each multiplication by a 53-bit significand adds at most one limb.
// The accumulator has room for the full exponent range of every factor.
fn product_term<const L: usize, const D: usize, const W: usize>(
    sum: &mut [i128; W],
    count: i64,
    v: [f64; D],
) {
    debug_assert_eq!(L, D + 1);
    debug_assert!(W >= D * N);
    if count == 0 || v.contains(&0.) {
        return;
    }
    let mut sign = i128::from(count.signum());
    let mut product = [0; L];
    product[0] = count.unsigned_abs();
    let mut shift = 0;
    for (i, x) in v.into_iter().enumerate() {
        let (m, offset) = parts(x);
        shift += offset;
        if x < 0. {
            sign = -sign;
        }
        let mut carry = 0;
        for word in &mut product[..=i] {
            let t = u128::from(*word) * u128::from(m) + carry;
            *word = t as u64;
            carry = t >> 64;
        }
        product[i + 1] = carry as u64;
    }
    for (i, word) in product.into_iter().enumerate() {
        let j = shift / 64 + i;
        let part = u128::from(word) << (shift % 64);
        sum[j] += sign * i128::from(part as u64);
        sum[j + 1] += sign * (part >> 64) as i128;
    }
}

/// Sign of det(p - n a, b, c) for a cyclic permutation of the cell.
/// Translations along b and c leave this determinant unchanged.
#[cold]
pub(crate) fn face(p: Vec3, h: &Tensor, axis: usize, n: i64) -> Ordering {
    face_sum([(p, 1)], h, axis, n)
}

#[cold]
fn face_sum(
    points: impl IntoIterator<Item = (Vec3, i64)>,
    h: &Tensor,
    axis: usize,
    n: i64,
) -> Ordering {
    let sum = face_terms(points, h, axis, n);
    let mut carry = 0;
    let mut magnitude = 0;
    for &word in &sum {
        let t = word + carry;
        magnitude |= t as u64;
        carry = t >> 64;
    }
    if carry < 0 {
        Ordering::Less
    } else {
        magnitude.cmp(&0)
    }
}

fn face_terms(
    points: impl IntoIterator<Item = (Vec3, i64)>,
    h: &Tensor,
    axis: usize,
    n: i64,
) -> [i128; 3 * N] {
    let (b, c) = (h[(axis + 1) % 3], h[(axis + 2) % 3]);
    let mut sum = [0; 3 * N];
    for (p, count) in points.into_iter().chain([(h[axis], -n)]) {
        for (i, x) in p.into_iter().enumerate() {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            volume_term(&mut sum, count, [x, b[j], c[k]]);
            volume_term(&mut sum, -count, [x, b[k], c[j]]);
        }
    }
    sum
}

/// Compare |b - a + image H| with the exact sum of cutoff and skin.
#[cold]
pub(crate) fn distance(
    a: Vec3,
    b: Vec3,
    image: Vec3,
    h: &Tensor,
    cutoff: f64,
    skin: f64,
) -> (Ordering, Vec3) {
    let mut d2 = [0; 2 * N];
    let delta = std::array::from_fn(|k| {
        let x = component(a, b, image, h, k);
        x.add_square(&mut d2);
        x.rounded()
    });
    (
        compare(&d2, Coordinate::sum(&[(cutoff, 1), (skin, 1)])),
        delta,
    )
}

/// Classify a distance near an RDF shell without rounding either the
/// translation or the rational shell edge. Return bins beyond the cutoff.
#[cold]
pub(crate) fn shell(a: Vec3, b: Vec3, image: Vec3, h: &Tensor, cutoff: f64, bins: usize) -> usize {
    let mut d2 = [0; 2 * N];
    for k in 0..3 {
        component(a, b, image, h, k).add_square(&mut d2);
    }
    // Compare B² |d|² to (k R)². With B <= 10^6 we need at most
    // 2*2154 + 2 + 40 = 4350 bits. The accumulator holds 4352.
    let scale = (bins as u128).pow(2);
    let mut carry = 0;
    for word in &mut d2 {
        let v = u128::from(*word) * scale + carry;
        *word = v as u64;
        carry = v >> 64;
    }
    debug_assert_eq!(carry, 0);
    let (mut low, mut high) = (0, bins + 1);
    while low + 1 < high {
        let mid = (low + high) / 2;
        if compare(&d2, Coordinate::sum(&[(cutoff, mid as i64)])).is_lt() {
            high = mid;
        } else {
            low = mid;
        }
    }
    low
}

/// Compare 2 |p - start| with skin, without halving a tiny skin.
#[cold]
pub(crate) fn exceeds(p: Vec3, start: Vec3, skin: f64) -> bool {
    let mut d2 = [0; 2 * N];
    for k in 0..3 {
        Coordinate::sum(&[(p[k], 2), (start[k], -2)]).add_square(&mut d2);
    }
    compare(&d2, Coordinate::sum(&[(skin, 1)])).is_gt()
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn reference_point(x: Vec3, i: Vec3, h: &Tensor) -> Vec3 {
    std::array::from_fn(|k| component([0.; 3], x, i, h, k).rounded())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translation_grid_matches_full_accumulator() {
        // Bitwise agreement with all 34 words, including cancellation,
        // zero results, overflow and alignment boundaries.
        let maximum = |e: u64| f64::from_bits(((e + 1) << 52) - 1);
        let compare = |h: Tensor, p: Vec3, image: Vec3| {
            let grid = TranslationGrid::new(&h);
            let q = grid
                .as_ref()
                .and_then(|grid| grid.translate(p, image))
                .unwrap_or_else(|| translated(p, image, &h));
            // A displacement includes another input point. Check the
            // five-term translation against the full accumulator too.
            for a in [h[0], p, p.map(|x| -x), [f64::from_bits(1); 3]] {
                let expected = distance(a, p, image, &h, 0., 0.).1;
                let d = displacement(a, p, image, &h);
                if let Some(q) = grid.as_ref().and_then(|g| g.relative(a, p, image)) {
                    assert_eq!(q.map(f64::to_bits), expected.map(f64::to_bits));
                }
                assert_eq!(
                    d.map(f64::to_bits),
                    expected.map(f64::to_bits),
                    "{h:?} {a:?} {p:?} {image:?}"
                );
            }
            for (k, &x) in q.iter().enumerate() {
                let exact = component([0.; 3], p, image, &h, k).rounded();
                assert_eq!(
                    x.to_bits(),
                    exact.to_bits(),
                    "{h:?} {p:?} {image:?} -> {q:?} {exact}"
                );
            }
        };
        for high in [60, 61, 514, 1023, 1975, 2046] {
            let x = maximum(high);
            let y = maximum(high - 8);
            let z = maximum(high - 9);
            let h = [[x, -y, 0.], [x, x, -x], [-x, 0., x]];
            assert_eq!(TranslationGrid::new(&h).is_some(), high >= 61);
            assert!(TranslationGrid::new(&[[z; 3], h[1], h[2]]).is_none());
            if high >= 61 {
                let cube = [[x, 0., 0.], [0., x, 0.], [0., 0., x]];
                let g = TranslationGrid::for_offsets(&cube).unwrap();
                let d = g.relative([y; 3], [x; 3], [-1.; 3]).unwrap();
                assert_eq!(d, [-y; 3]);
            }
            for e in [0, high - 9, high - 8, high, high + 62, high + 63, high + 64] {
                if e > 2046 {
                    continue;
                }
                let p = maximum(e);
                for n in [0., 1., -1., 13., -1e8, (1_i64 << 52) as f64 - 1., 4.5e15] {
                    let image = [n, n, -n];
                    compare(h, [p, -p, p], image);
                    compare(h, [-x, -0., 0.], [n, 1., n]);
                    compare(h, [y, 0., -x], image.map(|v| -v));
                }
            }
        }
    }

    #[test]
    fn translation_window_includes_sign_and_carry_bits() {
        // Use the largest significands. Alternate a complete cancellation
        // with three large terms adding in the same direction.
        let value = |e: u64| f64::from_bits(((e + 1) << 52) - 1);
        for low in [52, 53, 1023, 1975] {
            for bits in 1..=53 {
                let m = (1_i64 << bits) - 1;
                let x = value(low);
                for width in 123..=125 {
                    let y = value(low + width - 53 - bits);
                    for terms in [
                        [(x, 1), (y, m), (-y, m), (x, -1)],
                        [(x, 1), (y, -m), (-y, m), (y, -m)],
                        [(x, 1), (y, m), (y, m), (y, m)],
                    ] {
                        #[cfg(feature = "cuda")]
                        assert_eq!(
                            narrow_with(&terms, device_integer),
                            narrow_translation(&terms)
                        );
                        let short = narrow_translation(&terms);
                        assert_eq!(short.is_some(), low >= 53 && width <= 124);
                        if let Some(q) = short {
                            assert_eq!(q, Coordinate::sum(&terms).rounded());
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn device_integer_conversion_keeps_round_and_sticky_bits() {
        for k in 53..=127 {
            let leading = 1_u128 << k;
            let unit = 1_u128 << (k - 52);
            for j in [0, 1, 2, 3, (1_u128 << 52) - 1] {
                for rest in [0, 1, unit / 2 - 1, unit / 2, unit / 2 + 1, unit - 1] {
                    let i = (leading + j * unit + rest) as i128;
                    for x in [i, i.wrapping_neg()] {
                        assert_eq!(device_integer(x), x as f64, "{x}");
                    }
                }
            }
        }
        assert_eq!(device_integer(0), 0.);
    }

    #[test]
    fn exact_arithmetic_extremes() {
        let tiny = f64::from_bits(1);
        let half = f64::EPSILON / 2.;
        for x in [tiny, f64::MIN_POSITIVE, 0.01, 1., 1e150, f64::MAX] {
            for sign in [1., -1.] {
                let v = x * sign;
                assert_eq!(Coordinate::sum(&[(v, 1)]).rounded(), v);
                assert_eq!(
                    Coordinate::sum(&[(v, 1 << 52), (tiny, -1), (v, -(1 << 52))]).rounded(),
                    -tiny
                );
                let a = [0.; 3];
                let h = [[0.; 3]; 3];
                assert_eq!(distance(a, [v, 0., 0.], a, &h, x, 0.).0, Ordering::Equal);
                assert_eq!(
                    distance(a, [v, tiny, 0.], a, &h, x, 0.).0,
                    Ordering::Greater
                );
                assert_eq!(distance(a, [v, 0., 0.], a, &h, x, tiny).0, Ordering::Less);
            }
        }
        assert_eq!(Coordinate::sum(&[(1., 1), (half, 1)]).rounded(), 1.);
        assert_eq!(
            Coordinate::sum(&[(1., 1), (half, 1), (tiny, 1)]).rounded(),
            1f64.next_up()
        );
        assert_eq!(
            Coordinate::sum(&[(1., 1), (half, 3)]).rounded(),
            1. + 4. * half
        );
        assert!(exceeds([tiny, 0., 0.], [0.; 3], tiny));
        assert!(!exceeds([tiny, 0., 0.], [0.; 3], 2. * tiny));
    }
}
