use std::f64::consts::{FRAC_PI_2, PI};

// Split ln(2) with the low 20 mantissa bits of the leading part
// cleared. Integer multiples in both exponent reducers are exact
// for the leading part. The residual after both parts is < 1.2e-26.
pub(crate) const LN_2_HI: f64 = 0.6931471803691238;
pub(crate) const LN_2_LO: f64 = 1.9082149292705877e-10;

/// Interpolate an analytic function at the roots of T_N(x/h). Its Taylor
/// polynomial and the remainder modulo the monic Chebyshev polynomial have
/// identical values there. The function's derivatives at zero cycle with
/// period four. All arithmetic here happens at compile time.
///
/// The Taylor tail after degree 35 on these intervals is below 1e-33.
/// Before rounding, the interpolation error is bounded by
/// 2 (h/2)^N max|f^(N)| / N!, below 5e-18 for all three choices.
pub(crate) const fn coefficients<const N: usize>(h: f64, cycle: [f64; 4]) -> [f64; N] {
    // Recurrence for monic Chebyshev polynomials on [-h,h].
    let mut previous = [0.; 36];
    let mut current = [0.; 36];
    previous[0] = 1.;
    current[1] = 1.;
    let mut k = 2;
    while k <= N {
        let factor = h * h / if k == 2 { 2. } else { 4. };
        let mut next = [0.; 36];
        let mut j = 0;
        while j < k {
            next[j + 1] = current[j];
            next[j] -= previous[j] * factor;
            j += 1;
        }
        previous = current;
        current = next;
        k += 1;
    }
    let mut result = [0.; N];
    let mut series = [0.; 36];
    let mut factorial = 1.;
    k = 0;
    while k < 36 {
        series[k] = cycle[k % 4] / factorial;
        k += 1;
        factorial *= k as f64;
    }
    while k > N {
        k -= 1;
        let mut j = 0;
        while j < N {
            series[k - N + j] -= current[j] * series[k];
            j += 1;
        }
    }
    k = 0;
    while k < N {
        result[k] = series[k];
        k += 1;
    }
    result
}

pub(crate) const COS: [f64; 18] = coefficients(FRAC_PI_2, [1., 0., -1., 0.]);
pub(crate) const SIN: [f64; 19] = coefficients(FRAC_PI_2, [0., 1., 0., -1.]);

/// Cosine cutoff and derivative on `t ∈ [0,1]`. Center the interpolant
/// at 1/2. Evaluate two independent chains in x⁴ for each function.
#[inline]
pub(crate) fn cutoff(t: f64) -> (f64, f64) {
    cutoff_variant::<false>(t)
}

/// Select explicit binary64 fused products for the device polynomials
/// and chain updates. Retain the original operation order on the host.
/// No global contraction flag affects geometric predicates.
#[inline(always)]
pub(crate) fn multiply_add<const FUSED: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FUSED { a.mul_add(b, c) } else { a * b + c }
}

#[inline]
pub(crate) fn cutoff_variant<const FUSED: bool>(t: f64) -> (f64, f64) {
    let mad = multiply_add::<FUSED>;
    let x = PI * (t - 0.5);
    let x2 = x * x;
    let x4 = x2 * x2;
    let eval = |coeff: &[f64]| {
        let mut even = coeff[16];
        let mut odd = coeff[14];
        for k in (0..3).rev() {
            even = mad(even, x4, coeff[4 * k + 4]);
            odd = mad(odd, x4, coeff[4 * k + 2]);
        }
        mad(x4, even, mad(x2, odd, coeff[0]))
    };
    let c = eval(&COS);
    let s = eval(&SIN[1..]);
    (0.5 * (1. - x * s), -FRAC_PI_2 * c)
}

/// tanh(a) for the portable network. Reduce exp(-2|a|) = 2^n exp(r)
/// and fold the denominator of its order (6,6) Padé approximation into
/// the division in (1 - exp)/(1 + exp). Above 20, tanh rounds to ±1.
#[inline]
pub(crate) fn tanh(a: f64) -> f64 {
    use std::f64::consts::LOG2_E;
    let x = if a.abs() > 20. { -40. } else { -2. * a.abs() };
    // SHIFT has an ULP of one and twelve low zero bits. Adding it
    // rounds x/ln(2) to an integer n in [-58,0]. Its low bits let
    // us add n to the exponent of 1.0 without a float-to-int cast.
    const SHIFT: f64 = 1.5 * (1u64 << 52) as f64;
    let rounded = SHIFT + x * LOG2_E;
    let n = rounded - SHIFT;
    let scale = f64::from_bits(1f64.to_bits().wrapping_add(rounded.to_bits() << 52));
    let r = (x - n * LN_2_HI) - n * LN_2_LO;
    let s = r * r;
    // P(r) = even + odd, P(-r) = even - odd. On |r| < 0.347,
    // |exp(r) - P(r)/P(-r)| < 3.2e-19 before rounding.
    let even = 665280. + s * (75600. + s * (840. + s));
    let odd = r * (332640. + s * (10080. + s * 42.));
    let hi = even - odd;
    let lo = scale * (even + odd);
    // When the scale is one, form the difference without cancellation.
    let top = if scale == 1. { -2. * odd } else { hi - lo };
    (top / (hi + lo)).copysign(a)
}

#[cfg(test)]
pub(crate) fn activation_probes(mut check: impl FnMut(f64)) {
    // Both neighbors of each power-of-two range boundary, down
    // through the subnormal tail where 1 - exp(-2|x|) rounds to 0.
    for n in 0..=58 {
        let x = (f64::from(n) + 0.5) * (std::f64::consts::LN_2 / 2.);
        for t in [x.next_down(), x, x.next_up()] {
            check(t);
            check(-t);
        }
    }
    for exponent in 0..2047u64 {
        for m in [0, 1, (1 << 52) - 1] {
            let x = f64::from_bits((exponent << 52) | m);
            check(x);
            check(-x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scalar_tanh_accuracy() {
        let mut worst = 0.0_f64;
        let mut check = |x: f64| {
            let y = tanh(x);
            let reference = x.tanh();
            let error = (y - reference).abs();
            worst = worst.max(error);
            assert!(error < 5e-16, "tanh({x}) error {error:e}");
            assert!(
                error <= 5. * f64::EPSILON * reference.abs(),
                "tanh({x}) relative error {}",
                error / reference.abs()
            );
        };
        for i in -1_000_000..=1_000_000 {
            check(f64::from(i) / 40000.);
        }
        activation_probes(check);
        for x in [-0., 0., f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(tanh(x).to_bits(), x.tanh().to_bits());
        }
        assert!(tanh(f64::NAN).is_nan());
        eprintln!("scalar tanh max absolute error {worst:e}");
    }
    #[test]
    fn scalar_cutoff_accuracy() {
        for (fused, function) in [
            (false, cutoff as fn(f64) -> (f64, f64)),
            (true, cutoff_variant::<true>),
        ] {
            let mut worst = [0.0_f64; 2];
            for i in 0..=1_000_000 {
                let t = f64::from(i) / 1e6;
                let (s, c) = (PI * t).sin_cos();
                let (v, dv) = function(t);
                worst[0] = worst[0].max((v - 0.5 * (1. + c)).abs());
                worst[1] = worst[1].max((dv + FRAC_PI_2 * s).abs());
            }
            eprintln!("scalar cutoff fused={fused} max absolute errors {worst:?}");
            assert!(worst[0] < 6e-16 && worst[1] < 2e-15);
        }
    }
}
