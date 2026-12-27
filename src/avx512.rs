//! Shared ISA gate and double precision vector math. No global target flags.
use std::arch::x86_64::*;

/// A capability, constructible only after CPU *and OS* feature detection.
#[derive(Clone, Copy)]
pub(crate) struct Avx512(());
impl Avx512 {
    pub fn detect() -> Option<Self> {
        (is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("popcnt")
            && is_x86_feature_detected!("fma"))
        .then_some(Self(()))
    }
}

use crate::math::{COS, LN_2_HI, LN_2_LO, SIN, coefficients};

/// SIMD exp. Reduce by a split ln(2), approximate the small residual by
/// the degree-11 interpolant, then restore its exponent with scalef.
/// The residual is at most ln(2)/2 up to range reduction roundoff.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(crate) fn exp(x: __m512d) -> __m512d {
    use std::f64::consts::LOG2_E;
    let v = _mm512_set1_pd;
    // Leave NaNs visible. The endpoints overflow or underflow identically
    // to the scalar function, and keep the reduction finite for ±infinity.
    let x = _mm512_min_pd(v(710.), _mm512_max_pd(v(-750.), x));
    let n = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm512_mul_pd(x, v(LOG2_E)),
    );
    let r = _mm512_fnmadd_pd(n, v(LN_2_HI), x);
    let r = _mm512_fnmadd_pd(n, v(LN_2_LO), r);
    let r2 = _mm512_mul_pd(r, r);
    const EXP: [f64; 12] = coefficients(std::f64::consts::LN_2 / 2., [1.; 4]);
    let mut even = v(EXP[10]);
    let mut odd = v(EXP[11]);
    for k in (0..5).rev() {
        even = _mm512_fmadd_pd(even, r2, v(EXP[2 * k]));
        odd = _mm512_fmadd_pd(odd, r2, v(EXP[2 * k + 1]));
    }
    _mm512_scalef_pd(_mm512_fmadd_pd(odd, r, even), n)
}

pub(crate) type V = __m512d;
pub(crate) const ZERO: V = {
    // SAFETY: all-zero bits represent eight f64 zeroes.
    unsafe { std::mem::zeroed() }
};
#[inline(always)]
pub(crate) fn lanes(x: V) -> [f64; 8] {
    // SAFETY: __m512d has the same lane order and size as [f64;8].
    unsafe { std::mem::transmute(x) }
}
#[inline(always)]
pub(crate) fn vector(x: [f64; 8]) -> V {
    // SAFETY: all f64 bit patterns are valid SIMD lanes, in array order.
    unsafe { std::mem::transmute(x) }
}

/// Deinterleave eight packed xyz triples, in atom order.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(crate) fn xyz([a, b, c]: [V; 3]) -> [V; 3] {
    let pick = |idx, mask| {
        let first = _mm512_permutex2var_pd(a, idx, b);
        _mm512_mask_permutexvar_pd(first, mask, idx, c)
    };
    [
        pick(_mm512_setr_epi64(0, 3, 6, 9, 12, 15, 18, 21), 0xc0),
        pick(_mm512_setr_epi64(1, 4, 7, 10, 13, 16, 19, 22), 0xe0),
        pick(_mm512_setr_epi64(2, 5, 8, 11, 14, 17, 20, 23), 0xe0),
    ]
}

/// Load eight neighboring xyz triples. Combine entries four apart
/// into a register, then unzip the coordinates and discard padding.
///
/// # Safety
/// Requires the checked ISA features and a nonempty coordinate array.
/// All indices in the packet (at most eight) must be in bounds.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(crate) unsafe fn gather(coords: &[crate::neighbors::Point], chunk: &[u32]) -> [V; 3] {
    debug_assert!(!coords.is_empty() && chunk.len() <= 8);
    let lane = |i: usize| {
        let index = chunk.get(i).copied().unwrap_or(0) as usize;
        debug_assert!(index < coords.len());
        // SAFETY: caller provides live IDs. Missing lanes use atom zero.
        // Each Point starts at a 32-byte boundary and contains exactly
        // four contiguous initialized doubles.
        unsafe { _mm256_load_pd(coords.as_ptr().add(index).cast()) }
    };
    let combine = |i| _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(lane(i)), lane(i + 4));
    let (a, b, c, d) = (combine(0), combine(1), combine(2), combine(3));
    let xz = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
    let zz = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
    let low = _mm512_unpacklo_pd(a, b);
    let high = _mm512_unpacklo_pd(c, d);
    [
        _mm512_permutex2var_pd(low, xz, high),
        _mm512_permutex2var_pd(_mm512_unpackhi_pd(a, b), xz, _mm512_unpackhi_pd(c, d)),
        _mm512_permutex2var_pd(low, zz, high),
    ]
}

/// Reduce eight rows to eight independent sums with a single shuffle tree.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(crate) fn horizontal(x: [V; 8]) -> V {
    let halves = |a, b| {
        _mm512_add_pd(
            _mm512_shuffle_f64x2::<0x44>(a, b),
            _mm512_shuffle_f64x2::<0xee>(a, b),
        )
    };
    let quarters = |a, b| {
        _mm512_add_pd(
            _mm512_shuffle_f64x2::<0x88>(a, b),
            _mm512_shuffle_f64x2::<0xdd>(a, b),
        )
    };
    let even = quarters(halves(x[0], x[2]), halves(x[4], x[6]));
    let odd = quarters(halves(x[1], x[3]), halves(x[5], x[7]));
    _mm512_add_pd(_mm512_unpacklo_pd(even, odd), _mm512_unpackhi_pd(even, odd))
}

/// Transpose a tile of eight registers. Both the dense network and
/// angular adjoints use this to exchange SIMD axes.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(crate) fn transpose(src: [V; 8]) -> [V; 8] {
    let mut a = [ZERO; 8];
    let mut b = [ZERO; 8];
    let mut dst = [ZERO; 8];
    for i in (0..8).step_by(2) {
        a[i] = _mm512_unpacklo_pd(src[i], src[i + 1]);
        a[i + 1] = _mm512_unpackhi_pd(src[i], src[i + 1]);
    }
    for i in [0, 1, 4, 5] {
        b[i] = _mm512_shuffle_f64x2::<0x88>(a[i], a[i + 2]);
        b[i + 2] = _mm512_shuffle_f64x2::<0xdd>(a[i], a[i + 2]);
    }
    for i in 0..4 {
        dst[i] = _mm512_shuffle_f64x2::<0x88>(b[i], b[i + 4]);
        dst[i + 4] = _mm512_shuffle_f64x2::<0xdd>(b[i], b[i + 4]);
    }
    dst
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(crate) fn tanh(x: V) -> V {
    use std::f64::consts::LOG2_E;
    let v = _mm512_set1_pd;
    // Reduce exp(-2|x|) = 2^n exp(r) as on the portable backend.
    let u = _mm512_mul_pd(v(-2.), _mm512_min_pd(v(20.), _mm512_abs_pd(x)));
    let n = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm512_mul_pd(u, v(LOG2_E)),
    );
    let r = _mm512_fnmadd_pd(n, v(LN_2_HI), u);
    let r = _mm512_fnmadd_pd(n, v(LN_2_LO), r);
    let s = _mm512_mul_pd(r, r);
    // The (6,6) Padé approximant is (even + odd) / (even - odd).
    let even = _mm512_fmadd_pd(
        s,
        _mm512_fmadd_pd(s, _mm512_add_pd(s, v(840.)), v(75600.)),
        v(665280.),
    );
    let odd = _mm512_mul_pd(
        r,
        _mm512_fmadd_pd(s, _mm512_fmadd_pd(s, v(42.), v(10080.)), v(332640.)),
    );
    // Combine tanh and Padé before dividing, keeping the odd
    // part intact even as r tends to zero and the scale becomes one.
    let scale = _mm512_scalef_pd(v(1.), n);
    let plus = _mm512_add_pd(v(1.), scale);
    let minus = _mm512_sub_pd(v(1.), scale);
    let top = _mm512_fmsub_pd(minus, even, _mm512_mul_pd(plus, odd));
    let bottom = _mm512_fmsub_pd(plus, even, _mm512_mul_pd(minus, odd));
    let t = _mm512_div_pd(top, bottom);
    _mm512_or_pd(_mm512_abs_pd(t), _mm512_and_pd(v(-0.), x))
}

/// Cosine cutoff and derivative with respect to normalized distance t.
/// Centering about 1/2 reduces the interpolation interval to [-π/2,π/2].
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(crate) fn cutoff(t: V) -> (V, V) {
    use std::f64::consts::{FRAC_PI_2, PI};
    let v = _mm512_set1_pd;
    let x = _mm512_mul_pd(v(PI), _mm512_sub_pd(t, v(0.5)));
    let x2 = _mm512_mul_pd(x, x);
    // Evaluate the coefficients below and above x^8 in independent
    // Horner chains, keeping both sine and cosine in flight.
    let x4 = _mm512_mul_pd(x2, x2);
    let x8 = _mm512_mul_pd(x4, x4);
    let mut ch = v(COS[16]);
    let mut cl = v(COS[6]);
    let mut sh = v(SIN[17]);
    let mut sl = v(SIN[7]);
    for k in (0..4).rev() {
        ch = _mm512_fmadd_pd(ch, x2, v(COS[2 * k + 8]));
        sh = _mm512_fmadd_pd(sh, x2, v(SIN[2 * k + 9]));
        if k < 3 {
            cl = _mm512_fmadd_pd(cl, x2, v(COS[2 * k]));
            sl = _mm512_fmadd_pd(sl, x2, v(SIN[2 * k + 1]));
        }
    }
    let c = _mm512_fmadd_pd(ch, x8, cl);
    let s = _mm512_fmadd_pd(sh, x8, sl);
    (
        _mm512_mul_pd(v(0.5), _mm512_fnmadd_pd(x, s, v(1.))),
        _mm512_mul_pd(v(-FRAC_PI_2), c),
    )
}
/// Load eight contiguous triples and return one register per axis.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(crate) fn xyz8(points: &[crate::Vec3; 8]) -> [V; 3] {
    let chunks = points.as_flattened().as_chunks::<8>().0;
    xyz([vector(chunks[0]), vector(chunks[1]), vector(chunks[2])])
}

/// Pack eight membership bytes (each 0 or 1) into a predicate mask.
/// Each bit lands at a distinct position of the high byte without carries.
#[inline]
pub(crate) fn mask8(mask: Option<&[u8]>, chunk: usize) -> u8 {
    mask.map_or(0xff, |m| {
        let bits = u64::from_le_bytes(m.as_chunks::<8>().0[chunk]);
        (bits.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gather_lane_order_and_tails() {
        use crate::neighbors::Point;
        if Avx512::detect().is_none() {
            return;
        }
        let coords: Vec<_> = (0..23)
            .map(|i| Point([i as f64, 1. + 2. * i as f64, 4. - 3. * i as f64, f64::NAN]))
            .collect();
        let indices = [22, 0, 9, 10, 15, 2, 2, 13];
        for n in 0..=8 {
            // SAFETY: detected above, all IDs index the 23 live coordinates.
            let parts = unsafe { gather(&coords, &indices[..n]) };
            for (axis, col) in parts.into_iter().enumerate() {
                assert_eq!(
                    lanes(col),
                    std::array::from_fn(
                        |i| coords[if i < n { indices[i] as usize } else { 0 }].0[axis]
                    )
                );
            }
        }
    }

    #[test]
    fn vector_math_accuracy() {
        if Avx512::detect().is_none() {
            return;
        }
        // SAFETY: detection checks all enabled extensions.
        unsafe { compare() };
    }
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn compare() {
        let rows = std::array::from_fn(|i| vector(std::array::from_fn(|j| (8 * i + j) as f64)));
        assert_eq!(
            lanes(horizontal(rows)),
            std::array::from_fn(|i| (64 * i + 28) as f64)
        );
        for (i, column) in transpose(rows).into_iter().enumerate() {
            assert_eq!(lanes(column), std::array::from_fn(|j| (8 * j + i) as f64));
        }
        let check_tanh = |x: f64, y: f64| {
            let reference = x.tanh();
            let error = (y - reference).abs();
            assert!(
                y.abs() <= 1. && error < 5e-16 && error <= 5. * f64::EPSILON * reference.abs(),
                "tanh({x}) = {y} vs {reference}"
            );
            error
        };
        let mut worst = [0f64; 3];
        for i in 0..=250_000 {
            // Include the original 250,001 points in lane zero, with
            // different interstitial points in the remaining lanes.
            let t: [f64; 8] =
                std::array::from_fn(|j| ((8 * i + j).min(2_000_000) as f64) / 2_000_000.);
            let (f, df) = cutoff(vector(t));
            let u = t.map(|x| 100. * (x - 0.5));
            let y = lanes(tanh(vector(u)));
            for j in 0..8 {
                let x = std::f64::consts::PI * t[j];
                let errors = [
                    (lanes(f)[j] - 0.5 * (1. + x.cos())).abs(),
                    (lanes(df)[j] + std::f64::consts::FRAC_PI_2 * x.sin()).abs(),
                    check_tanh(u[j], y[j]),
                ];
                for ((value, &error), limit) in
                    worst.iter_mut().zip(&errors).zip([4e-16, 8e-16, 5e-16])
                {
                    assert!(error < limit, "t={} error {error:e} >= {limit:e}", t[j]);
                    *value = value.max(error);
                }
            }
        }
        crate::math::activation_probes(|x| {
            check_tanh(x, lanes(tanh(vector([x; 8])))[0]);
        });
        if std::env::var_os("RMD_MATH_SWEEP").is_some() {
            for i in -3_125_000..3_125_000 {
                let x = std::array::from_fn(|j| f64::from(8 * i + j as i32) / 1e6);
                for (u, y) in x.into_iter().zip(lanes(tanh(vector(x)))) {
                    worst[2] = worst[2].max(check_tanh(u, y));
                }
            }
        }
        let edges = [
            0.,
            -0.,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::MIN,
            1e6,
            f64::NAN,
        ];
        let result = lanes(tanh(vector(edges)));
        for i in 0..7 {
            assert_eq!(result[i].to_bits(), edges[i].tanh().to_bits());
        }
        assert!(result[7].is_nan());
        let mut ulps = 0;
        for i in -93_750..88_750 {
            let input: [f64; 8] = std::array::from_fn(|k| (i * 8 + k as i32) as f64 / 1000.);
            let mut out = [0.; 8];
            // SAFETY: both arrays contain eight doubles.
            unsafe {
                _mm512_storeu_pd(out.as_mut_ptr(), exp(_mm512_loadu_pd(input.as_ptr())));
            }
            for (a, b) in out.into_iter().zip(input.map(f64::exp)) {
                ulps = ulps.max(a.to_bits().abs_diff(b.to_bits()));
                assert!(ulps <= 3, "{a} vs {b}");
            }
        }
        eprintln!("max abs cutoff/derivative/tanh {worst:?}, exp {ulps} ULP");
        let extreme = lanes(exp(vector([
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            0.,
            -0.,
            709.79,
            -750.,
            -1e9,
        ])));
        assert!(extreme[2].is_nan());
        assert_eq!(&extreme[..2], &[f64::INFINITY, 0.]);
        assert_eq!(&extreme[3..], &[1., 1., f64::INFINITY, 0., 0.]);
    }
}
