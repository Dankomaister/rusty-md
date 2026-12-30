//! Real spherical moments, rotational invariants and reverse derivatives.
use super::Dimensions;
use crate::Vec3;

// Keep the portable arithmetic unchanged on targets without native FMA.
const FUSED: bool = false;
include!(concat!(env!("OUT_DIR"), "/angular.rs"));

#[inline]
pub(crate) fn evaluate(u: Vec3, degree: usize, out: &mut [f64]) {
    harmonics(u, degree, out);
}

/// NEP stores descriptor channels consecutively within each invariant.
/// Moments are channel-major to keep the harmonic contractions contiguous.
pub(super) fn invariants<const BACK: bool>(
    d: Dimensions,
    moments: &[f64],
    adjoints: &mut [f64],
    q: &mut [f64],
) {
    let nc = d.components();
    for n in 0..d.angular {
        let s = &moments[n * nc..(n + 1) * nc];
        let g = &mut adjoints[n * nc..(n + 1) * nc];
        for l in 1..=d.l_max {
            let band = l * l - 1..l * (l + 2);
            let slot = d.radial + (l - 1) * d.angular + n;
            if BACK {
                let t = 2. * q[slot];
                for (v, &y) in g[band.clone()].iter_mut().zip(&s[band]) {
                    *v = t * y;
                }
            } else {
                q[slot] = s[band].iter().map(|&y| y * y).sum();
            }
        }
        let mut slot = d.radial + d.l_max * d.angular + n;
        for (which, &on) in d.extra.iter().enumerate() {
            if on {
                let value = extra::<BACK>(which, s, g, q[slot]);
                if !BACK {
                    q[slot] = value;
                }
                slot += d.angular;
            }
        }
    }
}

/// On-axis values normalize contractions of one or two directions.
pub(super) fn axial_extras() -> [f64; 6] {
    use super::model::MAX_L;
    let mut y = [0.; MAX_L * (MAX_L + 2)];
    harmonics([0., 0., 1.], MAX_L, &mut y);
    std::array::from_fn(|i| extra::<false>(i, &y, &mut [], 0.))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{dot, mul};
    use std::f64::consts::PI;

    #[test]
    fn each_degree_uses_exactly_its_own_components() {
        let u = [0.36, -0.48, 0.8];
        let l_max = super::super::model::MAX_L;
        let components = l_max * (l_max + 2);
        let mut full = vec![0.; components];
        harmonics(u, l_max, &mut full);
        let mut rng = crate::random::Stream::new(162, 654);
        let mut g: Vec<_> = (0..components).map(|_| rng.normal()).collect();
        for l in (0..=l_max).rev() {
            let n = l * (l + 2);
            let mut short = vec![f64::NAN; n];
            harmonics(u, l, &mut short);
            assert_eq!(short, full[..n]);
            g[n..].fill(0.);
            assert_eq!(
                angular_gradient(u, 1.25, &short, &g[..n], l),
                angular_gradient(u, 1.25, &full, &g, l_max)
            );
        }
    }

    #[test]
    fn individual_harmonic_gradients_including_poles() {
        let mut worst = 0.0_f64;
        for r in [
            [0., 0., 2.],
            [0., 0., -0.75],
            [0.2, 0.3, -1.],
            [1., 0., 0.],
            [-0.1, 0.8, 0.3],
            [0.0001, -0.001, 0.7],
        ] {
            let norm = dot(r, r).sqrt();
            let u = mul(r, norm.recip());
            let mut y = [0.; 80];
            harmonics(u, 8, &mut y);
            let h = norm * 3e-5;
            for k in 0..3 {
                let at = |step: f64| {
                    let mut p = r;
                    p[k] += step * h;
                    let mut v = [0.; 80];
                    harmonics(mul(p, dot(p, p).sqrt().recip()), 8, &mut v);
                    v
                };
                let [a, b, c, d] = [-2., -1., 1., 2.].map(at);
                for i in 0..80 {
                    let mut g = [0.; 80];
                    g[i] = 1.;
                    let gradient = angular_gradient(u, norm.recip(), &y, &g, 8);
                    let numerical = ((a[i] - d[i]) + 8. * (c[i] - b[i])) / (12. * h);
                    let error = (gradient[k] - numerical).abs() * norm;
                    worst = worst.max(error);
                    assert!(
                        error < 1e-8,
                        "component {i}, axis {k}, r={r:?}, delta={error}"
                    );
                    assert!(dot(r, gradient).abs() < 2e-14);
                }
            }
        }
        eprintln!("maximum scaled harmonic derivative error {worst:.3e}");
    }

    #[test]
    fn addition_theorem_and_cubic_normalization() {
        for axis in [
            [0., 0., 1.],
            [0.2, 0.3, -1.],
            [1., 0., 0.],
            [-0.1, 0.8, 0.3],
        ] {
            let mut y = [0.; 80];
            harmonics(mul(axis, 1. / dot(axis, axis).sqrt()), 8, &mut y);
            let s = y;
            for l in 1..=8 {
                let norm: f64 = s[l * l - 1..l * (l + 2)].iter().map(|x| x * x).sum();
                assert!((norm - (2 * l + 1) as f64 / (4. * PI)).abs() < 2e-13);
            }
            // Z-axis values of the six invariant definitions.
            let expected = [
                -0.007499480826664 * 8.,
                0.026596810706114,
                0.027493550848847 * 2.,
                -0.016836292699234 * 4.,
                0.008572620635186 * 8.,
                0.004860219061029 * 16.,
            ];
            for (i, q) in expected.into_iter().enumerate() {
                let a = extra::<false>(i, &s, &mut [], 0.);
                assert!((a - q).abs() < 2e-14, "term {i}: {a} versus {q}");
            }
        }
    }
}
