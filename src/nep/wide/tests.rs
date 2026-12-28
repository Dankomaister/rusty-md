use super::*;
use crate::geometry::dot;
use std::f64::consts::PI;

#[test]
fn harmonic_bands_and_tangent_with_exact_and_padded_lengths() {
    use super::super::{angular, model::MAX_L};
    use crate::Vec3;

    if Avx512::detect().is_none() {
        return;
    }
    let mut rng = crate::random::Stream::new(688, 792);
    let poison = vector([f64::NAN; 8]);
    for l in 0..=MAX_L {
        let n = l * (l + 2);
        for trial in 0..32 {
            let mut u: [Vec3; 8] = std::array::from_fn(|_| {
                let r = std::array::from_fn(|_| rng.normal());
                let norm = dot(r, r).sqrt();
                r.map(|x| x / norm)
            });
            u[0] = [0., 0., 1.];
            u[1] = [0., 0., -1.];
            u[2] = [-1., 0., 0.];
            let coordinates = std::array::from_fn(|a| vector(u.map(|v| v[a])));
            let inv = [1., 0.5, 0., 0.7, 1.5, 0.9, 0.125, 3.];
            let len = if trial % 2 == 0 {
                n
            } else {
                n.next_multiple_of(8)
            };
            let mut h = vec![poison; len];
            let mut g = vec![poison; len];
            for entry in &mut g[..n] {
                *entry = vector(std::array::from_fn(|_| rng.normal()));
            }
            // SAFETY: detection checks every enabled extension.
            let tangent = unsafe {
                harmonics(coordinates, l, &mut h);
                angular_gradient(coordinates, vector(inv), &h, &g, l)
            };
            for &v in &h[n..] {
                assert!(lanes(v).into_iter().all(f64::is_nan));
            }
            for (i, &v) in u.iter().enumerate() {
                let mut y = vec![0.; n];
                angular::evaluate(v, l, &mut y);
                for (&scalar, &packed) in y.iter().zip(&h) {
                    assert!((scalar - lanes(packed)[i]).abs() < 6e-14);
                }
                let a: Vec<_> = g[..n].iter().map(|&x| lanes(x)[i]).collect();
                let expected = angular::angular_gradient(v, inv[i], &y, &a, l);
                let actual = tangent.map(|x| lanes(x)[i]);
                for (x, y) in actual.into_iter().zip(expected) {
                    assert!((x - y).abs() < 2e-12, "l={l}, lane={i}, {x} vs {y}");
                }
                assert!(dot(v, actual).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn both_radial_projections_accumulate_across_tile_boundaries() {
    if Avx512::detect().is_none() {
        return;
    }
    let mut rng = crate::random::Stream::new(77, 751);
    for channels in 1..=super::super::model::MAX_CHANNELS {
        for orders in 1..=MAX_BASIS {
            let expansion = Expansion {
                cutoff: 4.,
                inverse: 0.25,
                channels,
                coefficients: (0..channels * orders).map(|_| rng.normal()).collect(),
            };
            let packed = Projection::new(&expansion);
            for (forward, weights) in [(true, &packed.columns), (false, &packed.rows)] {
                let (n, m) = if forward {
                    (orders, channels)
                } else {
                    (channels, orders)
                };
                let input: Vec<_> = (0..n).map(|_| rng.normal()).collect();
                let mut expected = [0.125; 32];
                let mut actual = expected;
                for (i, &x) in input.iter().enumerate() {
                    for (j, out) in expected[..m].iter_mut().enumerate() {
                        let index = if forward { i * m + j } else { j * n + i };
                        *out = x.mul_add(expansion.coefficients[index], *out);
                    }
                }
                // SAFETY: detection checks all enabled extensions.
                unsafe {
                    project(weights, &input, &mut actual);
                }
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn angular_projections_and_derivatives_through_every_width() {
    if Avx512::detect().is_none() {
        return;
    }
    let mut rng = crate::random::Stream::new(486, 796);
    for channels in 1..=super::super::model::MAX_CHANNELS {
        for orders in 1..=MAX_BASIS {
            let expansion = Expansion {
                cutoff: 4.,
                inverse: 0.25,
                channels,
                coefficients: (0..channels * orders).map(|_| rng.normal()).collect(),
            };
            let mut work = vec![vector([f64::NAN; 8]); 2 * orders];
            let mut values = vec![vector([f64::NAN; 8]); channels];
            let mut deriv = values.clone();
            let r = vector([0.125, 3.75, 4.1, 0.25, 1.75, 4., 2., f64::INFINITY]);
            let scratch: &mut [V] = if channels <= MAX_DIRECT_CHANNELS {
                &mut []
            } else {
                &mut work
            };
            // SAFETY: detection checks all enabled extensions.
            unsafe {
                sum_angular(&expansion, r, 0x5b, &mut values, &mut deriv, scratch);
            }
            // Evaluate the reference basis explicitly. The direct projection
            // keeps its intermediate values in registers.
            let (f, df) = work.split_at_mut(orders);
            // SAFETY: detection checks all enabled extensions.
            unsafe {
                basis::<false>(&expansion, r, 0x5b, f, df);
            }
            // The basis and its derivative have an independent trigonometric
            // check below. Isolate both matrix products here and check the
            // original fused summation order, including the masked lanes.
            let (f, df) = work.split_at(orders);
            for (input, output) in [(f, values), (df, deriv)] {
                for (n, actual) in output.into_iter().enumerate() {
                    let mut expected = [0.; 8];
                    for (k, &row) in input.iter().enumerate() {
                        let w = expansion.coefficients[channels * k + n];
                        for (v, x) in expected.iter_mut().zip(lanes(row)) {
                            *v = w.mul_add(x, *v);
                        }
                    }
                    assert_eq!(lanes(actual), expected);
                    assert_eq!([expected[2], expected[5], expected[7]], [0.; 3]);
                }
            }
        }
    }
}

#[test]
fn vector_basis_and_derivative_through_every_order() {
    if Avx512::detect().is_none() {
        return;
    }
    let e = Expansion {
        cutoff: 4.,
        inverse: 0.25,
        channels: 1,
        coefficients: vec![1.; MAX_BASIS],
    };
    let mut errors = [0_f64; 2];
    for count in 1..=MAX_BASIS {
        // Angular support can reach farther than radial support.
        // No lane of the first packet need be active in the radial sum.
        let mut values = [vector([f64::NAN; 8]); MAX_BASIS];
        let mut derivatives = values;
        // SAFETY: detection checks all enabled extensions.
        unsafe {
            basis::<false>(
                &e,
                vector([f64::INFINITY; 8]),
                0,
                &mut values[..count],
                &mut derivatives[..count],
            );
        }
        for &row in values[..count].iter().chain(&derivatives[..count]) {
            assert_eq!(lanes(row), [0.; 8]);
        }
        for j in (0..512).step_by(7) {
            let r = std::array::from_fn(|i| {
                if i == 7 {
                    f64::INFINITY
                } else {
                    e.cutoff * ((i + j) % 512) as f64 / 512.
                }
            });
            // The first packet also initializes the radial sums. Poison
            // all overwritten buffers, including their masked lanes.
            let dirty = [vector([f64::NAN; 8]); MAX_BASIS];
            let mut values = dirty;
            let mut sums = [vector([0.75; 8]); MAX_BASIS];
            let mut d1 = dirty;
            let mut d2 = dirty;
            // SAFETY: detection checks all enabled extensions.
            unsafe {
                basis::<false>(&e, vector(r), 0x7f, &mut values[..count], &mut d1[..count]);
                basis::<true>(&e, vector(r), 0x7f, &mut sums[..count], &mut d2[..count]);
            }
            for k in 0..count {
                let y = lanes(values[k]);
                let dy = lanes(d1[k]);
                assert_eq!((y[7], dy[7]), (0., 0.));
                assert_eq!(lanes(sums[k]), y.map(|v| 0.75 + v));
                assert_eq!(dy, lanes(d2[k]));
                // Independent T_k(cos theta) = cos(k theta). The
                // derivative at x = 1 is k², including k = 0.
                let k = k as f64;
                for i in 0..7 {
                    let t = r[i] / e.cutoff;
                    let (s, c) = (PI * t).sin_cos();
                    let fc = (c + 1.) * 0.5;
                    let dfc = -PI * e.inverse * s * 0.5;
                    let theta = (2. * (t - 1.).powi(2) - 1.).acos();
                    let (sin, cos) = (k * theta).sin_cos();
                    let dt = if t == 0. {
                        k * k
                    } else {
                        k * sin / theta.sin()
                    };
                    let derivative = dfc * cos + fc * dt * 4. * (t - 1.) * e.inverse;
                    errors[0] = errors[0].max((y[i] - cos * fc).abs());
                    errors[1] = errors[1].max((dy[i] - derivative).abs());
                }
            }
        }
    }
    eprintln!("AVX-512 normalized basis maximum errors {errors:?}");
    assert!(errors[0] < 2e-13 && errors[1] < 3e-11);
}

#[test]
fn short_angular_tiles_match_an_independent_site_pass() {
    use super::super::Dimensions;

    if Avx512::detect().is_none() {
        return;
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn check<const A: usize, const C: usize>(d: Dimensions) {
        let na = d.angular;
        let nc = d.components().next_multiple_of(8);
        let start = (na / 8) * nc;
        let poison = vector([f64::NAN; 8]);
        let make = |i| {
            let mut s = Site {
                q: vec![-17.; d.descriptors().next_multiple_of(8)],
                gradient: (0..d.descriptors())
                    .map(|j| ((17 * j + i) % 29) as f64 / 8. - 1.)
                    .collect(),
                panel: vec![ZERO; nc],
                moments: vec![ZERO; start + nc],
                adjoints: vec![[f64::NAN; 8]; start + nc],
                ..Site::default()
            };
            s.moments[start..].fill(poison);
            s.panel[..d.components()].fill(poison);
            s
        };
        let mut reference: [Site; 8] = std::array::from_fn(make);
        let mut batch: [Site; 8] = std::array::from_fn(make);
        for (i, (one, shared)) in reference.iter_mut().zip(&mut batch).enumerate() {
            // Binary fractions keep the moment sums exact regardless
            // of the order of the horizontal reduction. Include a
            // different packet count in each lane and one empty site.
            let data = |j| {
                vector(std::array::from_fn(|k| {
                    ((j * 31 + k * 11 + i) % 47) as f64 / 32. - 0.75
                }))
            };
            let w: Vec<_> = (0..na * i).map(data).collect();
            let h: Vec<_> = (0..nc * i).map(data).collect();
            moments::<A, C>(&w, na, na - A, &h, &mut one.moments[start..]);
            component_sums::<A>(&w, na, na - A, &h, &mut shared.panel);
            invariants::<false>(d, one, false);
            invariants::<false>(d, shared, true);
        }
        shared_invariants::<false>(d, &mut batch, &[]);
        let gradient: Vec<_> = (0..d.descriptors())
            .map(|j| vector(std::array::from_fn(|i| batch[i].gradient[j])))
            .collect();
        shared_invariants::<true>(d, &mut batch, &gradient);
        let stride = na.next_multiple_of(8);
        for (one, shared) in reference.iter_mut().zip(&mut batch) {
            assert_eq!(one.q, shared.q);
            invariants::<true>(d, one, false);
            invariants::<true>(d, shared, true);
            for (u, v) in one
                .adjoints
                .chunks_exact(stride)
                .zip(shared.adjoints.chunks_exact(stride))
            {
                assert_eq!(&u[..na], &v[..na]);
            }
        }
    }

    for angular in 1..=32 {
        for l in 1..=8 {
            for enabled in [false, true] {
                let d = Dimensions {
                    angular,
                    l_max: l,
                    radial: 5,
                    radial_basis: 3,
                    angular_basis: 9,
                    extra: [2, 1, 2, 3, 3, 4].map(|n| enabled && l >= n),
                    hidden: 31,
                };
                // SAFETY: detection checks all enabled extensions.
                unsafe {
                    match angular % 8 {
                        1 => check::<1, 8>(d),
                        2 => check::<2, 8>(d),
                        3 => check::<3, 5>(d),
                        _ => {}
                    }
                }
            }
        }
    }
}

#[test]
fn contract_all_bands_with_padding_and_a_partial_radial_force() {
    use super::super::model::{MAX_CHANNELS, MAX_L};
    if Avx512::detect().is_none() {
        return;
    }
    // Dyadic inputs keep every product and sum exact. This reference
    // accumulates one channel at a time and never reads padded rows.
    let mut rng = crate::random::Stream::new(705, 546);
    let mut sample = || std::array::from_fn(|_| (rng.normal() * 32.).round() / 32.);
    for na in 1..=MAX_CHANNELS {
        let g: Vec<_> = (0..na).map(|_| vector(sample())).collect();
        let dg: Vec<_> = (0..na).map(|_| vector(sample())).collect();
        let stride = na.next_multiple_of(8);
        for degree in 1..=MAX_L {
            let components = degree * (degree + 2);
            let nc = components.next_multiple_of(8);
            let h: Vec<_> = (0..nc)
                .map(|i| {
                    if i < components {
                        vector(sample())
                    } else {
                        ZERO
                    }
                })
                .collect();
            let mut weights = vec![[f64::NAN; 8]; stride * nc / 8];
            let start = sample();
            let mut force = start;
            let mut gradient = vec![[0.; 8]; nc];
            for n in 0..na {
                for (tile, row) in weights.chunks_mut(stride).enumerate() {
                    row[n] = sample();
                    for (k, &w) in row[n].iter().enumerate() {
                        let i = tile * 8 + k;
                        for (lane, r) in force.iter_mut().enumerate() {
                            gradient[i][lane] += w * lanes(g[n])[lane];
                            *r += w * lanes(dg[n])[lane] * lanes(h[i])[lane];
                        }
                    }
                }
            }
            let mut actual = vec![vector([f64::NAN; 8]); nc];
            // SAFETY: backend capabilities were checked above.
            let radial = unsafe { contract(&h, &g, &dg, &weights, vector(start), &mut actual) };
            assert_eq!(lanes(radial), force);
            for (v, w) in actual.into_iter().zip(gradient) {
                assert_eq!(lanes(v), w);
            }
        }
    }
}

#[test]
fn reversed_partial_masks_have_an_exact_inverse() {
    if Avx512::detect().is_none() {
        return;
    }
    let x = vector(std::array::from_fn(|i| i as f64 + 1.));
    let y = vector(std::array::from_fn(|i| 9. + i as f64));
    let mut count = 0;
    for a in 1..=255u8 {
        for b in 1..=255u8 {
            if a & b.reverse_bits() != 0 {
                continue;
            }
            count += 1;
            // SAFETY: every extension is checked at test start.
            let (left, right) = unsafe {
                let p = merge_lanes(x, y, b);
                (lanes(_mm512_maskz_mov_pd(a, p)), lanes(right_lanes(p, b)))
            };
            for i in 0..8 {
                assert_eq!(left[i], if a & (1 << i) != 0 { 1. + i as f64 } else { 0. });
                assert_eq!(right[i], if b & (1 << i) != 0 { 9. + i as f64 } else { 0. });
            }
        }
    }
    assert_eq!(count, 3usize.pow(8) - 2 * 2usize.pow(8) + 1);
}
