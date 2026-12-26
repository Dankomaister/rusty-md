use super::super::{Edge, P, Packet, Scratch, angular};

// Exercise arbitrary signs of the projections, cancellation, near-parallel
// and antiparallel unit vectors, each extra invariant and missing edges.
#[test]
fn closed_forms_agree_with_full_moments_and_gradients() {
    use crate::geometry::{dot, mul};
    let mut random = crate::random::Stream::new(379974, 5);
    let mut worst = [0f64; 3];
    let mut max_err = [0f64; 3];
    let mut n = 0;
    for degree in 1..=8 {
        for mask in 0..64 {
            for mode in 0..80 {
                let mut next = || random.normal();
                let mut mask_bit = 1;
                let switches = [2, 1, 2, 3, 3, 4].map(|l| {
                    let on = l <= degree && mask & mask_bit != 0;
                    mask_bit *= 2;
                    on
                });
                let na = [1, 3, 7, 10, 19, 32][mode % 6];
                let d = crate::nep::Dimensions {
                    angular: na,
                    radial: 3,
                    angular_basis: 2,
                    radial_basis: 1,
                    hidden: 12,
                    l_max: degree,
                    extra: switches,
                };
                let nc = d.components();
                let nq = d.descriptors();
                let mut s = Scratch {
                    axial: angular::axial_extras(),
                    ..Scratch::default()
                };
                s.q.resize(nq, 0.);
                s.partials.resize(nq - d.radial, [0.; 3]);
                s.gradient = (0..nq).map(|_| next()).collect();
                s.angles.groups.resize(2, Packet::default());
                s.angular.resize(P * 2 * na, 0.);
                s.angular_derivative.resize(P * 2 * na, 0.);
                let mut u = std::array::from_fn(|_| next());
                if mode % 5 == 1 {
                    u = [0., 0., 1.];
                }
                let mut v: [f64; 3] = std::array::from_fn(|_| next());
                match mode % 10 {
                    1 => v = u,
                    2 => v = mul(u, -1.),
                    3 => v = std::array::from_fn(|a| u[a] + next() * 1e-6),
                    4 => v = std::array::from_fn(|a| -u[a] + next() * 1e-9),
                    _ => {}
                }
                let ct = if mode % 7 == 0 { 1 } else { 2 };
                let mut mh = vec![0.; nc * na];
                let mut ys = vec![0.; nc * 2];
                for e in 0..ct {
                    let unit = [u, v][e];
                    let unit = mul(unit, 1. / dot(unit, unit).sqrt());
                    let mut angle = P + e;
                    if ct == 2 && (mode + 1) % 13 == e {
                        angle = 0;
                    }
                    s.edges.push(Edge {
                        angle,
                        unit,
                        inverse: 0.1 + next().abs(),
                        ..Edge::default()
                    });
                    let y = &mut ys[e * nc..(e + 1) * nc];
                    angular::evaluate(unit, degree, y);
                    if angle > 0 {
                        for i in 0..na {
                            let g = if e == 1 && mode % 10 <= 4 && s.edges[0].angle > 0 {
                                let a = s.angular[P * na + i];
                                if i % 2 == 0 { a } else { -a }
                            } else {
                                next()
                            };
                            s.angular[na * angle + i] = g;
                            s.angular_derivative[na * angle + i] = next();
                            for a in 0..nc {
                                mh[nc * i + a] += y[a] * g;
                            }
                        }
                    }
                }
                let mut q = vec![0.; nq];
                let mut h = vec![0.; na * nc];
                angular::invariants::<false>(d, &mh, &mut h, &mut q);
                angular::invariants::<true>(d, &mh, &mut h, &mut s.gradient);
                s.bond_invariants(ct, d);
                let optimized = s.bond_gradient(ct, d);
                let mut compare = |k: usize, a: f64, b: f64| {
                    let diff = (a - b).abs();
                    let scaled = diff / (1. + a.abs().max(b.abs()));
                    assert!(scaled < 2e-11, "{mask} {degree} {ct} {mode} {k} {a} {b}");
                    worst[k] = worst[k].max(scaled);
                    max_err[k] = max_err[k].max(diff);
                };
                for (a, b) in q[d.radial..].iter().zip(&s.q[d.radial..]) {
                    compare(0, *a, *b);
                }
                for e in 0..ct {
                    let edge = s.edges[e];
                    let y = &ys[e * nc..(e + 1) * nc];
                    let mut m = vec![0.; nc];
                    let mut radial = 0.;
                    for i in 0..na {
                        let w = na * edge.angle + i;
                        for a in 0..nc {
                            radial += s.angular_derivative[w] * y[a] * h[i * nc + a];
                            m[a] += s.angular[w] * h[i * nc + a];
                        }
                    }
                    let tangent = angular::angular_gradient(edge.unit, edge.inverse, y, &m, degree);
                    compare(1, radial, optimized[e].0);
                    for (a, b) in tangent.into_iter().zip(optimized[e].1) {
                        compare(2, a, b);
                    }
                }
                n += 1;
            }
        }
    }
    assert_eq!(n, 40960);
    eprintln!("checked {n} short environments, abs {max_err:?}, scaled {worst:?}");
}
