//! Angular invariants for short mixed rows in the batched network.
//! A Gram matrix of three unit vectors has at most three independent
//! off-diagonal entries. Contract the invariants and differentiate in
//! these coordinates, then project onto the tangent plane of each bond.
//! Rows with more directions or other couplings use the full harmonics.
use super::{Array, Bond, Plan, Row, Shape};
use crate::{Vec3, geometry::mul};

#[inline(always)]
pub(super) fn available(s: Shape, active: usize) -> bool {
    // At degree two the usual per-edge and per-channel storage has
    // eight components. Here we only need three and six respectively.
    s.batch != 0 && s.na > 0 && (2..=4).contains(&s.degree) && s.extra & !7 == 0 && active <= 3
}

#[inline(always)]
fn direction(p: &Plan, span: Row, i: usize, active: usize) -> [f32; 3] {
    if i < active {
        let at = (span.start + i) * p.shape.nc;
        std::array::from_fn(|k| p.mixed.y.get(at + k))
    } else {
        [0.; 3]
    }
}

#[inline(always)]
fn product(p: [f32; 3], q: [f32; 3]) -> f32 {
    p[0].mul_add(q[0], p[1].mul_add(q[1], p[2] * q[2]))
}

/// One lane per angular channel. Use the warp's existing 16 by 24
/// moment table to keep three weights and three cosines across the
/// two matrix products. Their adjoints replace the harmonic adjoints.
#[inline(always)]
pub(super) fn pass<const BACK: bool>(
    p: &Plan,
    row: usize,
    lane: usize,
    values: Array<f32>,
    moment: Array<f32>,
) {
    let s = p.shape;
    if lane >= s.na {
        return;
    }
    let (weights, cosines) = if BACK {
        (
            std::array::from_fn(|k| moment.get(lane + k * 16)),
            std::array::from_fn(|k| moment.get(lane + (k + 3) * 16)),
        )
    } else {
        let active = p.active(row);
        let span = p.row.get(row);
        let start = span.start * s.edge_channels() + (s.nr + lane) * span.pitch;
        let g = std::array::from_fn(|k| {
            if k < active {
                p.mixed.g.get(start + k).value
            } else {
                0.
            }
        });
        let [a, b, c] = std::array::from_fn(|k| direction(p, span, k, active));
        let x = [product(b, c), product(c, a), product(a, b)];
        for i in 0..3 {
            moment.set(lane + i * 16, g[i]);
            moment.set(lane + (i + 3) * 16, x[i]);
        }
        (g, x)
    };
    let (dg, dc) = gram_channel::<BACK>(s.degree, s.extra, weights, cosines, |i, v| {
        let slot = s.nr + i * s.na + lane;
        if BACK {
            values.get(slot)
        } else {
            values.set(slot, v);
            0.
        }
    });
    if BACK {
        let adj = p.mixed.adjoint.offset(row * s.na * s.nc);
        for i in 0..3 {
            adj.set(lane + i * s.na, dg[i]);
            adj.set(lane + (i + 3) * s.na, dc[i]);
        }
    }
}

/// Accumulate the radial slope, then differentiate the two dot
/// products involving this bond. The derivative for the cosine with
/// neighbor a is stored opposite b and vice versa.
#[inline(always)]
pub(super) fn gradient(
    p: &Plan,
    span: Row,
    row: usize,
    pos: usize,
    active: usize,
    bond: &Bond,
    radial: &mut f32,
) -> Vec3 {
    let s = p.shape;
    let adj = p.mixed.adjoint.offset(row * s.na * s.nc);
    let a = (pos + 1) % 3;
    let b = (pos + 2) % 3;
    let mut ga = 0_f32;
    let mut gb = 0_f32;
    let begin = span.start * s.edge_channels() + s.nr * span.pitch + pos;
    for n in 0..s.na {
        *radial = adj
            .get(pos * s.na + n)
            .mul_add(p.mixed.g.get(begin + n * span.pitch).slope, *radial);
        ga += adj.get((b + 3) * s.na + n);
        gb += adj.get((a + 3) * s.na + n);
    }
    if active < 2 {
        return [0.; 3];
    }
    let u = bond.unit.map(|x| x as f32);
    let x = direction(p, span, a, active);
    let y = direction(p, span, b, active);
    let dot = ga.mul_add(product(x, u), gb * product(y, u));
    let g = std::array::from_fn(|i| (-dot).mul_add(u[i], ga.mul_add(x[i], gb * y[i])));
    let projected = mul(g.map(f64::from), bond.inverse.abs());
    if bond.inverse < 0. {
        mul(projected, super::CONTACT)
    } else {
        projected
    }
}

// An angular channel with at most three active neighbors. x[i] is
// the cosine of the angle between neighbors j,k opposite bond i.
// Pad unused directions with zero weight. For each harmonic degree,
// the addition theorem replaces the norm by one Legendre polynomial
// on each of the three off-diagonal entries of the Gram matrix.
#[inline(always)]
fn gram_channel<const BACK: bool>(
    degree: usize,
    extra: u32,
    g: [f32; 3],
    x: [f32; 3],
    mut feature: impl FnMut(usize, f32) -> f32,
) -> ([f32; 3], [f32; 3]) {
    let [a, b, c] = g;
    let [u, v, w] = x;
    let abc = a * b * c;
    let pairs = [b * c, c * a, a * b];
    let triple = [pairs[0] * (b + c), pairs[1] * (c + a), pairs[2] * (a + b)];
    let sumsq = product(g, g);
    let at = |p| sumsq + 2. * product(pairs, p);
    let c1 = 3. * (0.25 * std::f32::consts::FRAC_1_PI);
    let c2 = 5. * (0.25 * std::f32::consts::FRAC_1_PI);
    let c3 = 7. * (0.25 * std::f32::consts::FRAC_1_PI);
    let c4 = 9. * (0.25 * std::f32::consts::FRAC_1_PI);
    let p2 = x.map(|t| (1.5 * t).mul_add(t, -0.5));
    let p3 = x.map(|t| (2.5 * t).mul_add(t, -1.5) * t);
    let p4 = x.map(|t| {
        let h = t * t;
        4.375_f32.mul_add(h, -3.75).mul_add(h, 0.375)
    });
    let one = c1 * at(x);
    let mut m1 = feature(0, one);
    let m2 = feature(1, c2 * at(p2));
    let m3 = if degree >= 3 {
        feature(2, c3 * at(p3))
    } else {
        0.
    };
    let m4 = if degree >= 4 {
        feature(3, c4 * at(p4))
    } else {
        0.
    };
    // For 222 normalize tr[(uu'−I/3)(vv'−I/3)(ww'−I/3)] by
    // its value on three identical unit vectors. For 112 use the
    // contraction of uv' with the traceless tensor for w. Distinct,
    // twice repeated and thrice repeated directions contribute
    // separately. These constants include the Wigner 3j normalization.
    // −√(2/35) (5/4π)^(3/2) and √(2/15) (3/4π) √(5/4π).
    const C222: f32 = -0.059995846613312816_f64 as f32;
    const C112: f32 = 0.054987101697693185_f64 as f32;
    let mut k = degree;
    let cubes = (a * a).mul_add(a, (b * b).mul_add(b, c * c * c));
    let xy = u.mul_add(v, (u + v) * w);
    let tu = 27_f32.mul_add(u * v * w, (-9_f32).mul_add(product(x, x), 6.));
    let tv = 3_f32.mul_add(xy, -(u + v + w));
    let mut f222 = 0.;
    let mut f112 = 0.;
    let tot = product(triple, p2);
    if extra & 1 != 0 {
        f222 = C222 * feature(k, C222 * abc.mul_add(tu, 3_f32.mul_add(tot, cubes)));
        k += 1;
    }
    if extra & 2 != 0 {
        let d = feature(k, (7. / 15.) * one * one);
        m1 += (14. / 15.) * one * d;
        k += 1;
    }
    if extra & 4 != 0 {
        f112 = C112
            * feature(
                k,
                C112 * abc.mul_add(tv, 2_f32.mul_add(product(triple, x), cubes + tot)),
            );
    }
    if !BACK {
        return ([0.; 3], [0.; 3]);
    }
    // Accumulate derivatives of the power sums in d1..d4 and of
    // the cubic terms in f222 and f112. dc differentiates by the
    // cosine opposite i, dg by the weight of the incident bond i.
    let d1 = (2. * c1) * m1;
    let d2 = (2. * c2) * m2;
    let d3 = (2. * c3) * m3;
    let d4 = (2. * c4) * m4;
    let diag = d1 + d2 + d3 + d4;
    let sum = f222 + f112;
    let h = 3_f32.mul_add(f222, f112);
    let j = 2. * f112;
    let r = f222.mul_add(tu, f112 * tv);
    let mut m = [0.; 3];
    let mut b2 = [0.; 3];
    let mut dc = [0.; 3];
    let mut dg = [0.; 3];
    for i in 0..3 {
        let p = (i + 1) % 3;
        let q = (i + 2) % 3;
        let z = x[i];
        let sq = z * z;
        m[i] = d4.mul_add(p4[i], d3.mul_add(p3[i], d2.mul_add(p2[i], d1 * z)));
        b2[i] = h.mul_add(p2[i], j * z);
        let dp = d4.mul_add(
            17.5_f32.mul_add(sq, -7.5) * z,
            d3.mul_add(7.5_f32.mul_add(sq, -1.5), d2.mul_add(3. * z, d1)),
        );
        let dt = f222.mul_add(
            27_f32.mul_add(x[p] * x[q], -18. * z),
            f112 * 3_f32.mul_add(x[p] + x[q], -1.),
        );
        dc[i] = abc.mul_add(dt, triple[i].mul_add(h.mul_add(3. * z, j), pairs[i] * dp));
    }
    for i in 0..3 {
        let p = (i + 1) % 3;
        let q = (i + 2) % 3;
        let t = pairs[i].mul_add(r, g[i] * (3. * sum).mul_add(g[i], diag));
        let b = (2. * g[i] + g[p]).mul_add(b2[q], m[q]);
        let c = (2. * g[i] + g[q]).mul_add(b2[p], m[p]);
        dg[i] = g[q].mul_add(c, g[p].mul_add(b, t));
    }
    (dg, dc)
}

#[test]
fn three_bonds_match_the_harmonic_expansion_and_its_gradient() {
    use super::angular::{angular_gradient, extra, harmonics};
    use crate::geometry::dot;
    let u = [0.6, 0.8, 0.];
    let v = [0., -0.8, 0.6];
    let dz = [0.25, -0.5, -1., 0.625, -0.875, 0.375, 0.75];
    for w in [[1., 0., 0.], u, u.map(|v| -v), v] {
        let units = [u, v, w];
        let y = units.map(|r| {
            let mut h = [0.; 24];
            harmonics(r, 4, &mut h);
            h
        });
        let x: [f64; 3] = std::array::from_fn(|i| dot(units[(i + 1) % 3], units[(i + 2) % 3]));
        for active in 0..=3 {
            let mut weights = [-0.75, 0.25, 1.];
            weights[active..].fill(0.);
            let moments: [f64; 24] =
                std::array::from_fn(|j| (0..active).map(|i| weights[i] * y[i][j]).sum());
            for degree in 2..=4 {
                for mask in 0..8 {
                    let mut reference = [0.; 7];
                    let mut gradient = [0.; 24];
                    for l in 1..=degree {
                        for j in l * l - 1..l * (l + 2) {
                            reference[l - 1] += moments[j] * moments[j];
                            gradient[j] = 2. * moments[j] * dz[l - 1];
                        }
                    }
                    let mut k = degree;
                    for term in 0..3 {
                        if mask & (1 << term) != 0 {
                            reference[k] = extra::<false>(term, &moments, &mut [], 0.);
                            extra::<true>(term, &moments, &mut gradient, dz[k]);
                            k += 1;
                        }
                    }
                    let g = weights.map(|z| z as f32);
                    let cos = x.map(|z| z as f32);
                    let mut values = [0.; 7];
                    gram_channel::<false>(degree, mask, g, cos, |j, val| {
                        values[j] = val as f64;
                        0.
                    });
                    let (dg, dc) = gram_channel::<true>(degree, mask, g, cos, |j, _| dz[j] as f32);
                    for j in 0..k {
                        assert!((values[j] - reference[j]).abs() < 2e-6);
                    }
                    for i in 0..active {
                        let radial: f64 = (0..24).map(|j| gradient[j] * y[i][j]).sum();
                        assert!((dg[i] as f64 - radial).abs() < 2e-6);
                        let tangent = angular_gradient(units[i], 1., &y[i], &gradient, degree);
                        for (j, &expected) in tangent.iter().enumerate() {
                            let mut value = 0.;
                            for r in 0..active {
                                if r != i {
                                    let a = 3 - i - r;
                                    value += dc[a] as f64 * (units[r][j] - x[a] * units[i][j]);
                                }
                            }
                            assert!((value - weights[i] * expected).abs() < 2e-6);
                        }
                    }
                }
            }
        }
    }
}
