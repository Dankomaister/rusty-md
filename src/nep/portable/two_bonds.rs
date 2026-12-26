//! Closed forms for a site with at most two buffered neighbors.
//!
//! Contracting all but one factor of a rotationally invariant product
//! along a common axis leaves a zonal harmonic in the last direction.
//! Relative to its on-axis value the result is P_l(c), with c = u · v.
//! For projections x and y, the addition theorem thus gives a power
//! proportional to x² + y² + 2xy P_l(c). The 1111 term squares this
//! expression for l = 1. Expanding a cubic with degrees i, j and k
//! and collecting the mixed terms gives
//! (x+y) [x²+y²+xy(P_i(c)+P_j(c)+P_k(c)−1)].
//! A missing angular neighbor uses the permanent zero slot.

use super::{P, PairData, Scratch, Vec3, add, dot, mul};
use crate::nep::{Dimensions, model::MAX_L, parameters::Expansion};

impl Scratch {
    // For at most two bonds it can be cheaper to form the radial channels
    // and their derivatives directly. Reuse this projection for angular weights.
    fn project(exp: &Expansion, r: f64, orders: usize, q: &mut [f64], dr: &mut [f64]) {
        let mut weights = exp.coefficients.chunks_exact(q.len());
        dr.fill(0.);
        exp.terms([r], 1, orders, |_, [y], [dy]| {
            for ((x, dx), &w) in q.iter_mut().zip(dr.iter_mut()).zip(weights.next().unwrap()) {
                *x += y * w;
                *dx += dy * w;
            }
        });
    }

    pub(super) fn project_bonds(&mut self, pairs: &[PairData], edges: usize, d: Dimensions) {
        let (nr, na) = (d.radial, d.angular);
        for (i, e) in self.edges[..edges].iter().enumerate() {
            if e.angle != 0 {
                let p = &self.angles.groups[e.angle / P];
                let r = p.values[e.angle % P];
                let first = e.angle * na;
                let g = &mut self.angular[first..first + na];
                g.fill(0.);
                Self::project(
                    &pairs[p.species].angular,
                    r,
                    d.angular_basis,
                    g,
                    &mut self.angular_derivative[first..first + na],
                );
            }
            if e.radial != 0 {
                let p = &self.radial.groups[e.radial / P];
                let r = p.values[e.radial % P];
                Self::project(
                    &pairs[p.species].radial,
                    r,
                    d.radial_basis,
                    &mut self.q[..nr],
                    &mut self.radial_partials[i * nr..(i + 1) * nr],
                );
            }
        }
    }

    // Use z = 1 - |cos(theta)|, computed from the shorter vector sum
    // or difference. This preserves first-order angular sensitivity
    // and tiny, nonnegative powers through cancellation on a straight line.
    fn separation(a: Vec3, b: Vec3) -> (f64, f64, Vec3) {
        let s = if dot(a, b) < 0. { -1. } else { 1. };
        let delta = crate::geometry::sub(b, mul(a, s));
        (s, 0.5 * dot(delta, delta), delta)
    }

    pub(super) fn bond_invariants(&mut self, edges: usize, d: Dimensions) {
        let na = d.angular;
        if self.angles.groups.len() == 1 {
            self.q[d.radial..].fill(0.);
            return;
        }
        let edge = |i: usize| self.edges[..edges].get(i).copied().unwrap_or_default();
        let a = edge(0);
        let b = edge(1);
        let values = |slot: usize| &self.angular[slot * na..(slot + 1) * na];
        let (x, y) = (values(a.angle), values(b.angle));
        let derivative = |slot: usize| &self.angular_derivative[slot * na..(slot + 1) * na];
        let (dx, dy) = (derivative(a.angle), derivative(b.angle));
        let mut slots = self.q[d.radial..]
            .chunks_exact_mut(na)
            .zip(self.partials.chunks_exact_mut(na));
        // Every power is (x+sign*y)^2 + m*x*y. Cubic invariants have
        // the additional factor x+y and 1111 squares the first power.
        let mut put = |degree: usize, norm: f64, sign: f64, m: f64, dm: f64| {
            let (col, ds) = slots.next().unwrap();
            for i in 0..na {
                let (x, y) = (x[i], y[i]);
                let xy = x * y;
                let t = x + sign * y;
                let v = t * t + xy * m;
                let k = match degree {
                    3 => x + y,
                    4 => v,
                    _ => 1.,
                };
                let center = if degree == 3 { v } else { 0. };
                col[i] = norm * k * v;
                let factor = if degree == 4 { k * 2. } else { k };
                ds[i] = [
                    norm * (center + factor * (2. * t + m * y)) * dx[i],
                    norm * (center + factor * (2. * t * sign + m * x)) * dy[i],
                    norm * factor * xy * dm,
                ];
            }
        };
        let (s, z, _) = Self::separation(a.unit, b.unit);
        let mut diff = [0.; MAX_L + 1];
        let mut grad = [0.; MAX_L + 1];
        let mut signs = [1.; MAX_L + 1];
        let mut correction = [0.; MAX_L + 1];
        let mut slope = [0.; MAX_L + 1];
        for l in 1..=d.l_max {
            // Difference 1-P_l(1-z) and derivative P'_l(1-z).
            let k = (2 * l - 1) as f64;
            signs[l] = s * signs[l - 1];
            if l == 1 {
                diff[l] = z;
                grad[l] = 1.;
            } else {
                diff[l] =
                    (k * (z + (1. - z) * diff[l - 1]) - (l - 1) as f64 * diff[l - 2]) / l as f64;
                grad[l] = k * (1. - diff[l - 1]) + grad[l - 2];
            }
            correction[l] = -signs[l] * diff[l];
            slope[l] = signs[l - 1] * grad[l];
            put(
                2,
                (2 * l + 1) as f64 / (4. * std::f64::consts::PI),
                signs[l],
                2. * correction[l],
                2. * slope[l],
            );
        }
        for (i, [u, v, w]) in [
            [2, 2, 2],
            [1, 1, 1],
            [1, 1, 2],
            [1, 2, 3],
            [2, 3, 3],
            [1, 3, 4],
        ]
        .into_iter()
        .enumerate()
        {
            if d.extra[i] {
                if i == 1 {
                    put(4, self.axial[i], s, 2. * correction[1], 2. * slope[1]);
                } else {
                    // At c = ±1 an even total degree gives zero or two
                    // negative signs. Their sum minus one is ±2. Put this
                    // constant into the square and sum only the corrections.
                    let sign = if signs[u] + signs[v] + signs[w] > 0. {
                        1.
                    } else {
                        -1.
                    };
                    put(
                        3,
                        self.axial[i],
                        sign,
                        correction[u] + correction[v] + correction[w],
                        slope[u] + slope[v] + slope[w],
                    );
                }
            }
        }
    }

    pub(super) fn bond_gradient(&self, edges: usize, d: Dimensions) -> [(f64, Vec3); 2] {
        let mut out = [(0., [0.; 3]); 2];
        if self.angles.groups.len() == 1 {
            return out;
        }
        let mut cosine = 0.;
        for (&q, [dx, dy, dc]) in self.gradient[d.radial..d.descriptors()]
            .iter()
            .zip(&self.partials)
        {
            out[0].0 += dx * q;
            out[1].0 += dy * q;
            cosine += dc * q;
        }
        if edges == 2 {
            let [a, b] = [self.edges[0], self.edges[1]];
            let (s, z, diff) = Self::separation(a.unit, b.unit);
            // Project dc/du and dc/dv onto the two tangent planes,
            // using the same stable difference as the forward pass.
            out[0].1 = mul(add(diff, mul(a.unit, s * z)), cosine * a.inverse);
            out[1].1 = mul(
                crate::geometry::sub(mul(b.unit, z), diff),
                s * cosine * b.inverse,
            );
        }
        out
    }
}

#[cfg(test)]
mod tests;
