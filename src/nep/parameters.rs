//! Translate species and repack only the parts of a fit that can be used
//! in this system. The file's coefficient order is n,k,center,neighbor.
use super::{Dimensions, Nep4, model::Model};
use crate::{
    Error, Result, System, atomic_number,
    neighbors::{PairOrder, Range},
};
use std::f64::consts::PI;

pub(crate) struct Prepared<N = Network> {
    fit: Nep4,
    // Packed index -> file index, in order of first use. Removing the
    // last atom of a kind leaves its packed parameters ready for reuse.
    elements: Vec<usize>,
    pub(super) dim: Dimensions,
    pub(super) types: Vec<usize>,
    pub(super) networks: Vec<N>,
    pub(super) isolated_energies: Vec<f64>,
    pub(super) pairs: Vec<PairData>,
    pub(super) max_radius: f64,
}

pub(crate) struct Network {
    pub weights: Vec<f64>,
    pub bias: Vec<f64>,
    pub readout: Vec<f64>,
    pub offset: f64,
}

pub(super) struct PairData {
    pub radial: Expansion,
    pub angular: Expansion,
    pub zbl: Option<Repulsion>,
    pub radius: f64,
}

pub(super) struct Expansion {
    pub cutoff: f64,
    pub inverse: f64,
    pub channels: usize,
    /// Coefficients in basis-major order for a single ordered species pair.
    pub coefficients: Vec<f64>,
}

pub(super) struct Repulsion {
    inner: f64,
    pub(super) outer: f64,
    coulomb: f64,
    screening: f64,
}

// Keep the dense order used by the hot kernels. Move handles to the
// existing packed arrays, never reconstruct weights for old pairs.
pub(super) fn expand_square<T>(
    table: &mut Vec<T>,
    old: usize,
    new: usize,
    mut extra: impl FnMut(usize) -> T,
) {
    if old == new {
        return;
    }
    let mut previous = std::mem::take(table).into_iter();
    table.reserve(new * new);
    for i in 0..new {
        for j in 0..new {
            table.push(if i < old && j < old {
                previous.next().unwrap()
            } else {
                extra(i * new + j)
            });
        }
    }
}

pub(super) fn truncate_square<T>(table: &mut Vec<T>, width: usize, keep: usize) {
    if width == keep {
        return;
    }
    table.truncate(width * keep);
    let mut index = 0;
    table.retain(|_| {
        let column = index % width;
        index += 1;
        column < keep
    });
}

impl Prepared {
    pub(crate) fn new(model: &Nep4, s: &System) -> Result<Self> {
        let mut prepared = Self {
            dim: model.dimensions(),
            fit: model.clone(),
            elements: Vec::new(),
            types: Vec::new(),
            networks: Vec::new(),
            isolated_energies: Vec::new(),
            pairs: Vec::new(),
            max_radius: 0.,
        };
        prepared.stage(s, &mut Vec::new(), std::convert::identity)?;
        Ok(prepared)
    }
}
impl<N> Prepared<N> {
    // All fallible preparation precedes the swap. Failed trials can put
    // back the previous types and remove the appended rows and columns.
    pub(super) fn stage(
        &mut self,
        s: &System,
        types: &mut Vec<usize>,
        pack: fn(Network) -> N,
    ) -> Result<usize> {
        let fit = &self.fit.0;
        let old = self.elements.len();
        let mut elements = self.elements.clone();
        types.clear();
        types.reserve(s.species.len());
        for symbol in &s.species {
            let index = if let Some(t) = elements.iter().position(|&id| &fit.species[id] == symbol)
            {
                t
            } else {
                let t = fit
                    .species
                    .iter()
                    .position(|name| name == symbol)
                    .ok_or_else(|| Error(format!("element {symbol:?} missing in NEP4 model")))?;
                elements.push(t);
                elements.len() - 1
            };
            types.push(index);
        }
        let new = elements.len();
        if new > old {
            let networks = elements[old..]
                .iter()
                .map(|&id| Network::new(fit, id))
                .collect::<Result<Vec<_>>>()?;
            let mut pairs = Vec::with_capacity(new * new - old * old);
            let mut radius = self.max_radius;
            for (i, &a) in elements.iter().enumerate() {
                for &b in &elements[if i < old { old } else { 0 }..] {
                    let mut pair = PairData::new(fit, a, b);
                    pair.radial.fold()?;
                    pair.angular.fold()?;
                    radius = radius.max(pair.radius);
                    pairs.push(pair);
                }
            }
            self.max_radius = radius;
            self.elements = elements;
            self.isolated_energies
                .extend(networks.iter().map(Network::isolated_energy));
            self.networks.extend(networks.into_iter().map(pack));
            let mut pairs = pairs.into_iter();
            expand_square(&mut self.pairs, old, new, |_| pairs.next().unwrap());
        }
        std::mem::swap(&mut self.types, types);
        Ok(old)
    }

    pub(super) fn rollback(&mut self, types: &mut Vec<usize>, old: usize) {
        std::mem::swap(&mut self.types, types);
        if old < self.elements.len() {
            truncate_square(&mut self.pairs, self.elements.len(), old);
            self.elements.truncate(old);
            self.networks.truncate(old);
            self.isolated_energies.truncate(old);
            self.max_radius = self.pairs.iter().map(|p| p.radius).fold(0., f64::max);
        }
    }

    // Before we have packet counts, use the dense layer. Roughly
    // 128 input-to-hidden connections cost as much as one neighbor.
    // This affects the partition only, never descriptor evaluation.
    pub(super) fn site_weight(&self) -> usize {
        let d = self.dim;
        4 + d.descriptors() * d.hidden / 128
    }
    pub(super) fn pack<M>(self, f: impl FnMut(N) -> M) -> Prepared<M> {
        Prepared {
            fit: self.fit,
            elements: self.elements,
            dim: self.dim,
            types: self.types,
            isolated_energies: self.isolated_energies,
            networks: self.networks.into_iter().map(f).collect(),
            pairs: self.pairs,
            max_radius: self.max_radius,
        }
    }
    #[inline]
    pub(super) fn pair(&self, i: usize, j: usize) -> &PairData {
        &self.pairs[self.types[i] * self.networks.len() + self.types[j]]
    }
}

impl<N: Sync> Range for Prepared<N> {
    const ORDER: PairOrder = PairOrder::Directed;
    fn minimum(&self) -> f64 {
        self.pairs
            .iter()
            .map(|p| p.radius)
            .fold(f64::INFINITY, f64::min)
    }
    fn maximum(&self) -> f64 {
        self.max_radius
    }
    #[inline]
    fn cutoff(&self, i: usize, j: usize) -> f64 {
        self.pair(i, j).radius
    }
}

// Independent partial sums let portable compilers use register SIMD
// without relaxing floating-point semantics for the rest of the code.
#[inline]
pub(super) fn inner(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let (a, t) = a.as_chunks::<8>();
    let (b, u) = b.as_chunks::<8>();
    let mut parts = [0.; 8];
    for (x, y) in a.iter().zip(b) {
        for j in 0..8 {
            parts[j] += x[j] * y[j];
        }
    }
    let mut total = (parts[0] + parts[4])
        + (parts[1] + parts[5])
        + (parts[2] + parts[6])
        + (parts[3] + parts[7]);
    for (&x, &y) in t.iter().zip(u) {
        total += x * y;
    }
    total
}

impl Network {
    // At a site without neighbors all descriptors vanish. There is
    // no force or virial but the hidden biases still contribute to U.
    fn isolated_energy(&self) -> f64 {
        self.bias
            .iter()
            .zip(&self.readout)
            .fold(-self.offset, |u, (&b, &v)| u + v * crate::math::tanh(-b))
    }

    fn new(model: &Model, t: usize) -> Result<Self> {
        let d = model.dim;
        let n = d.descriptors();
        let size = d.hidden * (n + 2);
        let params = &model.weights[t * size..(t + 1) * size];
        let scales = &model.weights[model.weights.len() - n..];
        // Fold descriptor normalization into the affine layer. This also
        // puts the reverse derivative in the original descriptor units.
        let mut weights = Vec::with_capacity(n * d.hidden);
        for (&w, &scale) in params[..n * d.hidden].iter().zip(scales.iter().cycle()) {
            let scaled = w * scale;
            if !scaled.is_finite() || (scaled == 0. && w != 0. && scale != 0.) {
                return Err(Error(format!(
                    "scaled NEP4 weight for {} is not representable",
                    model.species[t]
                )));
            }
            weights.push(scaled);
        }
        let bias = params[n * d.hidden..(n + 1) * d.hidden].to_vec();
        let readout = params[(n + 1) * d.hidden..].to_vec();
        Ok(Self {
            weights,
            bias,
            readout,
            offset: model.weights[size * model.species.len()],
        })
    }
}

impl PairData {
    fn new(m: &Model, i: usize, j: usize) -> Self {
        let nt = m.species.len();
        let d = m.dim;
        let start = nt * d.hidden * (d.descriptors() + 2) + 1;
        let expansion = |kind: usize, offset: usize, channels: usize, basis: usize| {
            let cutoff = 0.5 * (m.cutoffs[i][kind] + m.cutoffs[j][kind]);
            let mut coefficients = Vec::with_capacity(basis * channels);
            for k in 0..basis {
                for n in 0..channels {
                    coefficients
                        .push(m.weights[start + ((offset + n * basis + k) * nt + i) * nt + j]);
                }
            }
            Expansion {
                cutoff,
                inverse: 1. / cutoff,
                channels,
                coefficients,
            }
        };
        let radial = expansion(0, 0, d.radial, d.radial_basis);
        let angular = expansion(1, d.radial * d.radial_basis, d.angular, d.angular_basis);
        let zbl = m.zbl.map(|[inner, outer]| {
            let zi = atomic_number(&m.species[i]).unwrap() as f64;
            let zj = atomic_number(&m.species[j]).unwrap() as f64;
            Repulsion {
                inner,
                outer,
                coulomb: 14.399645 * zi * zj,
                screening: 2.134563 * (zi.powf(0.23) + zj.powf(0.23)),
            }
        });
        let radius = radial
            .cutoff
            .max(angular.cutoff)
            .max(zbl.as_ref().map_or(0., |z| z.outer));
        Self {
            radial,
            angular,
            zbl,
            radius,
        }
    }
}
impl Repulsion {
    /// Half the pair energy and its derivative for a bond inside the
    /// switching radius. Both kernel loops filter on the outer radius.
    // Keep the scalar exponentials and switching function out of each
    // packed force loop, including models that never visit a ZBL lane.
    #[inline(never)]
    pub fn half_pair(&self, r: f64) -> (f64, f64) {
        debug_assert!(r < self.outer);
        let mut phi = 0.;
        let mut derivative = 0.;
        let x = r * self.screening;
        for (a, b) in [
            (0.18175, 3.1998),
            (0.50986, 0.94229),
            (0.28022, 0.4029),
            (0.02817, 0.20162),
        ] {
            let term = a * (-b * x).exp();
            phi += term;
            derivative -= b * term;
        }
        let scale = 0.5 * self.coulomb / r;
        let u = scale * phi;
        let du = scale * derivative * self.screening - u / r;
        if r <= self.inner {
            return (u, du);
        }
        let freq = PI / (self.outer - self.inner);
        let (sin, cos) = ((r - self.inner) * freq).sin_cos();
        let cutoff = 0.5 * (cos + 1.);
        (cutoff * u, cutoff * du - 0.5 * freq * sin * u)
    }
}

impl Expansion {
    /// Move the constant in (T_k + 1)/2 into the T_0 coefficient so the
    /// basis can use one recurrence for f_c T_k and its derivative.
    fn fold(&mut self) -> Result<()> {
        let (first, rest) = self.coefficients.split_at_mut(self.channels);
        for c in rest.iter_mut() {
            let half = *c * 0.5;
            if half * 2. != *c {
                return Err(Error(
                    "underflow normalizing a NEP4 basis coefficient".into(),
                ));
            }
            *c = half;
        }
        // The fit can have alternating signs and widely separated scales.
        // Do this small reduction once, with a single final rounding.
        for (i, c) in first.iter_mut().enumerate() {
            let terms = rest.chunks_exact(self.channels).map(|row| row[i]);
            *c = crate::exact::sum(std::iter::once(*c).chain(terms));
            if !c.is_finite() {
                return Err(Error(
                    "overflow normalizing a NEP4 basis coefficient".into(),
                ));
            }
        }
        Ok(())
    }

    /// Differentiate the cutoff Chebyshev recurrence alongside its value.
    #[inline]
    pub fn terms<const P: usize>(
        &self,
        distances: [f64; P],
        width: usize,
        count: usize,
        mut term: impl FnMut(usize, [f64; P], [f64; P]),
    ) {
        let inv = self.inverse;
        let mut x = [0.; P];
        let mut dx = [0.; P];
        let mut prev = [0.; P];
        let mut dprev = [0.; P];
        for j in 0..P {
            let t = distances[j] * inv;
            let (f, df) = crate::math::cutoff(t);
            prev[j] = f;
            dprev[j] = df * inv;
            x[j] = 2. * (t - 1.) * (t - 1.) - 1.;
            dx[j] = 4. * (t - 1.) * inv;
        }
        prev[width..].fill(0.);
        dprev[width..].fill(0.);
        term(0, prev, dprev);
        let mut cur = [0.; P];
        let mut dcur = [0.; P];
        for j in 0..P {
            cur[j] = prev[j] * x[j];
            dcur[j] = prev[j] * dx[j] + dprev[j] * x[j];
            x[j] *= 2.;
            dx[j] *= 2.;
        }
        for k in 1..count {
            term(k, cur, dcur);
            for j in 0..P {
                (dprev[j], dcur[j]) = (dcur[j], dx[j] * cur[j] + x[j] * dcur[j] - dprev[j]);
                (prev[j], cur[j]) = (cur[j], x[j] * cur[j] - prev[j]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nep::model::MAX_BASIS;

    fn expansion(coefficients: Vec<f64>) -> Expansion {
        Expansion {
            cutoff: 4.,
            inverse: 0.25,
            channels: 1,
            coefficients,
        }
    }

    #[test]
    fn normalize_expansion_extremes() {
        let mut e = expansion(vec![1., 1e99, -1e99]);
        e.fold().unwrap();
        assert_eq!(e.coefficients, [1., 5e98, -5e98]);
        assert!(expansion(vec![0., f64::from_bits(1)]).fold().is_err());
        assert!(expansion(vec![f64::MAX; 2]).fold().is_err());
    }

    #[test]
    fn full_basis_against_trigonometric_definition() {
        // T_k(cos(theta)) = cos(k theta). The force path differentiates
        // the recurrence, so the sin(k theta) expression is independent.
        for k in 0..MAX_BASIS {
            let mut original = vec![0.; MAX_BASIS];
            original[k] = 1.;
            let mut e = expansion(original);
            e.fold().unwrap();
            for index in 1..512 {
                let t = index as f64 / 512.;
                let (s, c) = (PI * t).sin_cos();
                let fc = (c + 1.) / 2.;
                let df = -PI * s * e.inverse / 2.;
                let theta = (2. * (t - 1.).powi(2) - 1.).acos();
                let (sin, cos) = (theta * k as f64).sin_cos();
                let xprime = 4. * (t - 1.) * e.inverse;
                let value = 0.5 * (cos + 1.) * fc;
                let deriv = 0.5 * ((cos + 1.) * df + k as f64 * sin * xprime * fc / theta.sin());
                let (mut y, mut dy) = ([0.], [0.]);
                e.terms([t * e.cutoff; 4], 3, MAX_BASIS, |j, v, d| {
                    y[0] += e.coefficients[j] * v[0];
                    dy[0] += e.coefficients[j] * d[0];
                    assert_eq!((v[3], d[3]), (0., 0.));
                });
                assert!(
                    (y[0] - value).abs() < 2e-13,
                    "k={k} t={t} y={} expected={value}",
                    y[0]
                );
                assert!(
                    (dy[0] - deriv).abs() < 3e-11,
                    "k={k} t={t} dy={} expected={deriv}",
                    dy[0]
                );
            }
        }
    }
}
