//! One complete site at a time. Cache edge derivatives only for the life
//! of the site. No global descriptor arrays or force communication phase.
use super::angular;
use super::parameters::{PairData, Prepared, inner};
use crate::force::{Accumulator, Kernel};
use crate::geometry::{add, dot, mul};
use crate::{Vec3, neighbors::Neighbors};

mod two_bonds;

#[derive(Default, Clone, Copy)]
struct Edge {
    owner: usize,
    delta: Vec3,
    unit: Vec3,
    inverse: f64,
    zbl_derivative: f64,
    radial: usize,
    angle: usize,
}

// Four independent neighbors per packet let the compiler vectorize the
// polynomial recurrence on any target. The pairwise moment sum uses the
// same width. Only active neighbors enter each of the two expansions.
const P: usize = 4;

#[derive(Default, Clone, Copy)]
struct Packet {
    // Radial distances are overwritten by energy derivatives on return.
    values: [f64; P],
    species: usize,
    used: usize,
}

#[derive(Default)]
struct Batches {
    groups: Vec<Packet>,
    current: Vec<usize>,
}
impl Batches {
    fn prepare(&mut self, species: usize, size: usize) {
        self.groups.clear();
        self.groups.reserve(size);
        // Packet zero stays full and contains only zero derivatives.
        // An edge outside this cutoff can always refer to slot zero.
        self.groups.push(Packet {
            used: P,
            ..Packet::default()
        });
        self.current.resize(species, 0);
    }
    fn clear(&mut self) {
        self.current.fill(0);
        self.groups.truncate(1);
    }
    fn insert(&mut self, species: usize, r: f64) -> usize {
        let p = &mut self.current[species];
        if self.groups[*p].used == P {
            *p = self.groups.len();
            self.groups.push(Packet {
                species,
                ..Packet::default()
            });
        }
        let dst = &mut self.groups[*p];
        let index = P * *p + dst.used;
        dst.values[dst.used] = r;
        dst.used += 1;
        index
    }
}

#[derive(Default)]
pub(crate) struct Scratch {
    // Short rows use direct radial partials and one [d/dr1, d/dr2,
    // d/dcos] triple for each angular descriptor.
    partials: Vec<[f64; 3]>,
    radial_partials: Vec<f64>,
    axial: [f64; 6],
    costs: Vec<u64>,
    centers: Vec<usize>,
    isolated_energy: f64,
    edges: Vec<Edge>,
    radial_derivative: Vec<[f64; P]>,
    radial: Batches,
    angles: Batches,
    terms: Vec<([f64; P], [f64; P])>,
    sums: Vec<[f64; P]>,
    basis: Vec<f64>,
    angular: Vec<f64>,
    angular_derivative: Vec<f64>,
    harmonics: Vec<f64>,
    moments: Vec<f64>,
    harmonic_adjoints: Vec<f64>,
    adjoints: Vec<f64>,
    q: Vec<f64>,
    gradient: Vec<f64>,
}

impl Scratch {
    #[inline]
    fn accumulate<const L: usize>(
        pair: &PairData,
        group: &Packet,
        sums: &mut [[f64; P]],
        deriv: &mut [[f64; P]],
    ) {
        let distance: [f64; L] = std::array::from_fn(|i| group.values[i]);
        pair.radial
            .terms(distance, group.used, deriv.len(), |k, y, dy| {
                for j in 0..L {
                    sums[k][j] += y[j];
                }
                // The reverse contraction reads exactly these lanes.
                deriv[k][..L].copy_from_slice(&dy);
            });
    }
    #[inline]
    fn propagate<const L: usize>(basis: &[f64], deriv: &[[f64; P]]) -> [f64; P] {
        let mut grad = [0.; P];
        for (&c, dr) in basis.iter().zip(deriv) {
            for j in 0..L {
                grad[j] += c * dr[j];
            }
        }
        grad
    }

    #[inline]
    fn angular_moments(&mut self, pairs: &[PairData], na: usize, nc: usize) {
        for j in 1..self.angles.groups.len() {
            let p = self.angles.groups[j];
            match p.used {
                1 => {
                    self.angular_group::<1>(pairs, na, nc, j, p);
                }
                2 => {
                    self.angular_group::<2>(pairs, na, nc, j, p);
                }
                _ => {
                    self.angular_group::<P>(pairs, na, nc, j, p);
                }
            }
        }
    }
    #[inline]
    fn angular_group<const L: usize>(
        &mut self,
        pairs: &[PairData],
        na: usize,
        nc: usize,
        j: usize,
        p: Packet,
    ) {
        let exp = &pairs[p.species].angular;
        let basis = &mut self.terms;
        let distances: [f64; L] = std::array::from_fn(|i| p.values[i]);
        exp.terms(distances, p.used, basis.len(), |k, y, dy| {
            basis[k].0[..L].copy_from_slice(&y);
            basis[k].1[..L].copy_from_slice(&dy);
        });
        let first = j * P * na;
        let g = &mut self.angular[first..first + P * na];
        let dg = &mut self.angular_derivative[first..first + P * na];
        let hfirst = j * P * nc;
        let ys = &self.harmonics[hfirst..hfirst + P * nc];
        let y: [&[f64]; P] = std::array::from_fn(|k| &ys[k * nc..(k + 1) * nc]);
        for n in 0..na {
            let mut value = [0.; P];
            let mut deriv = [0.; P];
            for (w, &(y, dy)) in exp.coefficients.chunks_exact(na).zip(basis.iter()) {
                for k in 0..L {
                    value[k] += w[n] * y[k];
                    deriv[k] += w[n] * dy[k];
                }
            }
            for k in 0..L {
                g[k * na + n] = value[k];
                dg[k * na + n] = deriv[k];
            }
            let moment = &mut self.moments[n * nc..(n + 1) * nc];
            // Accumulate only the live lanes of a short packet.
            // Update each moment once.
            let [v0, v1, v2, v3] = value;
            for (c, m) in moment.iter_mut().enumerate() {
                let mut pair = v0 * y[0][c];
                if L > 1 {
                    pair += v1 * y[1][c];
                }
                if L > 2 {
                    pair += v2 * y[2][c] + v3 * y[3][c];
                }
                *m += pair;
            }
        }
    }
    #[inline]
    fn radial_descriptors(&mut self, pairs: &[PairData], nr: usize, br: usize) {
        for (group, deriv) in self.radial.groups[1..]
            .iter()
            .zip(self.radial_derivative.chunks_exact_mut(br))
        {
            let p = group.species;
            let sums = &mut self.sums[p * br..(p + 1) * br];
            match group.used {
                1 => {
                    Self::accumulate::<1>(&pairs[p], group, sums, deriv);
                }
                2 => {
                    Self::accumulate::<2>(&pairs[p], group, sums, deriv);
                }
                _ => {
                    Self::accumulate::<P>(&pairs[p], group, sums, deriv);
                }
            }
        }
        for (x, a) in self.basis.iter_mut().zip(&self.sums) {
            *x = a.iter().sum();
        }
        // Sum the basis by species before multiplying by the channel
        // coefficients. This removes a dense transform from each edge.
        for (p, (pair, basis)) in pairs.iter().zip(self.basis.chunks_exact(br)).enumerate() {
            if self.radial.current[p] == 0 {
                continue;
            }
            for (row, &total) in pair.radial.coefficients.chunks_exact(nr).zip(basis) {
                for (q, &w) in self.q[..nr].iter_mut().zip(row) {
                    *q += w * total;
                }
            }
        }
    }
}

impl Kernel for Prepared<Hidden> {
    type Scratch = Scratch;

    fn stage_atoms(
        &mut self,
        system: &crate::System,
        types: &mut Vec<usize>,
    ) -> crate::Result<usize> {
        self.stage(system, types, Hidden::new)
    }

    fn restore_atoms(&mut self, types: &mut Vec<usize>, previous: usize) {
        self.rollback(types, previous);
    }

    const PREPARE: bool = true;
    fn work_costs(s: &Scratch) -> &[u64] {
        &s.costs
    }
    fn center_cost(&self) -> usize {
        self.site_weight()
    }
    fn prepare(&self, list: &Neighbors, rows: std::ops::Range<usize>, _skin: f64, s: &mut Scratch) {
        s.costs.resize(rows.len(), 0);
        let mut max = 0;
        // Empty rows stay isolated until the next build. Cache their
        // network output once and only visit the other centers on reuse.
        s.centers.clear();
        s.isolated_energy = 0.;
        for (r, i) in rows.enumerate() {
            let count = list.row(i).len();
            if count == 0 {
                let kind = self.types[i];
                s.isolated_energy += self.isolated_energies[kind];
                s.costs[r] = 1;
            } else {
                s.centers.push(i);
                max = max.max(count);
            }
        }
        if max == 0 {
            return;
        }
        if max <= s.edges.len() && s.radial.current.len() == self.networks.len() {
            return;
        }
        let d = self.dim;
        s.partials.resize(d.descriptors() - d.radial, [0.; 3]);
        s.axial = angular::axial_extras();
        s.radial_partials.resize(2 * d.radial, 0.);
        s.edges.resize(max, Edge::default());
        let n = self.networks.len();
        // Each species can leave one partial packet. Add the sentinel.
        let size = (max / P + n).min(max) + 1;
        s.radial_derivative.resize(size * d.radial_basis, [0.; P]);
        s.radial.prepare(n, size);
        s.angles.prepare(n, size);
        s.terms.resize(d.angular_basis, ([0.; P], [0.; P]));
        s.sums.resize(n * d.radial_basis, [0.; P]);
        s.basis.resize(n * d.radial_basis, 0.);
        s.angular.resize(size * P * d.angular, 0.);
        s.angular_derivative.resize(size * P * d.angular, 0.);
        s.harmonics.resize(size * P * d.components(), 0.);
        s.moments.resize(d.components() * d.angular, 0.);
        s.harmonic_adjoints.resize(d.components(), 0.);
        s.adjoints.resize(s.moments.len(), 0.);
        s.q.resize(d.descriptors(), 0.);
        // Full gradient strips avoid a separate short contraction.
        s.gradient
            .resize(d.descriptors().next_multiple_of(STRIP), 0.);
    }

    fn compute<const E: bool, const W: bool>(
        &self,
        list: &Neighbors,
        _positions: &[crate::Vec3],
        rows: std::ops::Range<usize>,
        scratch: &mut Scratch,
        out: &mut Accumulator,
    ) {
        let d = self.dim;
        // Approximate relative costs from worker traces. Charge the network
        // and invariant work once, then the active packets at this step.
        // Each stream has a sentinel. Only its successors do arithmetic.
        let center = (128 + d.angular * d.components() + d.descriptors() * d.hidden / 4) as u64;
        let radial = (80 + d.radial_basis * 4) as u64;
        let angular = (d.angular * (d.components() + d.angular_basis)) as u64;
        if E {
            out.energy += scratch.isolated_energy;
        }
        for k in 0..scratch.centers.len() {
            let i = scratch.centers[k];
            let r = i - rows.start;
            // A buffered row bounds the active set on every reuse step.
            // Keep the scaled contact calculation common to all row sizes.
            if list.row(i).len() <= 2 && !list.has_corrections() {
                self.site::<E, W, true>(list, i, scratch, out);
            } else {
                self.site::<E, W, false>(list, i, scratch, out);
            }
            scratch.costs[r] = center
                + (scratch.radial.groups.len() - 1) as u64 * radial
                + (scratch.angles.groups.len() - 1) as u64 * angular;
        }
    }
}

impl Prepared<Hidden> {
    fn site<const E: bool, const W: bool, const TWO_BONDS: bool>(
        &self,
        list: &Neighbors,
        i: usize,
        s: &mut Scratch,
        out: &mut Accumulator,
    ) {
        start_site!(forward);
        let d = self.dim;
        let (nr, na, nc) = (d.radial, d.angular, d.components());
        let br = d.radial_basis;
        let nt = self.networks.len();
        let base = self.types[i] * nt;
        let pairs = &self.pairs[base..base + nt];
        s.radial.clear();
        s.angles.clear();
        s.q[..nr].fill(0.);
        if !TWO_BONDS {
            s.sums.fill([0.; P]);
            s.moments.fill(0.);
        }
        let mut edges = 0;
        for &id in list.row(i) {
            let j = id as usize;
            let owner = list.owners[j];
            let t = self.types[owner];
            let pair = &pairs[t];
            let mut delta = list.delta(i, j);
            let (r, unit, inverse) = if list.has_corrections() {
                delta = list.corrected(i, id, delta);
                let geometry = super::contact_geometry(delta);
                if geometry.0 >= pair.radius {
                    continue;
                }
                geometry
            } else {
                let r2 = dot(delta, delta);
                if r2 >= pair.radius * pair.radius {
                    continue;
                }
                let r = r2.sqrt();
                let inverse = 1. / r;
                (r, mul(delta, inverse), inverse)
            };
            let (zbl, zbl_derivative) = pair
                .zbl
                .as_ref()
                .filter(|z| r < z.outer)
                .map_or((0., 0.), |z| z.half_pair(r));
            if E {
                out.energy += zbl;
            }
            let angle = if r < pair.angular.cutoff && nc > 0 {
                let a = s.angles.insert(t, r);
                if !TWO_BONDS {
                    angular::evaluate(unit, d.l_max, &mut s.harmonics[a * nc..(a + 1) * nc]);
                }
                a
            } else {
                0
            };
            let slot = if r < pair.radial.cutoff {
                s.radial.insert(t, r)
            } else {
                0
            };
            s.edges[edges] = Edge {
                owner,
                delta,
                unit,
                inverse,
                zbl_derivative,
                angle,
                radial: slot,
            };
            edges += 1;
        }
        #[cfg(feature = "profile")]
        {
            out.profile.packet_width = P;
            let radial = &s.radial.groups[1..];
            let angular = &s.angles.groups[1..];
            out.profile.packets += radial.len();
            out.profile.angular_packets += angular.len();
            out.profile.direct_centers += usize::from(TWO_BONDS);
            for p in radial {
                out.profile.radial_lanes += p.used;
                out.profile.radial_slots += if TWO_BONDS || p.used <= 2 { p.used } else { P };
            }
            for p in angular {
                out.profile.angular_lanes += p.used;
                out.profile.angular_slots += if TWO_BONDS || p.used <= 2 { p.used } else { P };
            }
        }
        start_site!(moments);
        if TWO_BONDS {
            s.project_bonds(pairs, edges, d);
        } else {
            s.angular_moments(pairs, na, nc);
        }
        if list.has_corrections() {
            // With a single angular neighbor the invariants have no
            // orientation dependence. Suppress roundoff amplified by 1/r.
            let groups = &s.angles.groups;
            let single = groups.len() == 2 && groups[1].used == 1;
            let scale = if single { 0. } else { super::CONTACT_SCALE };
            for x in &mut s.angular[P * na..groups.len() * P * na] {
                *x *= scale;
            }
        }
        charge_site!(out.profile.moments, moments);
        if !TWO_BONDS {
            s.radial_descriptors(pairs, nr, br);
        }
        charge_site!(out.profile.forward, forward);
        start_site!(invariants);
        if TWO_BONDS {
            s.bond_invariants(edges, d);
        } else {
            angular::invariants::<false>(d, &s.moments, &mut s.adjoints, &mut s.q);
        }
        charge_site!(out.profile.invariants, invariants);
        #[cfg(feature = "profile")]
        {
            out.profile.batches += 1;
        }
        start_site!(network);
        let energy = self.networks[self.types[i]].evaluate::<E>(&s.q, &mut s.gradient);
        if E {
            out.energy += energy;
        }
        charge_site!(out.profile.network, network);
        start_site!(invariants);
        let bond_forces = if TWO_BONDS {
            s.bond_gradient(edges, d)
        } else {
            angular::invariants::<true>(
                d,
                &s.moments,
                &mut s.adjoints,
                &mut s.gradient[..s.q.len()],
            );
            [(0., [0.; 3]); 2]
        };
        charge_site!(out.profile.invariants, invariants);
        start_site!(backward);

        if !TWO_BONDS {
            // Reuse the basis buffer for the transpose operation.
            for (p, (pair, basis)) in pairs.iter().zip(s.basis.chunks_exact_mut(br)).enumerate() {
                if s.radial.current[p] == 0 {
                    continue;
                }
                for (row, slot) in pair.radial.coefficients.chunks_exact(nr).zip(basis) {
                    *slot = inner(row, &s.gradient[..nr]);
                }
            }
            for (group, deriv) in s.radial.groups[1..]
                .iter_mut()
                .zip(s.radial_derivative.chunks_exact(br))
            {
                let p = group.species;
                match group.used {
                    1 => {
                        group.values =
                            Scratch::propagate::<1>(&s.basis[p * br..(p + 1) * br], deriv);
                    }
                    2 => {
                        group.values =
                            Scratch::propagate::<2>(&s.basis[p * br..(p + 1) * br], deriv);
                    }
                    _ => {
                        group.values =
                            Scratch::propagate::<P>(&s.basis[p * br..(p + 1) * br], deriv);
                    }
                }
            }
        }
        let mut center = [0.; 3];
        for (index, edge) in s.edges[..edges].iter().enumerate() {
            let mut radial = edge.zbl_derivative
                + if TWO_BONDS {
                    if edge.radial != 0 {
                        inner(
                            &s.radial_partials[index * nr..(index + 1) * nr],
                            &s.gradient[..nr],
                        )
                    } else {
                        0.
                    }
                } else {
                    s.radial.groups[edge.radial / P].values[edge.radial % P]
                };
            let mut tangent = [0.; 3];
            if TWO_BONDS {
                radial += bond_forces[index].0;
                tangent = bond_forces[index].1;
            } else if edge.angle != 0 {
                let a = edge.angle;
                let y = &s.harmonics[a * nc..(a + 1) * nc];
                const WIDTH: usize = 8;
                let g = &s.angular[a * na..(a + 1) * na];
                let dg = &s.angular_derivative[a * na..(a + 1) * na];
                let (tiles, tail) = y.as_chunks::<WIDTH>();
                for (i, spherical) in tiles.iter().enumerate() {
                    let (r, t) = contract(spherical, g, dg, &s.adjoints[i * WIDTH..], nc);
                    radial += r;
                    s.harmonic_adjoints[i * WIDTH..(i + 1) * WIDTH].copy_from_slice(&t);
                }
                for (i, h) in tail.iter().enumerate() {
                    let (r, t) = contract(&[*h], g, dg, &s.adjoints[tiles.len() * WIDTH + i..], nc);
                    radial += r;
                    s.harmonic_adjoints[tiles.len() * WIDTH + i] = t[0];
                }
                tangent = angular::angular_gradient(
                    edge.unit,
                    edge.inverse,
                    y,
                    &s.harmonic_adjoints,
                    d.l_max,
                );
            }
            let g = add(mul(edge.unit, radial), tangent);
            center = add(center, g);
            out.neighbor::<W>(edge.owner, edge.delta, g);
        }
        out.force[i] = add(out.force[i], center);
        charge_site!(out.profile.backward, backward);
    }
}

// Interleave the same descriptor weight from a tile of hidden neurons.
// The contiguous inner dimension lets the compiler vectorize across
// neurons. Zero padding on the last tile adds no energy or derivative.
const TILE: usize = 10;
const STRIP: usize = 8;
pub(crate) struct Hidden {
    weights: Vec<[f64; TILE]>,
    // Also store strips transposed. The adjoint then has STRIP
    // independent sums with contiguous coefficients, in neuron order.
    // Pad the last strip with zero weights and ignore those outputs.
    reverse: Vec<[[f64; STRIP]; TILE]>,
    bias: Vec<[f64; TILE]>,
    readout: Vec<[f64; TILE]>,
    offset: f64,
}
impl Prepared {
    pub(crate) fn portable(self) -> Prepared<Hidden> {
        self.pack(Hidden::new)
    }
}
impl Hidden {
    fn new(net: super::parameters::Network) -> Self {
        let n = net.bias.len();
        let dim = net.weights.len() / n;
        let mut weights: Vec<[f64; TILE]> = Vec::with_capacity(n.div_ceil(TILE) * dim);
        let mut bias = Vec::new();
        let mut readout = Vec::new();
        for start in (0..n).step_by(TILE) {
            for j in 0..dim {
                weights.push(std::array::from_fn(|i| {
                    net.weights
                        .get((start + i) * dim + j)
                        .copied()
                        .unwrap_or_default()
                }));
            }
            bias.push(std::array::from_fn(|i| {
                net.bias.get(start + i).copied().unwrap_or_default()
            }));
            readout.push(std::array::from_fn(|i| {
                net.readout.get(start + i).copied().unwrap_or_default()
            }));
        }
        let mut reverse = Vec::with_capacity(bias.len() * dim.div_ceil(STRIP));
        for block in weights.chunks_exact(dim) {
            for group in block.chunks(STRIP) {
                reverse.push(std::array::from_fn(|k| {
                    std::array::from_fn(|i| group.get(i).map_or(0., |row| row[k]))
                }));
            }
        }
        Self {
            reverse,
            weights,
            bias,
            readout,
            offset: net.offset,
        }
    }

    fn evaluate<const E: bool>(&self, q: &[f64], gradient: &mut [f64]) -> f64 {
        let mut energy = -self.offset;
        debug_assert_eq!(gradient.len(), q.len().next_multiple_of(STRIP));
        let gradient = gradient.as_chunks_mut::<STRIP>().0;
        gradient.fill([0.; STRIP]);
        let mut back = self.reverse.as_slice();
        for ((block, bias), readout) in self
            .weights
            .chunks_exact(q.len())
            .zip(&self.bias)
            .zip(&self.readout)
        {
            let mut u = [0.; TILE];
            for (w, &x) in block.iter().zip(q) {
                for k in 0..TILE {
                    u[k] += w[k] * x;
                }
            }
            let y: [f64; TILE] = std::array::from_fn(|k| crate::math::tanh(u[k] - bias[k]));
            let mut factors = [0.; TILE];
            for (k, y) in y.into_iter().enumerate() {
                if E {
                    energy += readout[k] * y;
                }
                factors[k] = readout[k] * (1. - y * y);
            }
            let (tiles, rest) = back.split_at(gradient.len());
            back = rest;
            for (out, w) in gradient.iter_mut().zip(tiles) {
                for (row, &factor) in w.iter().zip(&factors) {
                    for (g, &x) in out.iter_mut().zip(row) {
                        *g += x * factor;
                    }
                }
            }
        }
        energy
    }
}

// Contract all channels onto a short tile of harmonic components
// before projecting the adjoints onto radial and Cartesian directions.
#[inline]
fn contract<const N: usize>(
    y: &[f64; N],
    g: &[f64],
    dg: &[f64],
    a: &[f64],
    stride: usize,
) -> (f64, [f64; N]) {
    let mut dr = [0.; N];
    let mut du = [0.; N];
    for ((&v, &dv), row) in g.iter().zip(dg).zip(a.chunks(stride)) {
        let w = &row[..N];
        for i in 0..N {
            dr[i] += w[i] * dv;
            du[i] += w[i] * v;
        }
    }
    let mut radial = 0.;
    for i in 0..N {
        radial += y[i] * dr[i];
    }
    (radial, du)
}

#[test]
fn packed_network_preserves_each_scalar_contraction() {
    use crate::{nep::parameters::Network, random::Stream};
    let mut random = Stream::new(2078, 151);
    let mut values = |n| (0..n).map(|_| 0.2 * random.normal()).collect::<Vec<_>>();
    // Include single short strips, an incomplete strip after a full
    // one and every possible number of padded neurons.
    let tails = (1..=2 * STRIP + 1).flat_map(|d| (1..=2 * TILE + 1).map(move |n| (d, n)));
    for (dim, hidden) in tails.chain([(480, 19), (61, 1024)]) {
        let q = values(dim);
        let net = Network {
            weights: values(dim * hidden),
            bias: values(hidden),
            readout: values(hidden),
            offset: 0.17,
        };
        let mut energy = -net.offset;
        let mut gradient = vec![0.; dim];
        for (i, row) in net.weights.chunks_exact(dim).enumerate() {
            let sum = row.iter().zip(&q).fold(0., |s, (w, x)| s + w * x);
            let y = crate::math::tanh(sum - net.bias[i]);
            energy += net.readout[i] * y;
            let factor = net.readout[i] * (1. - y * y);
            for (g, &w) in gradient.iter_mut().zip(row) {
                *g += w * factor;
            }
        }
        gradient.resize(dim.next_multiple_of(STRIP), 0.);
        let packed = Hidden::new(net);
        let mut got = vec![f64::NAN; gradient.len()];
        assert_eq!(packed.evaluate::<true>(&q, &mut got), energy);
        assert_eq!(got, gradient);
        got.fill(f64::NAN);
        packed.evaluate::<false>(&q, &mut got);
        assert_eq!(got, gradient);
    }
}
