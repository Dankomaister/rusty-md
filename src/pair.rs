//! Unshifted pair laws. A law returns (U, (1/r) dU/dr) inside its cutoff.
use crate::force::{Accumulator, Kernel};
use crate::geometry::{add, dot, mul};
use crate::neighbors::{Neighbors, PairImages, PairOrder, PairView, Range};
use crate::{Result, Vec3, invalid, positive};

pub(crate) trait Law: Send + Sync + 'static {
    /// Relative work per interaction in units of an LJ evaluation.
    const COST: f64;
    /// On sparse lists dispatch and transferring force cache lines
    /// can cost more than evaluating the packets on one worker.
    fn few_edges(atoms: usize, entries: usize) -> bool {
        entries as f64 * Self::COST <= (atoms / 4) as f64
    }

    fn cutoff(&self) -> f64;
    fn zero_strength(&self) -> bool;
    /// Return U and dU/dr without forming either r² or (dU/dr)/r.
    fn radial<const E: bool>(&self, r: f64) -> (f64, f64);
    #[cold]
    fn exceptional<const E: bool>(&self, d: Vec3) -> (f64, Vec3) {
        let d2 = dot(d, d);
        if d2.is_normal() {
            let (u, g) = self.value::<E>(d2);
            if g.is_finite() {
                return (u, mul(d, g));
            }
        }
        let (r, unit) = crate::geometry::direction(d);
        let (u, g) = self.radial::<E>(r);
        (u, mul(unit, g))
    }
    fn value<const E: bool>(&self, d2: f64) -> (f64, f64);
}

pub(crate) struct Lj {
    pub scale: f64,
    sigma: f64,
    pub sigma2: f64,
    pub force_scale: f64,
    pub cutoff: f64,
}
impl Lj {
    pub fn new(epsilon: f64, sigma: f64, cutoff: f64) -> Result<Self> {
        let sigma2 = sigma * sigma;
        let force_scale = 24. * epsilon / sigma2;
        if epsilon < 0.
            || !(2. * force_scale).is_finite()
            || (epsilon > 0. && force_scale == 0.)
            || !positive(sigma2)
            || sigma <= 0.
            || !positive(cutoff)
            || !positive(cutoff * cutoff)
        {
            return invalid(
                "Lennard-Jones requires finite nonnegative epsilon, positive sigma and cutoff, and representable force scales",
            );
        }
        Ok(Self {
            scale: 4. * epsilon,
            sigma,
            sigma2,
            force_scale,
            cutoff,
        })
    }
}
impl Law for Lj {
    const COST: f64 = 1.;
    fn zero_strength(&self) -> bool {
        self.scale == 0.
    }
    fn radial<const E: bool>(&self, r: f64) -> (f64, f64) {
        let t3 = (self.sigma / r).powi(6);
        let u = if E { self.scale * t3 * (t3 - 1.) } else { 0. };
        (u, 6. * self.scale * t3 * (1. - 2. * t3) / r)
    }
    fn cutoff(&self) -> f64 {
        self.cutoff
    }
    #[inline(always)]
    fn value<const E: bool>(&self, d2: f64) -> (f64, f64) {
        // With t = (sigma/r)^2, U'/r = t^4 (c - 2 c t^3).
        // Both factors can proceed independently from t^3.
        let t = self.sigma2 / d2;
        let t3 = t * t * t;
        let u = if E { self.scale * t3 * (t3 - 1.) } else { 0. };
        let c = self.force_scale;
        (u, (t * t3) * (c - 2. * c * t3))
    }
}

pub(crate) struct Morse {
    pub depth: f64,
    pub alpha: f64,
    pub equilibrium: f64,
    pub cutoff: f64,
}
impl Morse {
    pub fn new(depth: f64, alpha: f64, equilibrium: f64, cutoff: f64) -> Result<Self> {
        let force_scale = 2. * depth * alpha;
        if depth < 0.
            || !force_scale.is_finite()
            || (depth > 0. && force_scale == 0.)
            || !positive(alpha)
            || !positive(equilibrium)
            || !positive(cutoff)
            || !positive(cutoff * cutoff)
        {
            return invalid(
                "Morse requires finite nonnegative depth, positive alpha, equilibrium and cutoff, and representable force scales",
            );
        }
        Ok(Self {
            depth,
            alpha,
            equilibrium,
            cutoff,
        })
    }
}
impl Law for Morse {
    const COST: f64 = 2.;
    fn zero_strength(&self) -> bool {
        self.depth == 0.
    }
    fn cutoff(&self) -> f64 {
        self.cutoff
    }
    #[inline(always)]
    fn value<const E: bool>(&self, d2: f64) -> (f64, f64) {
        let r = d2.sqrt();
        let (u, du) = self.radial::<E>(r);
        (u, du / r)
    }
    #[inline(always)]
    fn radial<const E: bool>(&self, r: f64) -> (f64, f64) {
        let x = (self.alpha * (self.equilibrium - r)).exp();
        let u = if E { self.depth * x * (x - 2.) } else { 0. };
        (u, 2. * self.depth * self.alpha * x * (1. - x))
    }
}

pub(crate) struct Pair<L>(pub L);
impl<L: Law> Range for Pair<L> {
    const ORDER: PairOrder = PairOrder::ByOwner;
    const SHORT_ROW_LIMIT: usize = 4;
    fn minimum(&self) -> f64 {
        self.maximum()
    }
    fn maximum(&self) -> f64 {
        self.0.cutoff()
    }
    fn cutoff(&self, _i: usize, _j: usize) -> f64 {
        self.maximum()
    }
}
impl<L: Law> Kernel for Pair<L> {
    type Scratch = PairImages;
    fn parallelism(atoms: usize, entries: usize) -> usize {
        // With little pair work, dispatch and private force reduction
        // cost more than computing the rows on a single worker.
        if L::few_edges(atoms, entries) {
            return 1;
        }
        // Merge a worker's private array plus fixed dispatch overhead.
        // Estimate eight merged vectors per LJ interaction and about
        // sixteen interactions of overhead (128 vector additions).
        let n = atoms as f64;
        (8. * (L::COST * entries as f64 + n) / (n + 128.))
            .sqrt()
            .round() as usize
    }
    const LOCAL_IMAGES: bool = true;
    fn prepare(
        &self,
        list: &Neighbors,
        rows: std::ops::Range<usize>,
        _skin: f64,
        s: &mut PairImages,
    ) {
        s.prepare(list, rows);
    }
    fn compute<const E: bool, const W: bool>(
        &self,
        list: &Neighbors,
        positions: &[crate::Vec3],
        rows: std::ops::Range<usize>,
        s: &mut PairImages,
        out: &mut Accumulator,
    ) {
        // Exact overlap checks precede this call, including at zero
        // strength. Avoid a spurious 0 * infinity in either pair law.
        if self.0.zero_strength() || list.empty_rows(&rows) {
            return;
        }
        let view = s.refresh(list, positions, rows.start);
        if list.has_corrections() {
            finish_borderline::<E, W, false>(&self.0, &view, f64::INFINITY, rows, out);
            return;
        }
        let guard = list.pair_guard;
        // Select the iterator once per assignment. Keep the streamed
        // dense loop independent of both sparse layouts.
        let recover = if let Some((ids, edges)) = view.short_edges(rows.end) {
            self.accumulate_edges::<E, W>(&view, guard, ids, edges, out)
        } else if let Some(ids) = list.sparse_rows(&rows) {
            self.sparse_rows::<E, W>(&view, guard, ids, out)
        } else {
            self.accumulate::<E, W>(&view, guard, rows.clone(), out)
        };
        if recover {
            finish_borderline::<E, W, false>(&self.0, &view, guard, rows, out);
        }
    }
}

impl<L: Law> Pair<L> {
    #[inline(always)]
    fn packet_values<const E: bool>(
        &self,
        squared: [f64; 4],
        cutoff2: f64,
        guard: f64,
    ) -> [(f64, f64); 4] {
        squared.map(|x| {
            let value = self.0.value::<E>(x);
            if x - cutoff2 < -guard {
                value
            } else {
                (0., 0.)
            }
        })
    }

    #[inline(always)]
    fn tail_force<const E: bool, const W: bool>(
        &self,
        view: &PairView<'_>,
        [i, j]: [usize; 2],
        guard: f64,
        closest: &mut f64,
        out: &mut Accumulator,
    ) -> Option<Vec3> {
        let d = view.delta(i, j);
        let r2 = dot(d, d);
        let gap = r2 - self.0.cutoff().powi(2);
        if gap.abs() < *closest {
            *closest = gap.abs();
        }
        if gap < -guard {
            let (u, f) = self.0.value::<E>(r2);
            if E {
                out.energy += u;
            }
            let g = mul(d, f);
            out.neighbor::<W>(view.owners[j], d, g);
            Some(g)
        } else {
            None
        }
    }

    // Fill each four-lane packet across consecutive short rows.
    // Centers may repeat, including in adjacent lanes. Scatter both
    // endpoints in order and leave uncertain cutoffs for the same
    // exact recovery pass as in the dense traversal.
    #[inline(never)]
    fn accumulate_edges<const E: bool, const W: bool>(
        &self,
        view: &PairView<'_>,
        guard: f64,
        ids: &[u32],
        edges: &[u32],
        out: &mut Accumulator,
    ) -> bool {
        let rc2 = self.0.cutoff().powi(2);
        const N: usize = 4;
        let mut closest = [f64::INFINITY; N];
        debug_assert_eq!(ids.len(), edges.len());
        let (bulk, tail) = ids.as_chunks::<N>();
        let (blocks, rest) = edges.as_chunks::<N>();
        for (sources, block) in bulk.iter().zip(blocks) {
            let i = sources.map(|x| x as usize);
            let j = block.map(|x| x as usize);
            let d: [Vec3; N] = std::array::from_fn(|k| view.delta(i[k], j[k]));
            let d2 = d.map(|r| dot(r, r));
            let values = self.packet_values::<E>(d2, rc2, guard);
            for k in 0..N {
                let gap = (d2[k] - rc2).abs();
                if gap < closest[k] {
                    closest[k] = gap;
                }
                let (u, f) = values[k];
                if E {
                    out.energy += u;
                }
                let g = mul(d[k], f);
                out.neighbor::<W>(view.owners[j[k]], d[k], g);
                out.force[i[k]] = add(out.force[i[k]], g);
            }
        }
        for (&i, &j) in tail.iter().zip(rest) {
            let (i, j) = (i as usize, j as usize);
            if let Some(g) = self.tail_force::<E, W>(view, [i, j], guard, &mut closest[0], out) {
                out.force[i] = add(out.force[i], g);
            }
        }
        closest.into_iter().any(|g| g <= guard)
    }

    #[inline(always)]
    fn accumulate<const E: bool, const W: bool>(
        &self,
        view: &PairView<'_>,
        guard: f64,
        indices: impl Iterator<Item = usize>,
        out: &mut Accumulator,
    ) -> bool {
        let rc2 = self.0.cutoff().powi(2);
        // Four independent partial sums let the compiler vectorize the
        // pair law even with ordered updates to neighbor forces. Track
        // the nearest cutoff approach per lane for the recovery pass.
        const N: usize = 4;
        let mut closest = [f64::INFINITY; N];
        for i in indices {
            let row = view.row(i);
            if row.is_empty() {
                // Earlier centers can already have contributed to i.
                continue;
            }
            let mut partial = [[0.; 3]; N];
            let (bulk, tail) = row.as_chunks::<N>();
            for ids in bulk {
                // Index the borrowed packet directly. Mapping a copy
                // can move these coordinate loads out of line.
                let d: [Vec3; N] = std::array::from_fn(|k| view.delta(i, ids[k] as usize));
                let r2 = d.map(|x| dot(x, x));
                let values = self.packet_values::<E>(r2, rc2, guard);
                let forces: [Vec3; N] = std::array::from_fn(|k| mul(d[k], values[k].1));
                for k in 0..N {
                    partial[k] = add(partial[k], forces[k]);
                }
                for k in 0..N {
                    let gap = (r2[k] - rc2).abs();
                    if gap < closest[k] {
                        closest[k] = gap;
                    }
                }
                for k in 0..N {
                    if E {
                        out.energy += values[k].0;
                    }
                    out.neighbor::<W>(view.owners[ids[k] as usize], d[k], forces[k]);
                }
            }
            let mut center = partial.into_iter().reduce(add).unwrap();
            for &id in tail {
                let j = id as usize;
                if let Some(g) = self.tail_force::<E, W>(view, [i, j], guard, &mut closest[0], out)
                {
                    center = add(center, g);
                }
            }
            out.force[i] = add(out.force[i], center);
        }
        closest.into_iter().any(|gap| gap <= guard)
    }

    #[inline(never)]
    fn sparse_rows<const E: bool, const W: bool>(
        &self,
        view: &PairView<'_>,
        guard: f64,
        ids: &[u32],
        out: &mut Accumulator,
    ) -> bool {
        self.accumulate::<E, W>(view, guard, ids.iter().map(|&i| i as usize), out)
    }
}

/// Recover only interactions deferred by the fast loop, or every
/// interaction when a packed pair has a near-zero separation.
#[cold]
pub(crate) fn finish_borderline<const E: bool, const W: bool, const WIDE: bool>(
    law: &impl Law,
    view: &PairView<'_>,
    guard: f64,
    rows: std::ops::Range<usize>,
    out: &mut Accumulator,
) {
    let rc2 = law.cutoff().powi(2);
    let start = if WIDE { rows.start } else { 0 };
    for i in rows {
        for (offset, &id) in view.row(i).iter().enumerate() {
            let j = id as usize;
            let d = view.delta(i, j);
            // Match the rounded squared distance of the respective hot loop.
            let d2 = if WIDE {
                d[2].mul_add(d[2], d[1].mul_add(d[1], d[0] * d[0]))
            } else {
                dot(d, d)
            };
            if (d2 - rc2).abs() > guard {
                continue;
            }
            let Some(d) = view.inside(i, offset, law.cutoff()) else {
                continue;
            };
            let (u, g) = law.exceptional::<E>(d);
            out.force[i - start] = add(out.force[i - start], g);
            if WIDE {
                // Split observables between the two directed rows.
                // If halving drops a subnormal bit, assign the remainder
                // to one orientation, including opposite self images.
                let share = |x: f64| {
                    let half = 0.5 * x;
                    if half + half != x {
                        let j = view.owners[j];
                        if i < j || (i == j && d > [0.; 3]) {
                            return x - half;
                        }
                    }
                    half
                };
                if E {
                    out.energy += share(u);
                }
                if W {
                    for (row, r) in out.virial.iter_mut().zip(d) {
                        for (w, f) in row.iter_mut().zip(g) {
                            // Even the smallest stored component can
                            // give a normal product. Scale first only
                            // when the full product overflows.
                            let product = -r * f;
                            *w += if product.is_finite() {
                                share(product)
                            } else {
                                (-0.5 * r) * f
                            };
                        }
                    }
                }
            } else {
                if E {
                    out.energy += u;
                }
                out.neighbor::<W>(view.owners[j], d, g);
            }
        }
    }
}
