//! Directed pair traversal with eight edges per vector. Only the
//! central atom is written, avoiding conflicting updates to image owners.
use crate::{
    avx512::{Avx512, exp},
    force::{Accumulator, Kernel},
    neighbors::{Neighbors, PairImages, PairOrder, Range},
    pair::{Law, Lj, Morse, finish_borderline},
};
use std::arch::x86_64::*;

pub(crate) struct Wide<L>(pub L, pub Avx512);
impl<L: Law> Range for Wide<L> {
    const ORDER: PairOrder = PairOrder::Directed;
    const SHORT_ROW_LIMIT: usize = 2;
    fn search_cpu(&self) -> Option<Avx512> {
        Some(self.1)
    }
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

pub(crate) trait VectorLaw: Law {
    /// Would half of the well depth be below the normal range?
    fn subnormal_half_depth(&self) -> bool;

    /// Requires an AVX-512 capable machine as checked by Avx512::detect.
    unsafe fn values<const E: bool>(&self, r2: __m512d) -> (__m512d, __m512d);
}
impl VectorLaw for Lj {
    fn subnormal_half_depth(&self) -> bool {
        // The stored amplitude is four times epsilon.
        self.scale < 8. * f64::MIN_POSITIVE
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    unsafe fn values<const E: bool>(&self, r2: __m512d) -> (__m512d, __m512d) {
        let v = _mm512_set1_pd;
        let t = _mm512_div_pd(v(self.sigma2), r2);
        let t3 = _mm512_mul_pd(_mm512_mul_pd(t, t), t);
        let c = self.force_scale;
        let f = _mm512_mul_pd(_mm512_mul_pd(t, t3), _mm512_fnmadd_pd(v(2. * c), t3, v(c)));
        let u = _mm512_mul_pd(_mm512_mul_pd(v(self.scale), t3), _mm512_sub_pd(t3, v(1.)));
        (u, f)
    }
}
impl VectorLaw for Morse {
    fn subnormal_half_depth(&self) -> bool {
        self.depth < 2. * f64::MIN_POSITIVE
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    unsafe fn values<const E: bool>(&self, r2: __m512d) -> (__m512d, __m512d) {
        let v = _mm512_set1_pd;
        let r = _mm512_sqrt_pd(r2);
        let x = exp(_mm512_mul_pd(
            v(self.alpha),
            _mm512_sub_pd(v(self.equilibrium), r),
        ));
        let u = _mm512_mul_pd(_mm512_mul_pd(v(self.depth), x), _mm512_sub_pd(x, v(2.)));
        let f = _mm512_div_pd(
            _mm512_mul_pd(
                _mm512_mul_pd(v(2. * self.depth * self.alpha), x),
                _mm512_sub_pd(v(1.), x),
            ),
            r,
        );
        (u, f)
    }
}

impl<L: VectorLaw> Kernel for Wide<L> {
    type Scratch = PairImages;
    fn parallelism(atoms: usize, entries: usize) -> usize {
        if L::few_edges(atoms, entries) {
            return 1;
        }
        // Exclusive rows have no per-worker full-array reduction.
        // Allow one packet of overhead per atom, twelve per worker.
        ((L::COST * entries as f64 + 8. * atoms as f64) / 96.)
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
    fn avx512(&self) -> Option<Avx512> {
        Some(self.1)
    }
    const OWN_ROWS: bool = true;
    fn compute<const E: bool, const W: bool>(
        &self,
        list: &Neighbors,
        positions: &[crate::Vec3],
        rows: std::ops::Range<usize>,
        s: &mut Self::Scratch,
        out: &mut Accumulator,
    ) {
        if self.0.zero_strength() || list.empty_rows(&rows) {
            out.force.as_flattened_mut().fill(0.);
            return;
        }
        // Specialize once per worker assignment. Keeping these loops
        // separate lets the compiler inline the dense three-packet body.
        // SAFETY: Wide requires the private, runtime-checked capability.
        unsafe {
            if list.has_short_edges() {
                self.run::<E, W, true>(list, positions, rows, s, out);
            } else {
                self.run::<E, W, false>(list, positions, rows, s, out);
            }
        }
    }
}

impl<L: VectorLaw> Wide<L> {
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn run<const E: bool, const W: bool, const SHORT: bool>(
        &self,
        list: &Neighbors,
        positions: &[crate::Vec3],
        rows: std::ops::Range<usize>,
        s: &mut PairImages,
        out: &mut Accumulator,
    ) {
        let view = s.refresh(list, positions, rows.start);
        let v = _mm512_set1_pd;
        let zero = _mm512_setzero_pd();
        // Packed differences can be zero at distinct contacts. Recover
        // their exact translations before doing any reciprocal arithmetic.
        // If a half-depth is below the normal range, dividing the
        // workers' sums separately can discard even a whole well.
        // Use complementary shares for these laws at every distance.
        if list.has_corrections() || self.0.subnormal_half_depth() {
            out.force.as_flattened_mut().fill(0.);
            finish_borderline::<E, W, true>(&self.0, &view, f64::INFINITY, rows, out);
            return;
        }
        let rc2 = v(self.0.cutoff().powi(2));
        let mut energy = zero;
        let mut virial = [zero; 6];
        // Defer all distances whose classification could be changed by
        // rounding. Reducing the smallest gap avoids an inner-loop branch.
        let mut closest = v(f64::INFINITY);
        let inside = v(-list.pair_guard);
        let mut apply = |chunk: &[u32], [x, y, z]: [__m512d; 3]| {
            let lanes = ((1u16 << chunk.len()) - 1) as u8;
            // SAFETY: each ID in the view indexes a live Point. The
            // rebuild remap assigns one dense slot per distinct ID.
            // A nonempty packet implies a nonempty coordinate array.
            let [qx, qy, qz] = unsafe { crate::avx512::gather(view.coords, chunk) };
            let dx = _mm512_sub_pd(qx, x);
            let dy = _mm512_sub_pd(qy, y);
            let dz = _mm512_sub_pd(qz, z);

            // Use the same fused norm in the scalar recovery pass.
            let d2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
            let gap = _mm512_sub_pd(d2, rc2);
            let live = lanes & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(gap, inside);
            closest = _mm512_mask_min_pd(closest, lanes, closest, _mm512_abs_pd(gap));
            // Do not serialize division/sqrt behind the comparison.
            // Only padding needs a dummy denominator. Apply the full
            // physical mask before accumulating the contributions.
            let r2 = _mm512_mask_mov_pd(v(1.), lanes, d2);
            // SAFETY: this function has the required target features.
            let (u, g) = unsafe { self.0.values::<E>(r2) };
            if E {
                energy = _mm512_mask_add_pd(energy, live, energy, u);
            }
            let g = _mm512_maskz_mov_pd(live, g);

            if W {
                let gx = _mm512_mul_pd(dx, g);
                let gy = _mm512_mul_pd(dy, g);
                let gz = _mm512_mul_pd(dz, g);
                for (w, (r, f)) in virial.iter_mut().zip([
                    (dx, gx),
                    (dy, gy),
                    (dz, gz),
                    (dx, gy),
                    (dx, gz),
                    (dy, gz),
                ]) {
                    *w = _mm512_fnmadd_pd(r, f, *w);
                }
            }
            ([dx, dy, dz], g)
        };
        if SHORT {
            let (centers, targets) = view
                .short_edges(rows.end)
                .expect("short list has one center per edge");
            let first = rows.start;
            let origin = view.center_origin();
            out.force.as_flattened_mut().fill(0.);
            let mut batch = |ids: &[u32], edges: &[u32]| {
                let indices: [u32; 8] =
                    std::array::from_fn(|i| ids.get(i).copied().unwrap_or(origin) - origin);
                // SAFETY: each ID is a real row in this assignment.
                // Centers start at zero in the global view, or at the
                // assignment's first row in a private view. Subtracting
                // that origin indexes the packed centers. Padding uses
                // slot zero, which exists on every nonempty assignment.
                let p = unsafe { crate::avx512::gather(view.coords, &indices) };
                let (d, g) = apply(edges, p);
                let f = d.map(|r| crate::avx512::lanes(_mm512_mul_pd(r, g)));
                // The assignment owns each row in full. Consecutive
                // lanes can have the same center, even across a packet
                // boundary. Add in list order.
                for (lane, &i) in ids.iter().enumerate() {
                    let dst = &mut out.force[i as usize - first];
                    for a in 0..3 {
                        dst[a] += f[a][lane];
                    }
                }
            };
            let (src, rest) = centers.as_chunks::<8>();
            let (dst, tail) = targets.as_chunks::<8>();
            for (i, j) in src.iter().zip(dst) {
                batch(i, j);
            }
            if !rest.is_empty() {
                batch(rest, tail);
            }
        } else {
            let subset = list.sparse_rows(&rows);
            if subset.is_some() {
                // Some output rows will not be visited in this pass.
                out.force.as_flattened_mut().fill(0.);
            }
            let indices = subset.map_or(rows.clone(), |ids| 0..ids.len());
            for index in indices {
                let i = subset.map_or(index, |ids| ids[index] as usize);
                let force = &mut out.force[i - rows.start];
                let row = view.row(i);
                if row.is_empty() {
                    // This worker owns the entire force, even on empty rows.
                    *force = [0.; 3];
                    continue;
                }
                let (mut fx, mut fy, mut fz) = (zero, zero, zero);
                let [x, y, z, _] = view.center(i).0.map(|x| v(x));
                let mut evaluate = |chunk: &[u32]| {
                    let ([dx, dy, dz], g) = apply(chunk, [x, y, z]);
                    fx = _mm512_fmadd_pd(dx, g, fx);
                    fy = _mm512_fmadd_pd(dy, g, fy);
                    fz = _mm512_fmadd_pd(dz, g, fz);
                };
                let (packets, tail) = row.as_chunks::<8>();
                // Unroll complete packets for independent coordinate loads
                // and arithmetic. Only the final packet can have inactive lanes.
                let (groups, last) = packets.as_chunks::<3>();
                for block in groups {
                    for chunk in block {
                        evaluate(chunk);
                    }
                }
                for chunk in last {
                    evaluate(chunk);
                }
                if !tail.is_empty() {
                    evaluate(tail);
                }
                *force = [
                    _mm512_reduce_add_pd(fx),
                    _mm512_reduce_add_pd(fy),
                    _mm512_reduce_add_pd(fz),
                ];
            }
        }
        if E {
            out.energy = 0.5 * _mm512_reduce_add_pd(energy);
        }
        if W {
            let [xx, yy, zz, xy, xz, yz] = virial.map(|v| 0.5 * _mm512_reduce_add_pd(v));
            out.virial = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
        }
        // The two directed sums can overflow before halving even when
        // the physical result fits. Replay with per-edge shares as for
        // subnormal well depths, including any deferred boundary pairs.
        if (E && !out.energy.is_finite())
            || (W && !out.virial.iter().flatten().all(|w| w.is_finite()))
        {
            out.energy = 0.;
            out.virial = [[0.; 3]; 3];
            out.force.as_flattened_mut().fill(0.);
            finish_borderline::<E, W, true>(&self.0, &view, f64::INFINITY, rows, out);
        } else if _mm512_cmp_pd_mask::<_CMP_LE_OQ>(closest, v(list.pair_guard)) != 0 {
            finish_borderline::<E, W, true>(&self.0, &view, list.pair_guard, rows, out);
        }
    }
}
