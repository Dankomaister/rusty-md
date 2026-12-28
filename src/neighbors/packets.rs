//! AVX-512 neighbor search. Cutoff shape is independent of
//! hardware selection. Only NEP kernels consume shell tags.
use super::{Bins, Block, GROUP_SHIFT, Grid, ID_MASK, Neighbors, PairOrder};
use crate::avx512::{Avx512, lanes, vector};
use std::arch::x86_64::*;

#[derive(Clone, Copy)]
pub(crate) enum Grouping<'a> {
    None,
    Uniform(f64, &'a [usize]),
    Pairs(&'a [usize], &'a PairTable),
}

/// Rows are in packed species order. Small rows fit in one or two registers,
/// larger ones use the same indices for gathers.
pub(crate) struct PairTable {
    stride: usize,
    outer: Vec<f64>,
    angular: Vec<f64>,
}

impl PairTable {
    pub fn new(n: usize, pair: impl Fn(usize) -> [f64; 2]) -> Option<Self> {
        let first = pair(0);
        if (1..n * n).all(|i| pair(i) == first) {
            return None;
        }
        let stride = n.next_multiple_of(8);
        let mut outer = vec![0.; n * stride];
        let mut angular = vec![0.; n * stride];
        for i in 0..n {
            for j in 0..n {
                let k = i * stride + j;
                [outer[k], angular[k]] = pair(i * n + j);
            }
        }
        Some(Self {
            stride,
            outer,
            angular,
        })
    }
}

// Const specialization keeps the uniform hot loop free of species loads.
const PLAIN: u8 = 0;
const UNIFORM: u8 = 1;
const PERMUTE: u8 = 2;
const PERMUTE_TWO: u8 = 3;
const GATHER: u8 = 4;
const BY_IMAGE: u8 = 5;
const TYPE_SHIFT: u32 = GROUP_SHIFT + 2;

impl Bins {
    pub(super) fn pack_types(&mut self, list: &Neighbors, grouping: Grouping<'_>) {
        let n = list.owners.len();
        match grouping {
            Grouping::None | Grouping::Uniform(_, []) => (),
            Grouping::Pairs(types, table) if table.stride > 8 => {
                // Directed lists never use the half-list ordering key.
                // All gather lanes must be in bounds, including padding.
                self.order.clear();
                self.order.reserve(self.id.len());
                for &id in &self.id[..n] {
                    let t = types[list.owners[id as usize]];
                    assert!(t < table.stride);
                    self.order.push(t as u32);
                }
                self.order.resize(self.id.len(), 0);
            }
            Grouping::Pairs(types, _) | Grouping::Uniform(_, types) => {
                // One species lookup per image instead of per candidate.
                // Shell bits added during search complete the layout key.
                for id in &mut self.id[..n] {
                    let t = types[list.owners[*id as usize]];
                    debug_assert!(t < 8);
                    *id |= (t as u32) << TYPE_SHIFT;
                }
            }
        }
    }

    pub(super) fn search_wide<P: super::Range>(
        &self,
        list: &Neighbors,
        grid: &Grid,
        model: &P,
        skin: f64,
        (_cpu, grouping): (Avx512, Grouping<'_>),
        part: &mut Block,
    ) {
        let cutoff = model.maximum();
        // SAFETY: only checked kernels supply the capability. Pair indices
        // were packed from this table before dispatching the worker team.
        unsafe {
            match (P::ORDER, grouping) {
                (PairOrder::ByImage, Grouping::None) => {
                    self.search_packets::<BY_IMAGE>(list, grid, cutoff, skin, grouping, part)
                }
                (PairOrder::Directed, Grouping::None) => {
                    self.search_packets::<PLAIN>(list, grid, cutoff, skin, grouping, part)
                }
                (PairOrder::Directed, Grouping::Uniform(..)) => {
                    self.search_packets::<UNIFORM>(list, grid, cutoff, skin, grouping, part)
                }
                (PairOrder::Directed, Grouping::Pairs(_, t)) if t.stride <= 8 => {
                    self.search_packets::<PERMUTE>(list, grid, cutoff, skin, grouping, part)
                }
                (PairOrder::Directed, Grouping::Pairs(_, t)) if t.stride == 16 => {
                    self.search_packets::<PERMUTE_TWO>(list, grid, cutoff, skin, grouping, part)
                }
                (PairOrder::Directed, Grouping::Pairs(..)) => {
                    self.search_packets::<GATHER>(list, grid, cutoff, skin, grouping, part)
                }
                _ => unreachable!("invalid AVX-512 pair order for this kernel"),
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma,popcnt")]
    fn search_packets<const MODE: u8>(
        &self,
        list: &Neighbors,
        grid: &Grid,
        cutoff: f64,
        skin: f64,
        grouping: Grouping<'_>,
        part: &mut Block,
    ) {
        let inner = match grouping {
            Grouping::Uniform(r, _) => r,
            _ => 0.,
        };
        for i in part.rows.clone() {
            part.offsets.push(part.edges.len());
            let (mut outer, mut angular) = (_mm512_set1_pd(cutoff), _mm512_set1_pd(inner));
            let mut base = [&[][..]; 2];
            let mut high = [outer, angular];
            if MODE == PERMUTE || MODE == PERMUTE_TWO || MODE == GATHER {
                let Grouping::Pairs(types, table) = grouping else {
                    unreachable!()
                };
                let offset = types[i] * table.stride;
                let row = offset..offset + table.stride;
                base = [&table.outer[row.clone()], &table.angular[row]];
                if MODE == PERMUTE_TWO {
                    high = base.map(|r| vector(r[8..16].try_into().unwrap()));
                }
                if MODE == PERMUTE || MODE == PERMUTE_TWO {
                    [outer, angular] = base.map(|r| vector(r[..8].try_into().unwrap()));
                }
            }
            let x = _mm512_set1_pd(list.coords[i].0[0]);
            let y = _mm512_set1_pd(list.coords[i].0[1]);
            let z = _mm512_set1_pd(list.coords[i].0[2]);
            let exclude = _mm256_set1_epi32(i as i32);
            for bin in grid.stencil(self.bin[i]) {
                let from = self.offsets[bin];
                let end = self.offsets[bin + 3];
                part.edges.reserve(end - from);
                let mut n = part.edges.len();
                for k in (from..end).step_by(8) {
                    // SAFETY: k is below total and each packed array has
                    // at least seven extra readable elements. Stores include only
                    // the live lanes of this range, whose maximum output
                    // length was reserved above.
                    unsafe {
                        let ids = _mm256_loadu_si256(self.id.as_ptr().add(k).cast());
                        let live = ((1u16 << ((end - k).min(8))) - 1) as u8;
                        let points = if MODE == UNIFORM || MODE == PERMUTE {
                            _mm256_and_si256(ids, _mm256_set1_epi32(ID_MASK as i32))
                        } else {
                            ids
                        };
                        // In image order all ghosts are positive and follow
                        // the real points. Compare the packed indices directly.
                        let eligible = if MODE == BY_IMAGE {
                            live & _mm256_cmpgt_epi32_mask(ids, exclude)
                        } else {
                            live & _mm256_cmpneq_epi32_mask(points, exclude)
                        };
                        // Skip reverse-only packets before loading coordinates.
                        if MODE == BY_IMAGE && eligible == 0 {
                            continue;
                        }
                        let dx = _mm512_sub_pd(_mm512_loadu_pd(self.x.as_ptr().add(k)), x);
                        let dy = _mm512_sub_pd(_mm512_loadu_pd(self.y.as_ptr().add(k)), y);
                        let dz = _mm512_sub_pd(_mm512_loadu_pd(self.z.as_ptr().add(k)), z);
                        let d2 = _mm512_add_pd(
                            _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                            _mm512_mul_pd(dz, dz),
                        );
                        if MODE == GATHER {
                            // Avoid two gathers for empty packets. As in the
                            // scalar scan, keep the full uncertainty band for
                            // exact replay at the actual pair cutoff below.
                            let limit = (cutoff + skin).powi(2) + list.distance_guard;
                            let possible =
                                _mm512_cmp_pd_mask::<_CMP_NGT_UQ>(d2, _mm512_set1_pd(limit));
                            if possible & live == 0 {
                                continue;
                            }
                        }
                        // Constant limits are loop invariants. With unequal
                        // limits select the center row once, then look up
                        // each neighbor by its packed species, including ghosts.
                        let [r, a] = if MODE == PERMUTE {
                            let t = _mm256_srli_epi32::<{ TYPE_SHIFT as i32 }>(ids);
                            let index = _mm512_cvtepu32_epi64(t);
                            [outer, angular].map(|v| _mm512_permutexvar_pd(index, v))
                        } else if MODE == PERMUTE_TWO {
                            let t = _mm256_loadu_si256(self.order.as_ptr().add(k).cast());
                            let index = _mm512_cvtepu32_epi64(t);
                            [
                                _mm512_permutex2var_pd(outer, index, high[0]),
                                _mm512_permutex2var_pd(angular, index, high[1]),
                            ]
                        } else if MODE == GATHER {
                            // pack_types checks the indices and initializes
                            // the tail, even after a smaller trial system.
                            let t = _mm256_loadu_si256(self.order.as_ptr().add(k).cast());
                            base.map(|v| _mm512_i32gather_pd::<8>(t, v.as_ptr()))
                        } else {
                            [outer, angular]
                        };
                        let square = |v| _mm512_mul_pd(v, v);
                        let buffered = |v| square(_mm512_add_pd(v, _mm512_set1_pd(skin)));
                        let max2 = buffered(r);
                        let mut mask = eligible & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(d2, max2);
                        let near = eligible
                            & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(
                                _mm512_abs_pd(_mm512_sub_pd(d2, max2)),
                                _mm512_set1_pd(list.distance_guard),
                            );
                        let close = eligible
                            & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(
                                d2,
                                _mm512_set1_pd(list.contact_limit2),
                            );
                        // Keep both exceptional masks off the common
                        // compress-store path. In particular Vec growth
                        // while recording a contact must stay cold.
                        if (near | close) != 0 {
                            if near != 0 {
                                mask = (mask & !near)
                                    | list.borderline(i, &self.id[k..], near, lanes(r), skin);
                            }
                            if close != 0 {
                                part.record_contacts(i, &self.id[k..], close & mask);
                            }
                        }
                        let ids = if matches!(MODE, UNIFORM | PERMUTE | PERMUTE_TWO | GATHER) {
                            // Include every lane that could enter the angular
                            // cutoff on reuse. This bounds scratch only.
                            let inner2 = square(a);
                            let shell2 =
                                _mm512_add_pd(buffered(a), _mm512_set1_pd(list.distance_guard));
                            let outer2 = square(r);
                            let middle = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(d2, inner2);
                            let outer = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(d2, shell2);
                            let bits = |m| _mm256_maskz_set1_epi32(m, 1 << GROUP_SHIFT);
                            // If the two skins overlap, the angular
                            // class takes precedence for scratch sizing.
                            let far = outer & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(d2, outer2);
                            _mm256_or_si256(
                                ids,
                                _mm256_add_epi32(
                                    bits(middle),
                                    _mm256_add_epi32(bits(outer), bits(far)),
                                ),
                            )
                        } else {
                            ids
                        };
                        _mm256_mask_compressstoreu_epi32(
                            part.edges.as_mut_ptr().add(n).cast(),
                            mask,
                            ids,
                        );
                        n += mask.count_ones() as usize;
                    }
                }
                // SAFETY: the masked compress stores initialize exactly
                // n - old_len consecutive u32 values inside the allocation.
                unsafe {
                    part.edges.set_len(n);
                }
            }
        }
    }
}
