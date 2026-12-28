//! AVX-512 classification with exact edge replay. Histogram increments
//! stay scalar because several lanes can hit the same bin.
use super::*;
use crate::avx512::{Avx512, V, gather};
use std::arch::x86_64::*;

// Scatter cannot count repeated bins. Compact several packets into a
// short stream, then increment in order without a variable trip count
// or a scan of the active mask for every packet.
struct Batch<'a> {
    counts: &'a mut [u64],
    // Eight cache lines of pending indices, independent of resolution.
    bins: [u32; 128],
    used: usize,
}

impl<'a> Batch<'a> {
    fn new(counts: &'a mut [u64]) -> Self {
        Self {
            counts,
            bins: [0; 128],
            used: 0,
        }
    }

    fn flush(&mut self) {
        for &bin in &self.bins[..self.used] {
            if let Some(n) = self.counts.get_mut(bin as usize) {
                *n += 1;
            }
        }
        self.used = 0;
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma,popcnt")]
fn packet(
    shells: &Shells,
    batch: &mut Batch<'_>,
    [x, y, z]: [V; 3],
    mut active: u8,
    exact: impl Fn(usize) -> usize,
) {
    let v = _mm512_set1_pd;
    let r2 = _mm512_add_pd(
        _mm512_add_pd(_mm512_mul_pd(x, x), _mm512_mul_pd(y, y)),
        _mm512_mul_pd(z, z),
    );
    active &= _mm512_cmp_pd_mask::<_CMP_NGT_UQ>(r2, v(shells.upper));
    if active == 0 {
        return;
    }
    let scaled = _mm512_mul_pd(_mm512_sqrt_pd(r2), v(shells.scale));
    let bin = _mm512_cvttpd_epu32(scaled);
    let offset = _mm512_sub_pd(scaled, _mm512_cvtepu32_pd(bin));
    let distance = _mm512_abs_pd(_mm512_sub_pd(offset, v(0.5)));
    let certain = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(distance, v(shells.interior));
    let interior = active & certain;
    debug_assert!(batch.used <= batch.bins.len() - 8);
    // SAFETY: each call starts with room for at least eight lanes.
    unsafe {
        _mm256_mask_compressstoreu_epi32(
            batch.bins.as_mut_ptr().add(batch.used).cast(),
            interior,
            bin,
        );
    }
    batch.used += interior.count_ones() as usize;
    if batch.used > batch.bins.len() - 8 {
        batch.flush();
    }
    active &= !certain;
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        if let Some(n) = batch.counts.get_mut(exact(lane)) {
            *n += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma,popcnt")]
pub(super) fn histogram<const REAL: bool, const BY_IMAGE: bool>(
    _: Avx512,
    rows: &Rows<'_>,
    part: &mut Part,
) {
    let mut batch = Batch::new(&mut part.counts);
    for i in part.rows.clone().chain(part.end_rows.clone()) {
        if rows.mask.is_some_and(|m| m[i] == 0) {
            continue;
        }
        let (packets, tail) = rows.list.tagged_row(i).as_chunks::<8>();
        let [x, y, z, _] = rows.coords[i].0;
        let center = [x, y, z].map(|p| _mm512_set1_pd(p));
        for edges in packets {
            let ids = edges.map(|edge| edge & ID_MASK);
            let owners = ids.map(|j| rows.owner::<REAL>(j as usize) as u64);
            // SAFETY: eight u64 lanes have the same size and order as __m512i.
            let packed = unsafe { std::mem::transmute::<[u64; 8], __m512i>(owners) };
            let current = _mm512_set1_epi64(i as i64);
            let mut active = if BY_IMAGE {
                _mm512_cmpneq_epi64_mask(packed, current)
            } else {
                _mm512_cmpgt_epi64_mask(packed, current)
            };
            if let Some(mask) = rows.mask {
                for (lane, owner) in owners.into_iter().enumerate() {
                    if mask[owner as usize] == 0 {
                        active &= !(1 << lane);
                    }
                }
            }
            if active == 0 {
                continue;
            }
            // SAFETY: these are eight live positions from this list, with
            // optional ordering tags removed. The caller checked the ISA.
            let q = unsafe { gather(rows.coords, &ids) };
            let d = std::array::from_fn(|a| _mm512_sub_pd(q[a], center[a]));
            packet(&rows.shells, &mut batch, d, active, |lane| {
                rows.exact(i, ids[lane] as usize)
            });
        }
        rows.scalar::<REAL, BY_IMAGE>(batch.counts, i, tail, |j| {
            rows.mask.is_none_or(|m| m[j] != 0)
        });
    }
    batch.flush();
}

// Extract just the uncertain lane off the hot path. Passing the shift
// vectors intact also keeps their stack slots aligned across codegen units.
#[inline(never)]
#[cold]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma,popcnt")]
fn exact_image(search: &Slabs<'_>, first: usize, j: usize, lane: usize, shift: [V; 3]) -> usize {
    search.exact(
        first + lane,
        j,
        shift.map(|x| crate::avx512::lanes(x)[lane]),
    )
}

// Walk eight centers at once. Each lane starts at its own first possible
// periodic image. Offsets and upper bounds are exactly representable here.
// This covers tilted and left-handed lattices without materializing images.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma,popcnt")]
pub(super) fn slabs(_: Avx512, search: &Slabs<'_>, part: &mut Part) {
    use crate::avx512::vector;
    let v = _mm512_set1_pd;
    let h = search.s.cell.vectors();
    let translate = |d: [V; 3], k: V, axis: usize| -> [V; 3] {
        std::array::from_fn(|a| _mm512_add_pd(d[a], _mm512_mul_pd(k, v(h[axis][a]))))
    };
    let floor = |x| _mm512_roundscale_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(x);
    let lt = |x, y| _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, y);
    let inc = |x| _mm512_add_pd(x, v(1.));
    let mut batch = Batch::new(&mut part.counts);
    for first in part.rows.clone().step_by(8) {
        let end = (first + 8).min(part.rows.end);
        let mut centers = 0u8;
        let mut pos = [[0.; 8]; 3];
        let mut frac = [[0.; 8]; 3];
        for i in first..end {
            if search.mask.is_some_and(|m| m[i] == 0) {
                continue;
            }
            let site = &search.sites[i];
            centers |= 1 << (i - first);
            for a in 0..3 {
                pos[a][i - first] = site.position[a];
                frac[a][i - first] = site.fraction[a];
            }
        }
        if centers == 0 {
            continue;
        }
        let pos = pos.map(vector);
        let frac = frac.map(vector);
        for (j, q) in search.sites[..end - 1].iter().enumerate() {
            if search.mask.is_some_and(|m| m[j] == 0) {
                continue;
            }
            let enabled = centers & (u8::MAX << (j + 1).saturating_sub(first));
            if enabled == 0 {
                continue;
            }
            let bounds = |a: usize| {
                let f = _mm512_sub_pd(v(q.fraction[a]), frac[a]);
                let w = v(1. + search.width[a]);
                (
                    _mm512_sub_pd(v(1.), floor(_mm512_add_pd(w, f))),
                    floor(_mm512_sub_pd(w, f)),
                )
            };
            let (mut a, stop_a) = bounds(0);
            let (low_b, stop_b) = bounds(1);
            let (low_c, stop_c) = bounds(2);
            let d = std::array::from_fn(|k| _mm512_sub_pd(v(q.position[k]), pos[k]));
            while enabled & lt(a, stop_a) != 0 {
                let live_a = enabled & lt(a, stop_a);
                let da = translate(d, a, 0);
                let mut b = low_b;
                while live_a & lt(b, stop_b) != 0 {
                    let live_b = live_a & lt(b, stop_b);
                    let db = translate(da, b, 1);
                    let mut c = low_c;
                    while live_b & lt(c, stop_c) != 0 {
                        let active = live_b & lt(c, stop_c);
                        let delta = translate(db, c, 2);
                        packet(&search.shells, &mut batch, delta, active, |lane| {
                            exact_image(search, first, j, lane, [a, b, c])
                        });
                        c = inc(c);
                    }
                    b = inc(b);
                }
                a = inc(a);
            }
        }
    }
    batch.flush();
}
