//! Native blocks for spatial queries. Keep masks in atom order through
//! selection, reductions and exclusion checks, including incomplete tails.
use super::{
    group::{Anchor, Mask},
    search::Search,
};
use crate::avx512::{Avx512, V, lanes, mask8, vector, xyz8};
use crate::{Result, System, Vec3};
use std::arch::x86_64::*;

pub(super) type Triple = [V; 3];

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn broadcast(p: Vec3) -> Triple {
    p.map(|x| _mm512_set1_pd(x))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn sub(x: Triple, y: Triple) -> Triple {
    std::array::from_fn(|a| _mm512_sub_pd(x[a], y[a]))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn dot(a: Triple, b: Triple) -> V {
    _mm512_add_pd(
        _mm512_add_pd(_mm512_mul_pd(a[0], b[0]), _mm512_mul_pd(a[1], b[1])),
        _mm512_mul_pd(a[2], b[2]),
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn bytes(bits: u8) -> [u8; 8] {
    // Widen the lane mask to 0/1 dwords, then narrow in register.
    // Avoid requiring AVX-512BW for byte masking.
    let values = _mm256_maskz_set1_epi32(bits, 1);
    _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(values)).to_le_bytes()
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn within(_: Avx512, query: &Search<'_>, first: usize, out: &mut [u8]) -> Result<usize> {
    if query.direct {
        search::<false>(query, first, out)
    } else {
        search::<true>(query, first, out)
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn search<const IMAGES: bool>(query: &Search<'_>, first: usize, out: &mut [u8]) -> Result<usize> {
    let v = _mm512_set1_pd;
    let s = query.s;
    let chunks = out.as_chunks_mut::<8>().0;
    for (block, y) in chunks.iter_mut().enumerate() {
        let start = first + block * 8;
        let p = xyz8(s.positions[start..].first_chunk().unwrap());
        let rows = _mm512_add_epi64(
            _mm512_set1_epi64(start as i64),
            _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0),
        );
        let mut found = 0u8;
        let mut possible_hit = 0u8;
        for &j in query.targets {
            let active = _mm512_cmpneq_epi64_mask(rows, _mm512_set1_epi64(j as i64));
            let d = sub(p, broadcast(s.positions[j]));
            let r2 = dot(d, d);
            found |= active & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r2, v(query.inner));
            possible_hit |= active & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(r2, v(query.outer));
            if IMAGES {
                let mut possible = active & !found;
                let mut large = 0;
                for a in 0..3 {
                    let f = dot(d, broadcast(s.cell.reciprocal[a]));
                    let n = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                        f,
                    );
                    let edge = _mm512_abs_pd(_mm512_sub_pd(f, n));
                    possible &= _mm512_cmp_pd_mask::<_CMP_LE_OQ>(edge, v(query.width[a]));
                    large |= _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(_mm512_abs_pd(f), v(4.5e15));
                }
                possible |= active & !found & large;
                while possible != 0 {
                    let lane = possible.trailing_zeros() as usize;
                    possible &= possible - 1;
                    if query.other(start + lane, j)? {
                        found |= 1 << lane;
                    }
                }
            }
            if found == 0xff {
                break;
            }
        }
        // Only replay a borderline row when no other target established a
        // definite hit. The ordinary packet loop keeps both masks in registers.
        let mut edge = possible_hit & !found;
        while edge != 0 {
            let lane = edge.trailing_zeros() as usize;
            edge &= edge - 1;
            if query.matches(start + lane)? {
                found |= 1 << lane;
            }
        }
        *y = bytes(found);
    }
    Ok(chunks.len() * 8)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn contacts(
    _: Avx512,
    s: &System,
    p: Vec3,
    masks: &[Mask],
    distances: &mut [f64],
    direct_radius2: f64,
) -> Result<(usize, bool)> {
    let mut overlap = false;
    let positions = s.positions.as_chunks::<8>().0;
    for (i, chunk) in positions.iter().enumerate() {
        let d = sub(xyz8(chunk), broadcast(p));
        let mut r2 = dot(d, d);
        let mut ambiguous = _mm512_cmp_pd_mask::<_CMP_NLT_UQ>(r2, _mm512_set1_pd(direct_radius2));
        if ambiguous != 0 {
            let mut squared = lanes(r2);
            while ambiguous != 0 {
                let lane = ambiguous.trailing_zeros() as usize;
                ambiguous &= ambiguous - 1;
                let delta = s.cell.nearest_displacement(p, chunk[lane])?;
                squared[lane] = crate::geometry::dot(delta, delta);
            }
            r2 = vector(squared);
        }
        overlap |= _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(r2, _mm512_setzero_pd()) != 0;
        for (result, mask) in distances.iter_mut().zip(masks) {
            let selected = mask8(Some(mask), i);
            if selected != 0 {
                *result = result.min(_mm512_mask_reduce_min_pd(selected, r2));
            }
        }
    }
    Ok((positions.len() * 8, overlap))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn ids(
    _: Avx512,
    ids: &[crate::AtomId],
    op: super::Comparison,
    threshold: crate::AtomId,
    out: &mut [u8],
) -> usize {
    use super::Comparison::*;
    let target = _mm512_set1_epi64(threshold);
    let chunks = out.as_chunks_mut::<8>().0;
    for (y, &values) in chunks.iter_mut().zip(ids.as_chunks::<8>().0) {
        // SAFETY: eight signed i64 IDs in atom order fill exactly one register.
        let x = unsafe { std::mem::transmute::<[i64; 8], __m512i>(values) };
        let bits = match op {
            Eq => _mm512_cmpeq_epi64_mask(x, target),
            Ne => _mm512_cmpneq_epi64_mask(x, target),
            Lt => _mm512_cmplt_epi64_mask(x, target),
            Le => _mm512_cmple_epi64_mask(x, target),
            Gt => _mm512_cmpgt_epi64_mask(x, target),
            Ge => _mm512_cmpge_epi64_mask(x, target),
        };
        *y = bytes(bits);
    }
    chunks.len() * 8
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn properties(
    _: Avx512,
    state: super::SpatialState<'_>,
    prop: super::AtomProperty,
    op: super::Comparison,
    threshold: f64,
    out: &mut [u8],
) -> usize {
    use super::{AtomProperty::*, Comparison::*};
    let s = state.system();
    let target = _mm512_set1_pd(threshold);
    let chunks = out.as_chunks_mut::<8>().0;
    for (i, y) in chunks.iter_mut().enumerate() {
        let values = |v: &[Vec3]| xyz8(&v.as_chunks::<8>().0[i]);
        let mass = || vector(s.masses.as_chunks::<8>().0[i]);
        let x = match prop {
            Position(k) | Velocity(k) | Force(k) => {
                let v = values(match prop {
                    Position(_) => &s.positions,
                    Velocity(_) => &s.velocities,
                    _ => state.forces(),
                });
                match k {
                    0 => v[0],
                    1 => v[1],
                    _ => v[2],
                }
            }
            Mass => mass(),
            Speed => {
                let v = values(&s.velocities);
                _mm512_sqrt_pd(dot(v, v))
            }
            ForceNorm => {
                let rows = &state.forces().as_chunks::<8>().0[i];
                let v = xyz8(rows);
                let square = dot(v, v);
                let small =
                    _mm512_cmp_pd_mask::<_CMP_LT_OQ>(square, _mm512_set1_pd(f64::MIN_POSITIVE));
                let large = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(square, _mm512_set1_pd(f64::MAX));
                if small | large == 0 {
                    _mm512_sqrt_pd(square)
                } else {
                    vector(rows.map(crate::geometry::force_norm))
                }
            }
            Kinetic => {
                let v = values(&s.velocities);
                let m = _mm512_mul_pd(_mm512_set1_pd(0.5 * crate::MASS_VELOCITY_TO_EV), mass());
                _mm512_mul_pd(m, dot(v, v))
            }
        };
        let bits = match op {
            Eq => _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(x, target),
            Ne => _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(x, target),
            Lt => _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, target),
            Le => _mm512_cmp_pd_mask::<_CMP_LE_OQ>(x, target),
            Gt => _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, target),
            Ge => _mm512_cmp_pd_mask::<_CMP_GE_OQ>(x, target),
        };
        *y = bytes(bits);
    }
    chunks.len() * 8
}

// Most compact groups are already in one unwrapped image. Compute the
// fractional span in registers, revisiting only translated lanes exactly.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn offsets(s: &System, points: &[Vec3; 8], keep: u8, anchor: &Anchor) -> (Triple, Triple, bool) {
    let d = sub(xyz8(points), broadcast(anchor.origin));
    let f = s.cell.reciprocal.map(|row| dot(d, broadcast(row)));
    let mut changed = 0;
    for x in f {
        changed |= _mm512_cmp_pd_mask::<_CMP_GE_OQ>(_mm512_abs_pd(x), _mm512_set1_pd(0.5));
    }
    changed &= keep;
    if changed == 0 {
        return (d, f, false);
    }
    let d = translated_packet(s, points, anchor, d, f, changed);
    // Project the reduced Cartesian packet. Subtracting a large integer
    // directly from a fractional projection can lose a half-period tie.
    (d, s.cell.reciprocal.map(|row| dot(d, broadcast(row))), true)
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn translated_packet(
    s: &System,
    points: &[Vec3; 8],
    anchor: &Anchor,
    d: Triple,
    f: Triple,
    mut changed: u8,
) -> Triple {
    let mut d = d.map(lanes);
    let fractions = f.map(lanes);
    while changed != 0 {
        let j = changed.trailing_zeros() as usize;
        changed &= changed - 1;
        let image = std::array::from_fn(|a| -fractions[a][j].round());
        let local = anchor.translated(s, points[j], image);
        for a in 0..3 {
            d[a][j] = local[a];
        }
    }
    d.map(vector)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn first_moment(
    _: Avx512,
    s: &System,
    mask: &[u8],
    anchor: &Anchor,
) -> super::group::Sums {
    let mut mass = _mm512_setzero_pd();
    let mut sum = [mass; 3];
    let mut lo = [mass; 3];
    let mut hi = [mass; 3];
    let mut wrapped = false;
    let chunks = s.positions.as_chunks::<8>().0;
    for (i, points) in chunks.iter().enumerate() {
        let keep = mask8(Some(mask), i);
        if keep == 0 {
            continue;
        }
        let (d, f, translated) = offsets(s, points, keep, anchor);
        wrapped |= translated;
        let m = vector(s.masses.as_chunks::<8>().0[i]);
        mass = _mm512_mask_add_pd(mass, keep, mass, m);
        for a in 0..3 {
            lo[a] = _mm512_mask_min_pd(lo[a], keep, lo[a], f[a]);
            hi[a] = _mm512_mask_max_pd(hi[a], keep, hi[a], f[a]);
            sum[a] = _mm512_mask_add_pd(sum[a], keep, sum[a], _mm512_mul_pd(d[a], m));
        }
    }
    super::group::Sums {
        rows: chunks.len() * 8,
        mass: lanes(mass),
        first: sum.map(lanes),
        lo: lo.map(|x| _mm512_reduce_min_pd(x)),
        hi: hi.map(|x| _mm512_reduce_max_pd(x)),
        wrapped,
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn variance(
    _: Avx512,
    s: &System,
    mask: &[u8],
    anchor: &Anchor,
    mean: Vec3,
    wrapped: bool,
) -> [f64; 8] {
    let mut sum = _mm512_setzero_pd();
    for (i, points) in s.positions.as_chunks::<8>().0.iter().enumerate() {
        let keep = mask8(Some(mask), i);
        if keep == 0 {
            continue;
        }
        let d = if wrapped {
            offsets(s, points, keep, anchor).0
        } else {
            sub(xyz8(points), broadcast(anchor.origin))
        };
        let r = sub(d, broadcast(mean));
        let m = vector(s.masses.as_chunks::<8>().0[i]);
        sum = _mm512_mask_add_pd(sum, keep, sum, _mm512_mul_pd(m, dot(r, r)));
    }
    lanes(sum)
}

/// First reduce the selected IDs, then locate the unique winner. An
/// unselected lane also has MAX, so retain membership in the final test.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn anchor_index(_: Avx512, ids: &[crate::AtomId], mask: &[u8]) -> Option<usize> {
    let (chunks, tail) = ids.as_chunks::<8>();
    let mut best = _mm512_set1_epi64(i64::MAX);
    for (i, &values) in chunks.iter().enumerate() {
        // SAFETY: eight signed i64 IDs in atom order fill exactly one register.
        let x = unsafe { std::mem::transmute::<[i64; 8], __m512i>(values) };
        best = _mm512_mask_min_epi64(best, mask8(Some(mask), i), best, x);
    }
    let mut low = _mm512_reduce_min_epi64(best);
    let offset = 8 * chunks.len();
    for (&id, &keep) in tail.iter().zip(&mask[offset..]) {
        if keep != 0 {
            low = low.min(id);
        }
    }
    let target = _mm512_set1_epi64(low);
    for (i, &values) in chunks.iter().enumerate() {
        // SAFETY: the same full packet as in the reduction above.
        let x = unsafe { std::mem::transmute::<[i64; 8], __m512i>(values) };
        let found = _mm512_cmpeq_epi64_mask(x, target) & mask8(Some(mask), i);
        if found != 0 {
            return Some(i * 8 + found.trailing_zeros() as usize);
        }
    }
    tail.iter()
        .zip(&mask[offset..])
        .position(|(&id, &keep)| id == low && keep != 0)
        .map(|i| offset + i)
}
