//! Eight atoms span three contiguous registers in xyz order.
//! Leave a trailing group of fewer than eight to the scalar loop.
use super::State;
use crate::avx512::{Avx512, V, ZERO, lanes, vector};
use crate::{Result, Vec3, invalid};
use std::arch::x86_64::*;

// After a threaded force phase, other cores can hold the data needed
// by the integrator. Request cache lines several iterations early.
// An eight-atom block spans three 64-byte chunks, possibly unaligned.
#[inline]
fn hint(block: &[[f64; 8]; 3]) {
    for line in block {
        // SAFETY: the address belongs to a live chunk, and SSE is
        // part of x86-64.
        unsafe {
            _mm_prefetch::<_MM_HINT_ET0>(line.as_ptr().cast());
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn kick(x: V) -> [V; 3] {
    [
        _mm512_permutexvar_pd(_mm512_setr_epi64(0, 0, 0, 1, 1, 1, 2, 2), x),
        _mm512_permutexvar_pd(_mm512_setr_epi64(2, 3, 3, 3, 4, 4, 4, 5), x),
        _mm512_permutexvar_pd(_mm512_setr_epi64(5, 5, 6, 6, 6, 7, 7, 7), x),
    ]
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn norm2(q: [V; 3]) -> V {
    let [x, y, z] = crate::avx512::xyz(q.map(|d| _mm512_mul_pd(d, d)));
    _mm512_add_pd(_mm512_add_pd(x, y), z)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn drift<T: super::Control, const FORCE: bool>(
    _: Avx512,
    s: &mut State,
    reference: &[Vec3],
    scale: f64,
) -> Result<(usize, f64)> {
    let v = _mm512_set1_pd;
    let positions = s.system.positions.as_flattened_mut().as_chunks_mut::<8>().0;
    let velocities = s
        .system
        .velocities
        .as_flattened_mut()
        .as_chunks_mut::<8>()
        .0;
    let forces = s.output.force.as_flattened().as_chunks::<8>().0;
    let start = reference.as_flattened().as_chunks::<8>().0;
    let factors = s.half_kick.as_chunks::<8>().0;
    let mut farthest = ZERO;
    let mut invalid_state = 0;
    const LEAD: usize = 4;

    if s.stats.active_workers > 1 {
        for chunk in positions.as_chunks::<3>().0.iter().take(LEAD) {
            hint(chunk);
        }
    }
    for (i, &k) in factors.iter().enumerate() {
        if s.stats.active_workers > 1
            && let Some(chunk) = positions.as_chunks::<3>().0.get(i + LEAD)
        {
            hint(chunk);
        }
        let mut delta = [ZERO; 3];
        let h = kick(vector(k));
        for j in 0..3 {
            let at = i * 3 + j;
            let mut u = vector(velocities[at]);
            if T::BEFORE {
                u = _mm512_mul_pd(u, v(scale));
            }
            if FORCE {
                u = _mm512_add_pd(u, _mm512_mul_pd(h[j], vector(forces[at])));
            }
            let p = _mm512_add_pd(vector(positions[at]), _mm512_mul_pd(v(s.options.dt), u));
            if T::BEFORE || FORCE {
                velocities[at] = lanes(u);
            }
            positions[at] = lanes(p);
            delta[j] = _mm512_sub_pd(p, vector(start[at]));
        }
        let d2 = norm2(delta);
        invalid_state |= _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(d2, v(f64::MAX));
        farthest = _mm512_max_pd(farthest, d2);
    }
    if invalid_state != 0 {
        return invalid("non-finite displacement during integration");
    }
    Ok((factors.len() * 8, _mm512_reduce_max_pd(farthest)))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn finish<const KINETIC: bool, const FORCE: bool>(
    _: Avx512,
    s: &mut State,
) -> Result<(usize, f64)> {
    let velocities = s
        .system
        .velocities
        .as_flattened_mut()
        .as_chunks_mut::<8>()
        .0;
    let forces = s.output.force.as_flattened().as_chunks::<8>().0;
    let factors = s.half_kick.as_chunks::<8>().0;
    let masses = s.system.masses.as_chunks::<8>().0;
    let mut invalid_state = 0;
    let mut total = ZERO;
    for (i, &k) in factors.iter().enumerate() {
        let mut updated = [ZERO; 3];
        let h = kick(vector(k));
        for j in 0..3 {
            let at = i * 3 + j;
            let mut u = vector(velocities[at]);
            if FORCE {
                u = _mm512_add_pd(u, _mm512_mul_pd(h[j], vector(forces[at])));
                velocities[at] = lanes(u);
            }
            if KINETIC {
                updated[j] = u;
            } else {
                invalid_state |=
                    _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(_mm512_abs_pd(u), _mm512_set1_pd(f64::MAX));
            }
        }
        if KINETIC {
            total = _mm512_add_pd(total, _mm512_mul_pd(vector(masses[i]), norm2(updated)));
        }
    }
    if invalid_state != 0 {
        return invalid("non-finite velocity during integration");
    }
    Ok((factors.len() * 8, _mm512_reduce_add_pd(total)))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn scale(_: Avx512, velocities: &mut [f64], scale: f64) {
    let (main, tail) = velocities.as_chunks_mut::<8>();
    for u in main {
        *u = lanes(_mm512_mul_pd(vector(*u), _mm512_set1_pd(scale)));
    }
    for u in tail {
        *u *= scale;
    }
}
