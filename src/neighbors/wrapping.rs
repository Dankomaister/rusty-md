//! Bin the primary atoms eight at a time. Use the same multiplication
//! and addition order as scalar geometry. For distant owners, restore
//! the nearest representable home position before expanding images.
use super::{Bins, Cell, Grid, Neighbors, Point, Vec3};
use crate::avx512::{Avx512, V, ZERO, vector, xyz};
use crate::exact::TranslationGrid;
use crate::{Result, invalid};
use std::arch::x86_64::*;

// Load eight triples from adjacent xyz records.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn read(p: &[Vec3; 8]) -> [V; 3] {
    // SAFETY: [Vec3;8] and [[f64;8];3] have the same elements and alignment.
    let rows = unsafe { std::mem::transmute::<[Vec3; 8], [[f64; 8]; 3]>(*p) };
    xyz(rows.map(vector))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn points([x, y, z]: [V; 3]) -> [Point; 8] {
    let interleave = |a, b| {
        let first = _mm512_maskz_permutex2var_pd(
            0x77,
            x,
            _mm512_setr_epi64(a, 8 + a, a, 0, b, 8 + b, b, 0),
            y,
        );
        _mm512_mask_permutexvar_pd(
            first,
            0x44,
            _mm512_setr_epi64(a, 8 + a, a, 0, b, 8 + b, b, 0),
            z,
        )
    };
    let out = [
        interleave(0, 1),
        interleave(2, 3),
        interleave(4, 5),
        interleave(6, 7),
    ];
    // SAFETY: Every Point is four initialized f64, including zero padding.
    unsafe { std::mem::transmute::<[V; 4], [Point; 8]>(out) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn triples([x, y, z]: [V; 3]) -> [Vec3; 8] {
    let move_z = |idx, m| {
        let xy = _mm512_permutex2var_pd(x, idx, y);
        _mm512_mask_permutexvar_pd(xy, m, idx, z)
    };
    let out = [
        move_z(_mm512_setr_epi64(0, 8, 0, 1, 9, 1, 2, 10), 0x24),
        move_z(_mm512_setr_epi64(2, 3, 11, 3, 4, 12, 4, 5), 0x49),
        move_z(_mm512_setr_epi64(13, 5, 6, 14, 6, 7, 15, 7), 0x92),
    ];
    // SAFETY: Contiguous xyz triples occupy exactly three SIMD registers.
    unsafe { std::mem::transmute::<[V; 3], [Vec3; 8]>(out) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn dot([x, y, z]: [V; 3], [a, b, c]: Vec3) -> V {
    let splat = _mm512_set1_pd;
    // Keep the scalar order, including rounding every product.
    _mm512_add_pd(
        _mm512_add_pd(_mm512_mul_pd(x, splat(a)), _mm512_mul_pd(y, splat(b))),
        _mm512_mul_pd(z, splat(c)),
    )
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn primary(
    _: Avx512,
    list: &mut Neighbors,
    bins: &mut Bins,
    grid: &Grid,
    cell: &Cell,
) -> Result<bool> {
    let mut rebase = 0;
    let h = cell.vectors();
    let count = list.reference.len() / 8;
    let pos = list.reference.as_chunks::<8>().0;
    let indices = list.images.as_chunks_mut::<8>().0;
    let coords = list.coords.as_chunks_mut::<8>().0;
    let shifts = list.shifts.as_chunks_mut::<8>().0;
    let wrapped = bins.wrapped.as_chunks_mut::<8>().0;
    assert!(
        indices.len() == count
            && coords.len() == count
            && shifts.len() == count
            && wrapped.len() == count
    );
    for j in 0..count {
        let p = read(&pos[j]);
        let frac = cell.reciprocal.map(|row| dot(p, row));
        // NaN on any axis must also make this invalid.
        let mut valid = 0xff;
        let mut wrap = [ZERO; 3];
        let mut active = 0;
        for a in 0..3 {
            valid &=
                _mm512_cmp_pd_mask::<_CMP_LE_OQ>(_mm512_abs_pd(frac[a]), _mm512_set1_pd(4.5e15));
            wrap[a] =
                _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(frac[a]);
            active |= _mm512_cmp_pd_mask::<_CMP_NEQ_OQ>(wrap[a], ZERO);
        }
        if valid != 0xff {
            return invalid("position is outside representable periodic image range");
        }
        let unit = if active == 0 {
            indices[j] = [[0.; 3]; 8];
            coords[j] = points(p);
            shifts[j] = [Point([0.; 4]); 8];
            frac
        } else {
            for w in wrap {
                rebase |= _mm512_cmp_pd_mask::<_CMP_GT_OQ>(_mm512_abs_pd(w), _mm512_set1_pd(1.));
            }
            let image =
                wrap.map(|w| _mm512_maskz_mov_pd(active, _mm512_xor_pd(_mm512_set1_pd(-0.), w)));
            let shift = std::array::from_fn(|a| {
                _mm512_maskz_mov_pd(active, dot(image, [h[0][a], h[1][a], h[2][a]]))
            });
            indices[j] = triples(image);
            coords[j] = points(std::array::from_fn(|a| _mm512_add_pd(p[a], shift[a])));
            shifts[j] = points(shift);
            std::array::from_fn(|a| _mm512_mask_sub_pd(frac[a], active, frac[a], wrap[a]))
        };
        wrapped[j] = triples(unit);
        let v = _mm512_set1_epi64;
        let mut index = _mm512_setzero_si512();
        for (a, value) in unit.into_iter().enumerate() {
            let scaled = _mm512_mul_pd(value, _mm512_set1_pd(grid.scale[a]));
            let home = _mm512_min_epi64(
                _mm512_add_epi64(_mm512_cvttpd_epi64(scaled), v(1)),
                v(grid.dims[a] as i64 - 2),
            );
            index = _mm512_add_epi64(home, _mm512_mullo_epi64(index, v(grid.dims[a] as i64)));
        }
        // SAFETY: A packed index fits into an unsigned machine word on x86-64.
        for id in unsafe { std::mem::transmute::<__m512i, [usize; 8]>(index) } {
            bins.bin.push(id);
            bins.offsets[id] += 1;
        }
    }
    Ok(rebase != 0)
}

// Compute x + n H in units of the common binary grid. All operations
// on integers are exact modulo 2^64. The grid bounds |H| by 2^61 units.
// With |n| < 2^42 and a significand shift of at most 50, each term has
// magnitude below 2^103 units. Even intermediate sums are below 2^106.
// The grid unit is normal and at most 2^900, so products and sums
// stay finite. The combined rounding error in the original three
// products and three additions is under 2^58 units, even if they cancel.
// Thus an approximate result smaller than 2^62 units guarantees that
// the exact signed result fits in i64. Convert to f64 only at the end.
// On any failed bound the caller restores the whole block another way.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn translated(p: [V; 3], s: [V; 3], approx: &[Point; 8], grid: &TranslationGrid) -> Option<[V; 3]> {
    let v = _mm512_set1_epi64;
    let m = _mm512_set1_pd;
    // SAFETY: Each Point contains four initialized doubles.
    let coarse = unsafe { std::mem::transmute::<[Point; 8], [V; 4]>(*approx) };
    let mut valid = 0xff;
    for q in coarse {
        valid &=
            _mm512_cmp_pd_mask::<_CMP_LT_OQ>(_mm512_abs_pd(q), m((1u64 << 62) as f64 * grid.unit));
    }
    let mut n = [_mm512_setzero_si512(); 3];
    for k in 0..3 {
        valid &= _mm512_cmp_pd_mask::<_CMP_LT_OQ>(_mm512_abs_pd(s[k]), m((1u64 << 42) as f64));
        n[k] = _mm512_cvttpd_epi64(s[k]);
    }
    let mut result = [ZERO; 3];
    for a in 0..3 {
        let abs = _mm512_castpd_si512(_mm512_abs_pd(p[a]));
        let shift = _mm512_sub_epi64(_mm512_srli_epi64::<52>(abs), v(i64::from(grid.low)));
        valid &= _mm512_cmple_epu64_mask(shift, v(50)) | _mm512_cmpeq_epi64_mask(abs, v(0));
        let mantissa = _mm512_or_epi64(_mm512_and_epi64(abs, v((1 << 52) - 1)), v(1 << 52));
        // Shift >=64 gives zero, as required for p == 0.
        let mag = _mm512_sllv_epi64(mantissa, shift);
        let sign = _mm512_movepi64_mask(_mm512_castpd_si512(p[a]));
        let mut total = _mm512_mask_sub_epi64(mag, sign, _mm512_setzero_si512(), mag);
        for (k, &image) in n.iter().enumerate() {
            total = _mm512_add_epi64(total, _mm512_mullo_epi64(image, v(grid.h[k][a])));
        }
        result[a] = _mm512_mul_pd(_mm512_cvtepi64_pd(total), m(grid.unit));
    }
    (valid == 0xff).then_some(result)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn restore(
    _: Avx512,
    xyzs: &[Vec3],
    images: &[Vec3],
    dst: &mut [Point],
    cell: &crate::Tensor,
    grid: Option<&TranslationGrid>,
) -> (usize, f64) {
    let axial = matches!(*cell, [[_, 0., 0.], [0., _, 0.], [0., 0., _]]);
    let grid = grid.filter(|g| g.unit <= 2.0_f64.powi(900));
    if grid.is_none() && !axial {
        return (0, 0.);
    }
    let mut high = ZERO;
    let mut count = 0;
    for ((pos, im), out) in xyzs
        .as_chunks::<8>()
        .0
        .iter()
        .zip(images.as_chunks::<8>().0)
        .zip(dst.as_chunks_mut::<8>().0)
    {
        let x = read(pos);
        let s = read(im);
        let values = if let Some(g) = grid {
            if let Some(local) = translated(x, s, out, g) {
                local
            } else {
                let local = std::array::from_fn(|i| {
                    g.translate(pos[i], im[i])
                        .unwrap_or_else(|| crate::exact::translated(pos[i], im[i], cell))
                });
                read(&local)
            }
        } else {
            std::array::from_fn(|a| _mm512_fmadd_pd(s[a], _mm512_set1_pd(cell[a][a]), x[a]))
        };
        *out = points(values);
        for a in values {
            high = _mm512_max_pd(high, _mm512_abs_pd(a));
        }
        count += 8;
    }
    (count, _mm512_reduce_max_pd(high))
}

#[cfg(test)]
#[test]
fn modular_exact_and_fallback() {
    use crate::geometry::{add, sub};
    let Some(cpu) = Avx512::detect() else { return };
    let mut random = crate::random::Stream::new(120, 661);
    let mut blocks = 0;
    for h in [
        [[8., 0., 0.], [0., 11., 0.], [0., 0., 13.]],
        [
            [11.14159, -4.1, 0.],
            [0.2, 12.275, 0.43],
            [3.1, -0.8, 14.01],
        ],
        [[8., -0.18, 1.], [2.5, 9.1, 1.3], [2.1, 0., 3.7]],
        [[90., -17.5, 0.], [88., 184., -11.], [24., -31., 193.]],
        [[11., 5.2e-6, 1.], [2.5, 8.25, 1.3], [2.1, 0., 3.7]],
    ] {
        let cell = crate::Cell::new(h).unwrap();
        let grid = TranslationGrid::new(&h);
        for power in 0..53 {
            for k in 0..48 {
                let mut images = std::array::from_fn::<_, 8, _>(|_| {
                    std::array::from_fn(|_| {
                        (random.normal().clamp(-1., 1.) * 2.0_f64.powi(power)).trunc()
                    })
                });
                let mut x = images.map(|n| {
                    sub(
                        cell.cartesian(std::array::from_fn(|_| random.normal())),
                        cell.cartesian(n),
                    )
                });
                match k % 9 {
                    0 => x[k % 8][k % 3] = 0.,
                    1 => x[k % 8][k % 3] = -0.,
                    2 => x[k % 8][k % 3] = f64::from_bits(1),
                    3 => x[k % 8][k % 3] = 2.0_f64.powi(200),
                    4 => images[k % 8][k % 3] = ((1_i64 << 42) - 1) as f64,
                    _ => {}
                }
                let mut approx = std::array::from_fn::<_, 8, _>(|i| {
                    Point::from(add(x[i], cell.cartesian(images[i])))
                });
                // SAFETY: detection was successful.
                let (n, d) = unsafe { restore(cpu, &x, &images, &mut approx, &h, grid.as_ref()) };
                if n == 0 {
                    assert!(grid.is_none());
                    continue;
                }
                assert_eq!(n, 8);
                let mut m: f64 = 0.;
                for i in 0..8 {
                    let expected = crate::exact::reference_point(x[i], images[i], &h);
                    assert_eq!(expected, approx[i].0[..3]);
                    for v in expected {
                        m = m.max(v.abs());
                    }
                }
                assert_eq!(m, d);
                blocks += 1;
            }
        }
    }
    assert!(blocks > 6000, "{blocks}");
    eprintln!("checked {blocks} blocks");
}

#[cfg(test)]
#[test]
fn narrow_grid_guards() {
    use crate::avx512::lanes;
    let Some(_) = Avx512::detect() else { return };
    let cell = crate::Cell::new([[1., 0., 0.], [0.5, 1., 0.], [0., 0.5, 1.]]).unwrap();
    let h = cell.vectors();
    let grid = TranslationGrid::new(&h).unwrap();
    assert_eq!(grid.unit, 2f64.powi(-60));
    let check = |x: Vec3, image: Vec3, want: bool| {
        let p = std::array::from_fn(|i| if i < 7 { [0.; 3] } else { x });
        let s = std::array::from_fn(|i| if i < 7 { [0.; 3] } else { image });
        let coarse =
            std::array::from_fn(|i| Point::from(crate::geometry::add(p[i], cell.cartesian(s[i]))));
        // SAFETY: detection was successful, the coarse sum and grid use
        // this cell and these original inputs, and the grid unit is normal.
        let result = unsafe { translated(read(&p), read(&s), &coarse, &grid) };
        assert_eq!(result.is_some(), want);
        if let Some(q) = result {
            let actual = q.map(|v| lanes(v)[7]);
            assert_eq!(actual, crate::exact::reference_point(x, image, &h));
        }
    };
    let limit = (1u64 << 42) as f64;
    let n = limit - 1.;
    let just_inside = f64::from_bits(4f64.to_bits() - 1);
    // Coefficients and unwrapped positions can wrap the 64-bit
    // accumulator many times yet give a small exact home coordinate.
    for sign in [-1., 1.] {
        check([sign * (3.25 - n), 0., -0.], [sign * n, 0., 0.], true);
        check([sign * just_inside, 0., 0.], [0.; 3], true);
        check([sign * 4., 0., 0.], [0.; 3], false);
        check([-sign * limit, 0., 0.], [sign * limit, 0., 0.], false);
        check([sign * 2f64.powi(-8), 0., 0.], [0.; 3], true);
        check([sign * 2f64.powi(-9), 0., 0.], [0.; 3], false);
    }
}
