//! Eight independent Cartesian membership queries. Preserve short-circuit
//! semantics with a lane mask. Boundaries use the same guarded predicates
//! as a single point and only uncertain lanes need exact arithmetic.
use super::{Region, Shape, Translation, extra_size};
use crate::avx512::{Avx512, lanes, vector, xyz8};
use crate::spatial::wide::{Triple, broadcast, bytes, dot, sub};
use crate::{Cell, Result, Vec3};
use std::arch::x86_64::*;

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn select(
    _: Avx512,
    region: &Region,
    p: &[Vec3],
    cell: &Cell,
    out: &mut [u8],
) -> Result<usize> {
    let chunks = out.as_chunks_mut::<8>().0;
    for (q, dst) in p.as_chunks::<8>().0.iter().zip(chunks.iter_mut()) {
        *dst = bytes(test(region, xyz8(q), cell, 0xff, None)?);
    }
    Ok(chunks.len() * 8)
}

#[cold]
fn exact(
    region: &Region,
    p: Triple,
    cell: &Cell,
    mut active: u8,
    shift: Option<&Translation<Triple>>,
) -> Result<u8> {
    let mut matched = 0;
    while active != 0 {
        let i = active.trailing_zeros() as usize;
        active &= active - 1;
        let lane = |t: Triple| t.map(|x| lanes(x)[i]);
        let translated = shift.map(|s| Translation {
            point: lane(s.point),
            image: lane(s.image),
        });
        if region.at(lane(p), cell, translated.as_ref())? {
            matched |= 1 << i;
        }
    }
    Ok(matched)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn test(
    region: &Region,
    p: Triple,
    cell: &Cell,
    active: u8,
    shift: Option<&Translation<Triple>>,
) -> Result<u8> {
    use Shape::*;
    if active == 0 {
        return Ok(0);
    }
    let v = _mm512_set1_pd;
    let translated = shift.is_some();
    let operand = |r: &Region, bits| test(r, p, cell, bits, shift);
    let le = |x, y| _mm512_cmp_pd_mask::<_CMP_LE_OQ>(x, y);
    let between = |x| le(v(0.), x) & le(x, v(1.));
    let offset = |c| sub(p, broadcast(c));
    let guarded = |bits: u8, clear: u8| -> Result<u8> {
        let uncertain = active & !clear;
        if uncertain == 0 {
            Ok(bits)
        } else {
            Ok((bits & clear) | exact(region, p, cell, uncertain, shift)?)
        }
    };
    let away = |x, tol| _mm512_cmp_pd_mask::<_CMP_GT_OQ>(_mm512_abs_pd(x), tol);
    let bits = match &region.shape {
        Block => {
            let b = region.bounds;
            let inside = (0..3).fold(active, |m, k| {
                m & le(v(b.lo[k]), p[k]) & le(p[k], v(b.hi[k]))
            });
            if translated && inside != 0 {
                let edge = (0..3).fold(0, |m, k| {
                    m | _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(p[k], v(b.lo[k]))
                        | _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(p[k], v(b.hi[k]))
                });
                guarded(inside, !(inside & edge))?
            } else {
                inside
            }
        }
        Sphere(c, r) => {
            let d = offset(*c);
            let d2 = dot(d, d);
            let r2 = v(r * r);
            guarded(
                le(d2, r2),
                away(
                    _mm512_sub_pd(d2, r2),
                    v(super::sphere_error(translated, *c, r * r)),
                ),
            )?
        }
        Ellipsoid(c, axes) => {
            let d = offset(*c);
            let u = std::array::from_fn(|a| _mm512_div_pd(d[a], v(axes[a])));
            let norm = dot(u, u);
            guarded(
                le(norm, v(1.)),
                away(
                    _mm512_sub_pd(norm, v(1.)),
                    v(super::ellipsoid_error(translated, *c, *axes)),
                ),
            )?
        }
        Frustum {
            base,
            axis,
            start,
            end,
            ..
        } => {
            let d = offset(*base);
            let dir = broadcast(*axis);
            let length2 = crate::geometry::dot(*axis, *axis);
            let u = dot(d, dir);
            let t = _mm512_div_pd(u, v(length2));
            let radial = sub(d, dir.map(|x| _mm512_mul_pd(x, t)));
            let r = _mm512_add_pd(
                _mm512_mul_pd(_mm512_sub_pd(v(1.), t), v(*start)),
                _mm512_mul_pd(t, v(*end)),
            );
            let margin = _mm512_sub_pd(_mm512_mul_pd(r, r), dot(radial, radial));
            let guard = super::frustum_guard(length2, *start, *end);
            let tol = _mm512_add_pd(
                v(f64::MIN_POSITIVE),
                _mm512_mul_pd(
                    v(guard),
                    _mm512_add_pd(v(length2 + extra_size(translated, *base, *base)), dot(d, d)),
                ),
            );
            let clear = away(u, tol) & away(_mm512_sub_pd(v(length2), u), tol) & away(margin, tol);
            guarded(le(v(0.), u) & le(u, v(length2)) & le(v(0.), margin), clear)?
        }
        Plane(c, normal) => {
            let d = offset(*c);
            let proj = dot(d, broadcast(*normal));
            let size = _mm512_add_pd(
                dot(d.map(|x| _mm512_abs_pd(x)), broadcast(normal.map(f64::abs))),
                v(extra_size(translated, *c, *normal)),
            );
            let tol = _mm512_add_pd(
                v(f64::MIN_POSITIVE),
                _mm512_mul_pd(v(8. * f64::EPSILON), size),
            );
            guarded(le(v(0.), proj), away(proj, tol))?
        }
        Prism(c, axes) => {
            let d = offset(*c);
            let mut inside = active;
            let mut uncertain = 0;
            for row in axes.reciprocal {
                let t = dot(d, broadcast(row));
                let size = dot(d.map(|x| _mm512_abs_pd(x)), broadcast(row.map(f64::abs)));
                let error = _mm512_mul_pd(
                    v(16. * f64::EPSILON),
                    _mm512_add_pd(v(1. + extra_size(translated, *c, row)), size),
                );
                let distance =
                    _mm512_min_pd(_mm512_abs_pd(t), _mm512_abs_pd(_mm512_sub_pd(v(1.), t)));
                uncertain |= active & _mm512_cmp_pd_mask::<_CMP_NGT_UQ>(distance, error);
                inside &= between(t);
            }
            guarded(inside, !uncertain)?
        }
        Union(pair) => {
            let a = operand(&pair.0, active)?;
            a | operand(&pair.1, active & !a)?
        }
        Intersect(pair) => operand(&pair.1, operand(&pair.0, active)?)?,
        Difference(pair) => {
            let a = operand(&pair.0, active)?;
            a & !operand(&pair.1, a)?
        }
        Complement(inner) => !operand(inner, active)?,
        Periodic(base) => repeated(region, base, shift.map_or(p, |s| s.point), cell, active)?,
    };
    Ok(bits & active)
}

// Enumerate the slab bounds independently in each lane. The padding
// is a conservative common maximum, used only to generate candidates.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn repeated(region: &Region, base: &Region, p: Triple, cell: &Cell, active: u8) -> Result<u8> {
    let v = _mm512_set1_pd;
    let le = |x, y| _mm512_cmp_pd_mask::<_CMP_LE_OQ>(x, y);
    let next = |x| _mm512_add_pd(x, v(1.));
    let half = crate::geometry::mul(crate::geometry::sub(base.bounds.hi, base.bounds.lo), 0.5);
    let mid = crate::geometry::add(base.bounds.lo, half);
    let d = sub(broadcast(mid), p);
    let extent = cell
        .reciprocal
        .map(|row| crate::geometry::dot(row.map(f64::abs), half));
    let bound = d.map(|x| _mm512_mask_reduce_max_pd(active, _mm512_abs_pd(x)));
    let (size, residual) = cell.image_bounds(bound);
    let padding =
        (size + extent.into_iter().fold(0., f64::max) + 1.) * (32. * f64::EPSILON + 4. * residual);
    let budget = extent
        .map(|e| (2. * (e + padding)).floor() + 1.)
        .into_iter()
        .product::<f64>();
    if !padding.is_finite() || size > 4.5e15 || residual >= 0.5 || budget >= 10_000_000. {
        return exact(region, p, cell, active, None);
    }
    let range = |a: usize| {
        let c = dot(d, broadcast(cell.reciprocal[a]));
        let lo = _mm512_sub_pd(_mm512_sub_pd(c, v(extent[a])), v(padding));
        let hi = _mm512_add_pd(_mm512_add_pd(c, v(extent[a])), v(padding));
        (
            _mm512_roundscale_pd::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(lo),
            _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(hi),
        )
    };
    let (mut a, hi_a) = range(0);
    let (lo_b, hi_b) = range(1);
    let (lo_c, hi_c) = range(2);
    let h = cell.vectors();
    let diagonal = matches!(h, [[_, 0., 0.], [0., _, 0.], [0., 0., _]]);
    let mut found = 0;
    while active & !found & le(a, hi_a) != 0 {
        let a_mask = active & le(a, hi_a);
        let mut b = lo_b;
        while a_mask & !found & le(b, hi_b) != 0 {
            let b_mask = a_mask & le(b, hi_b);
            let mut c = lo_c;
            while b_mask & !found & le(c, hi_c) != 0 {
                let enabled = b_mask & !found & le(c, hi_c);
                let image = [a, b, c];
                let q = if diagonal {
                    std::array::from_fn(|k| _mm512_fmadd_pd(image[k], v(h[k][k]), p[k]))
                } else {
                    let mut q = p.map(lanes);
                    let mut remaining = enabled;
                    while remaining != 0 {
                        let j = remaining.trailing_zeros() as usize;
                        remaining &= remaining - 1;
                        let offset = image.map(|x| lanes(x)[j]);
                        if offset != [0.; 3] {
                            let exact =
                                crate::exact::translated(p.map(|x| lanes(x)[j]), offset, &h);
                            for k in 0..3 {
                                q[k][j] = exact[k];
                            }
                        }
                    }
                    q.map(vector)
                };
                found |= test(
                    base,
                    q,
                    cell,
                    enabled,
                    Some(&Translation { point: p, image }),
                )?;
                c = next(c);
            }
            b = next(b);
        }
        a = next(a);
    }
    Ok(found)
}
