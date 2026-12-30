//! Conservative fractional slabs, followed by strict Cartesian tests.
//! Reuse the full fixed-point CPU predicates as device functions on
//! ambiguous inputs, including untranslated subnormal coordinates.
use super::storage::*;
use crate::{
    Tensor, Vec3, exact,
    geometry::{INVERSE_PAD, add, cross, dot, mul, sub},
};

#[inline(always)]
pub(super) fn finite(x: Vec3) -> bool {
    x[0].is_finite() && x[1].is_finite() && x[2].is_finite()
}
#[inline(always)]
fn abs(x: Vec3) -> Vec3 {
    [x[0].abs(), x[1].abs(), x[2].abs()]
}

#[inline(always)]
pub(super) fn maxabs(x: Vec3) -> f64 {
    x[0].abs().max(x[1].abs()).max(x[2].abs())
}

#[inline(always)]
pub(super) fn transform(h: &Tensor, x: Vec3) -> Vec3 {
    add(add(mul(h[0], x[0]), mul(h[1], x[1])), mul(h[2], x[2]))
}

#[inline(always)]
pub(super) fn fractional(cell: &Cell, x: Vec3) -> Vec3 {
    [
        dot(cell.inv[0], x),
        dot(cell.inv[1], x),
        dot(cell.inv[2], x),
    ]
}

pub(super) fn prepare(v: &View, a: usize, b: usize, c: usize, cutoff: f64) {
    let old = v.cell.get(0).h;
    let h = [
        mul(old[0], a as f64),
        mul(old[1], b as f64),
        mul(old[2], c as f64),
    ];
    configure_search(v, lattice(h), cutoff);
}

/// Run again in the trial buffers when a new row may enlarge either the
/// image range or the total candidate count. The live configuration
/// cannot be changed by a failed proposal.
pub(super) fn configure_search(v: &View, mut cell: Cell, cutoff: f64) {
    cell.cutoff = cutoff;
    let radius = cutoff + v.skin;
    let mut max_images = 1.;
    for row in cell.inv {
        let width = radius * dot(row, row).sqrt();
        if width >= 0.5 - 16. * f64::EPSILON {
            cell.single = 0;
        }
        if !width.is_finite() || width > 1e5 || width <= 0. {
            v.fail(BAD_CELL);
        }
        max_images *= (2. * width + 2.).ceil();
    }
    if cell.defect >= 1.
        || !cell.volume.is_finite()
        || max_images * v.n as f64 > (1u64 << 27) as f64
    {
        v.fail(BAD_CELL);
    }
    v.cell.set(0, cell);
}

pub(super) fn lattice(h: Tensor) -> Cell {
    let cof = [cross(h[1], h[2]), cross(h[2], h[0]), cross(h[0], h[1])];
    let det = dot(h[0], cof[0]);
    let mut cell = Cell {
        h,
        inv: [[0.; 3]; 3],
        volume: det.abs(),
        defect: 0.,
        single: 1,
        cutoff: 0.,
    };
    let extent = add(abs(h[0]), add(abs(h[1]), abs(h[2])));
    for i in 0..3 {
        let row = mul(cof[i], 1. / det);
        let mut residual = 0.;
        for (j, &basis) in h.iter().enumerate() {
            residual += (dot(basis, row) - if i == j { 1. } else { 0. }).abs();
            if i != j && h[i][j] != 0. {
                cell.single = 0;
            }
        }
        cell.defect = cell
            .defect
            .max(residual + INVERSE_PAD * dot(abs(row), extent));
        cell.inv[i] = row;
    }
    cell
}

#[derive(Clone, Copy)]
pub(super) struct Range {
    pub origin: Vec3,
    pub lo: [i64; 3],
    pub hi: [i64; 3],
}

#[inline(always)]
pub(super) fn distant(cell: &Cell, center: Vec3) -> bool {
    let n = maxabs(center);
    n > 1024. || n * cell.defect > 1e-4
}

/// Find integer translations for b-a. Recenter before taking a slab on
/// large displacements so roundoff never expands a search by many periods.
#[inline(always)]
pub(super) fn images(cell: &Cell, a: Vec3, b: Vec3, radius: f64) -> Range {
    let mut d = sub(b, a);
    let mut center = mul(fractional(cell, d), -1.);
    let mut origin = [0.; 3];
    if distant(cell, center) {
        origin = [center[0].round(), center[1].round(), center[2].round()];
        d = exact::distance(a, b, origin, &cell.h, 0., 0.).1;
        center = mul(fractional(cell, d), -1.);
    }
    slab(cell, d, center, origin, radius)
}

#[inline(always)]
pub(super) fn slab(cell: &Cell, d: Vec3, center: Vec3, origin: Vec3, radius: f64) -> Range {
    let n = maxabs(center);
    let mut w = [0.; 3];
    for (i, width) in w.iter_mut().enumerate() {
        let r = cell.inv[i];
        *width = radius * dot(r, r).sqrt() * (1. + INVERSE_PAD)
            + INVERSE_PAD * (1. + dot(abs(r), abs(d)));
    }
    let pad = (1. + n + maxabs(w)) * cell.defect / (1. - cell.defect);
    let mut result = Range {
        origin,
        lo: [0; 3],
        hi: [0; 3],
    };
    for i in 0..3 {
        result.lo[i] = (center[i] - (w[i] + pad)).ceil() as i64;
        result.hi[i] = (center[i] + (w[i] + pad)).floor() as i64;
    }
    result
}

/// A diagonal cell needs one candidate per axis. The reciprocal product
/// can cross a half period, especially when subtracting a distant replica.
/// Resolve a possible tie in integer coordinates whenever either competing
/// image could be in range. The final Cartesian cutoff remains exact.
#[inline(always)]
pub(super) fn nearest(cell: &Cell, a: Vec3, b: Vec3, radius: f64) -> Vec3 {
    let d = sub(a, b);
    let mut image = [0.; 3];
    for k in 0..3 {
        let q = d[k] * cell.inv[k][k];
        let guess = q.round();
        let lower = 0.5 - (1. + q.abs()) * (INVERSE_PAD + 4. * cell.defect);
        let side = cell.h[k][k];
        image[k] = if (q - guess).abs() >= lower && radius >= lower * side.abs() {
            exact::regions::closest_axis(a[k], b[k], side, guess).1
        } else {
            guess
        };
    }
    image
}

#[inline(always)]
pub(super) fn shifted(cell: &Cell, a: Vec3, b: Vec3, image: Vec3) -> Vec3 {
    if cell.single != 0 {
        return add(
            sub(b, a),
            [
                image[0] * cell.h[0][0],
                image[1] * cell.h[1][1],
                image[2] * cell.h[2][2],
            ],
        );
    }
    add(sub(b, a), transform(&cell.h, image))
}

/// Closed list and distance conditions need only the comparison sign.
#[inline(always)]
pub(super) fn within(cell: &Cell, a: Vec3, b: Vec3, image: Vec3, cutoff: f64, skin: f64) -> bool {
    if let Some(inside) = screen_list(cell, a, b, image, cutoff, skin) {
        return inside;
    }
    !exact::distance(a, b, image, &cell.h, cutoff, skin)
        .0
        .is_gt()
}

/// Resolve the strict interaction cutoff and the force displacement.
/// An outside pair has no usable displacement.
#[inline(always)]
pub(super) fn interaction(
    cell: &Cell,
    a: Vec3,
    b: Vec3,
    image: Vec3,
    cutoff: f64,
    skin: f64,
) -> (bool, Vec3) {
    if let Some(result) = screen(cell, a, b, image, cutoff, skin) {
        return result;
    }
    let (ord, accurate) = exact::distance(a, b, image, &cell.h, cutoff, skin);
    (ord.is_lt(), accurate)
}

/// A conclusive answer is identical for the strict and inclusive tests.
/// Check the Cartesian direction too when a force will use it.
#[inline(always)]
pub(super) fn screen(
    cell: &Cell,
    a: Vec3,
    b: Vec3,
    image: Vec3,
    cutoff: f64,
    skin: f64,
) -> Option<(bool, Vec3)> {
    screen_pair::<true>(cell, a, b, image, cutoff, skin)
}

/// List construction only needs the sign of the comparison. The
/// |H| |image| term bounds rounding in the Cartesian sum even for
/// distant shifts. Leave the accurate displacement to the force pass.
#[inline(always)]
pub(super) fn screen_list(
    cell: &Cell,
    a: Vec3,
    b: Vec3,
    image: Vec3,
    cutoff: f64,
    skin: f64,
) -> Option<bool> {
    screen_pair::<false>(cell, a, b, image, cutoff, skin).map(|p| p.0)
}

#[inline(always)]
fn screen_pair<const DISPLACEMENT: bool>(
    cell: &Cell,
    a: Vec3,
    b: Vec3,
    image: Vec3,
    cutoff: f64,
    skin: f64,
) -> Option<(bool, Vec3)> {
    let n = maxabs(image);
    let d = if n == 0. {
        sub(b, a)
    } else if cell.defect > 1e-10 {
        return None;
    } else {
        shifted(cell, a, b, image)
    };
    let d2 = dot(d, d);
    let r = cutoff + skin;
    let r2 = r * r;
    let bound = if maxabs(image) == 0. {
        r
    } else {
        maxabs(a).max(maxabs(b)).max(r).max(maxabs(transform(
            &[abs(cell.h[0]), abs(cell.h[1]), abs(cell.h[2])],
            abs(image),
        )))
    };
    let e = 32. * f64::EPSILON * bound;
    let guard = (8. * r + 4. * e) * e;
    if (d2 - r2).abs() <= guard || d2 <= 16. * e * e || d2 < f64::MIN_POSITIVE || !d2.is_finite() {
        return None;
    }
    // Even a single lattice period can cancel almost all of the high
    // bits of b - a. The cutoff guard does not bound the relative error
    // of a force or virial close to equilibrium.
    let d = if DISPLACEMENT && d2 < r2 && n != 0. {
        exact::device_displacement(a, b, image, &cell.h)
    } else {
        d
    };
    Some((d2 < r2, d))
}

#[inline(always)]
pub(super) fn moved(v: &View, p: Vec3, q: Vec3) -> bool {
    let d = sub(p, q);
    let d2 = dot(d, d);
    if !d2.is_finite() {
        v.fail(BAD_DISPLACEMENT);
        return false;
    }
    let skin = v.skin;
    let s2 = (0.5 * skin).powi(2);
    if (d2 - s2).abs() <= (16. * f64::EPSILON) * s2 || s2 < f64::MIN_POSITIVE {
        return maxabs(d) > 0. && exact::exceeds(p, q, skin);
    }
    d2 > s2
}
