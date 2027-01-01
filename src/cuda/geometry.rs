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

// Magnitudes have the same ordering as their unsigned encodings.
// Keep the maximum and cutoff comparisons off the FP64 units.
#[inline(always)]
fn magnitude_bits(x: Vec3) -> u64 {
    x[0].abs()
        .to_bits()
        .max(x[1].abs().to_bits())
        .max(x[2].abs().to_bits())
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
    let mut c = lattice(h);
    c.shifts = v.cell.get(0).shifts;
    if v.model.family != 2 {
        prepare_translations(&c);
    }
    configure_search(v, c, cutoff);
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

/// Bounds for Cartesian screening, before computing the inverse or
/// narrowing the diagonal case to a single image. The integer oracle
/// also exercises this step for arbitrary, possibly singular lattices.
pub(super) fn screen_cell(h: Tensor) -> (Cell, Vec3) {
    let extent = add(abs(h[0]), add(abs(h[1]), abs(h[2])));
    let mut cell = Cell {
        h,
        width: maxabs(extent),
        minimum: f64::INFINITY,
        diagonal: 1,
        ..Cell::default()
    };
    for (i, basis) in h.iter().enumerate() {
        for (j, &x) in basis.iter().enumerate() {
            if x != 0. {
                if i != j {
                    cell.diagonal = 0;
                }
                cell.minimum = cell.minimum.min(x.abs());
            }
        }
    }
    cell.single = cell.diagonal;
    (cell, extent)
}

pub(super) fn lattice(h: Tensor) -> Cell {
    let cof = [cross(h[1], h[2]), cross(h[2], h[0]), cross(h[0], h[1])];
    let det = dot(h[0], cof[0]);
    let (mut cell, extent) = screen_cell(h);
    cell.volume = det.abs();
    for (i, &cofactor) in cof.iter().enumerate() {
        let row = mul(cofactor, 1. / det);
        let mut residual = 0.;
        for (j, &basis) in h.iter().enumerate() {
            residual += (dot(basis, row) - if i == j { 1. } else { 0. }).abs();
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
    if cell.diagonal != 0 {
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

/// A bounded displacement from integral image components in -1..=1.
/// The caller checks cell shape and maximum period separately.
#[inline(always)]
pub(super) fn small_image(a: Vec3, b: Vec3, image: Vec3) -> bool {
    let bounded = |v: Vec3| {
        let small = |x: f64| (x.abs().to_bits() >> 32) < (1024_f64.to_bits() >> 32);
        small(v[0]) & small(v[1]) & small(v[2])
    };
    let shifts = (image[0].to_bits() | image[1].to_bits() | image[2].to_bits()) << 1;
    bounded(a) & bounded(b) & (shifts <= 1_f64.to_bits() << 1)
}

/// Use the same corrected displacement and squared length for the
/// cutoff comparison and pair law. Retry tiny and ambiguous pairs.
#[inline(always)]
pub(super) fn screen_force(
    cell: &Cell,
    a: Vec3,
    b: Vec3,
    image: Vec3,
    cutoff: f64,
) -> Option<(bool, Vec3, f64)> {
    if (cell.single == 0 && cell.diagonal != 0)
        || cell.width.to_bits() > 1024_f64.to_bits()
        || cell.defect.to_bits() > 1e-10_f64.to_bits()
        || !(0.125_f64.to_bits()..=128_f64.to_bits()).contains(&cutoff.to_bits())
        || !small_image(a, b, image)
    {
        return screen::<true>(cell, a, b, image, cutoff, 0.)
            .map(|(inside, d)| (inside, d, dot(d, d)));
    }

    let shifts = (image[0].to_bits() | image[1].to_bits() | image[2].to_bits()) << 1;
    let d = if cell.diagonal != 0 {
        let d: Vec3 = std::array::from_fn(|k| image[k].mul_add(cell.h[k][k], b[k] - a[k]));
        if shifts == 0 {
            d
        } else {
            // For an accepted single-image displacement the last
            // addition is exact by Sterbenz. Restore the low word
            // of the subtraction only on translated axes.
            std::array::from_fn(|k| {
                if image[k].abs().to_bits() == 0 {
                    d[k]
                } else {
                    d[k] + two_sum(b[k], -a[k]).1
                }
            })
        }
    } else if shifts == 0 {
        sub(b, a)
    } else {
        tilted(cell, a, b, image)?
    };
    // At inputs bounded by 1024 the component error is below 2^-39 Å.
    // Within 129 Å this gives less than 1e-9 Å² error including the
    // dot product. Greater separations exceed the largest cutoff here.
    let d2 = dot(d, d);
    let gap = (-cutoff).mul_add(cutoff, d2);
    if d2.to_bits() < 1e-8_f64.to_bits() || gap.abs().to_bits() <= 1e-8_f64.to_bits() {
        return None;
    }
    Some((gap.is_sign_negative(), d, d2))
}

// Keep the cached translation and its residual off the diagonal path.
#[inline(never)]
fn tilted(cell: &Cell, a: Vec3, b: Vec3, image: Vec3) -> Option<Vec3> {
    // small_image bounds the integer components to -1, 0, 1. Map
    // either signed zero to 0 and use the sign bit for a unit shift.
    let signed = |x: f64| {
        if x.abs().to_bits() == 0 {
            0
        } else {
            ((x.to_bits() as i64 >> 63) as i32) | 1
        }
    };
    let index = 13 + 9 * signed(image[0]) + 3 * signed(image[1]) + signed(image[2]);
    let t = cell.shifts.get(index as usize);
    corrected(cell, a, b, image, 1024., Some(t))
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
/// An outside pair has no usable displacement. Only pair laws
/// instantiate CACHE, which requires a table on skew lattices.
#[inline(always)]
pub(super) fn interaction<const CACHE: bool>(
    cell: &Cell,
    a: Vec3,
    b: Vec3,
    image: Vec3,
    cutoff: f64,
    skin: f64,
) -> (bool, Vec3) {
    if let Some(result) = screen::<CACHE>(cell, a, b, image, cutoff, skin) {
        return result;
    }
    let (ord, accurate) = exact::distance(a, b, image, &cell.h, cutoff, skin);
    (ord.is_lt(), accurate)
}

/// A conclusive answer is identical for the strict and inclusive tests.
/// Check the Cartesian direction too when a force will use it.
#[inline(always)]
pub(super) fn screen<const CACHE: bool>(
    cell: &Cell,
    a: Vec3,
    b: Vec3,
    image: Vec3,
    cutoff: f64,
    skin: f64,
) -> Option<(bool, Vec3)> {
    screen_pair::<true, CACHE>(cell, a, b, image, cutoff, skin)
}

/// List construction only needs the sign of the comparison. The
/// maximum row sum of |H| times max |image| bounds roundoff even for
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
    screen_pair::<false, false>(cell, a, b, image, cutoff, skin).map(|p| p.0)
}

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let high = a + b;
    // FastTwoSum with the larger term first. The rounded high
    // word is unchanged and the low word is the exact residual.
    let (big, small) = if a.abs().to_bits() >= b.abs().to_bits() {
        (a, b)
    } else {
        (b, a)
    };
    (high, small - (high - big))
}

/// Form the high and residual components of every shift with lattice
/// coefficients in {-1, 0, 1}. The origin is handled by subtraction.
pub(super) fn prepare_translations(cell: &Cell) {
    if cell.diagonal != 0 {
        return;
    }
    for i in 0..TRANSLATIONS {
        let mut item = Translation::default();
        let x = (i / 9) as f64 - 1.;
        let y = (i / 3 % 3) as f64 - 1.;
        let z = (i % 3) as f64 - 1.;
        for k in 0..3 {
            let (u, e) = two_sum(x * cell.h[0][k], y * cell.h[1][k]);
            let (high, g) = two_sum(u, z * cell.h[2][k]);
            item.high[k] = high;
            item.low[k] = e + g;
        }
        cell.shifts.set(i, item);
    }
}

// For a translated bond, the sign of the cutoff comparison alone does
// not guarantee an accurate direction or virial. Recover the rounding
// errors of b - a, the three lattice products and their sums. All terms
// lie on one binary grid because image coordinates are integers. When
// each nonzero input is at least bound / 2^42 the grid spacing is at
// least bound / 2^95. The sum of the seven absolute errors is below
// 64 * EPSILON * bound, so every partial error sum fits exactly in 53
// bits. A wider exponent span goes to the integer replay.
#[inline(always)]
fn corrected(
    cell: &Cell,
    a: Vec3,
    b: Vec3,
    image: Vec3,
    bound: f64,
    cached: Option<Translation>,
) -> Option<Vec3> {
    let small = bound / (1_u64 << 42) as f64;
    // Compare positive binary64 encodings in integer registers.
    let tiny = |x: f64| {
        let u = x.abs().to_bits();
        (u != 0) & (u < small.to_bits())
    };
    let mut wide = cell.minimum < small;
    for k in 0..3 {
        wide |= tiny(a[k]) | tiny(b[k]);
    }
    if wide {
        return None;
    }
    let h = &cell.h;
    if let Some(t) = cached {
        return Some(std::array::from_fn(|k| {
            let (s, r) = two_sum(b[k], -a[k]);
            let (high, low) = two_sum(s, t.high[k]);
            high + (r + low + t.low[k])
        }));
    }
    if cell.diagonal != 0 {
        // With one period every nonzero product is exactly ±H.
        // On the other axes a single subtraction already gives the
        // rounded result. Both paths use the exponent guard above.
        if maxabs(image) == 1. {
            return Some(std::array::from_fn(|k| {
                if image[k] == 0. {
                    return b[k] - a[k];
                }
                let (s, r) = two_sum(b[k], -a[k]);
                let (high, low) = two_sum(s, image[k] * h[k][k]);
                high + (r + low)
            }));
        }
        return Some(std::array::from_fn(|k| {
            let (s, r) = two_sum(b[k], -a[k]);
            let p = image[k] * h[k][k];
            let (high, low) = two_sum(s, p);
            high + (r + low + image[k].mul_add(h[k][k], -p))
        }));
    }
    let mut d = [0.; 3];
    for k in 0..3 {
        let (mut high, mut low) = two_sum(b[k], -a[k]);
        for j in 0..3 {
            let n = image[j];
            if n != 0. {
                let x = h[j][k];
                let p = n * x;
                let (s, r) = two_sum(high, p);
                high = s;
                low += r + n.mul_add(x, -p);
            }
        }
        d[k] = high + low;
    }
    Some(d)
}

#[inline(always)]
fn screen_pair<const DISPLACEMENT: bool, const CACHE: bool>(
    cell: &Cell,
    a: Vec3,
    b: Vec3,
    image: Vec3,
    cutoff: f64,
    skin: f64,
) -> Option<(bool, Vec3)> {
    let n = magnitude_bits(image);
    let mut cached = None;
    let d = if n == 0 {
        sub(b, a)
    } else if cell.defect.to_bits() > 1e-10_f64.to_bits() {
        return None;
    } else if CACHE && n == 1_f64.to_bits() && cell.diagonal == 0 {
        // Integral image components in -1..=1 select exactly one slot
        // in 0..27. The setup lane initializes the table before any
        // force launches. Edits and isolated evaluations retain its owner.
        let index = 13. + 9. * image[0] + 3. * image[1] + image[2];
        let t = cell.shifts.get(index as usize);
        cached = Some(t);
        add(sub(b, a), t.high)
    } else {
        shifted(cell, a, b, image)
    };
    let d2 = dot(d, d);
    let r = cutoff + skin;
    let r2 = r * r;
    let bound = if n == 0 {
        r
    } else {
        let shift = cell.width * f64::from_bits(n);
        f64::from_bits(
            magnitude_bits(a)
                .max(magnitude_bits(b))
                .max(r.to_bits())
                .max(shift.to_bits()),
        )
    };
    let e = 32. * f64::EPSILON * bound;
    let guard = (8. * r + 4. * e) * e;
    let bits = d2.to_bits();
    if (d2 - r2).abs().to_bits() <= guard.to_bits()
        || bits <= (16. * e * e).to_bits()
        || !(f64::MIN_POSITIVE.to_bits()..f64::INFINITY.to_bits()).contains(&bits)
    {
        return None;
    }
    // Even a single lattice period can cancel almost all of the high
    // bits of b - a. The cutoff guard does not bound the relative error
    // of a force or virial close to equilibrium.
    let inside = bits < r2.to_bits();
    let d = if DISPLACEMENT && inside && n != 0 {
        if cell.single != 0 && n == 1_f64.to_bits() {
            // Diagonal single-image cells have side lengths exceeding
            // twice this cutoff. An accepted shifted component therefore
            // cancels opposite terms within a factor of two. Sterbenz
            // makes the last addition exact and the shift is just ±H.
            // Only b - a has a rounding error.
            std::array::from_fn(|k| d[k] + two_sum(b[k], -a[k]).1)
        } else {
            corrected(cell, a, b, image, bound, cached)?
        }
    } else {
        d
    };
    Some((inside, d))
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
    // Every finite binary64 coordinate lies on the same integral
    // subnormal grid. At zero skin any nonzero component suffices,
    // even if its square underflows. Signed zeros compare equal.
    if skin == 0. {
        return p != q;
    }
    let s2 = (0.5 * skin).powi(2);
    if (d2 - s2).abs() <= (16. * f64::EPSILON) * s2 || s2 < f64::MIN_POSITIVE {
        return maxabs(d) > 0. && exact::exceeds(p, q, skin);
    }
    d2 > s2
}
