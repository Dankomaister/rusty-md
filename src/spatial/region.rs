mod enclosure;
mod operands;
#[cfg(target_arch = "x86_64")]
mod packets;
mod sampling;
use crate::geometry::{add, cross, direction, dot, mul, sub};
use crate::{Cell, Error, Result, Tensor, Vec3, exact, invalid, positive, random::Stream};
use operands::Operands;

/// A resolved Cartesian region. Constructors take lengths in Å. Primitives
/// include their boundaries. Boolean operations use ordinary set membership.
/// A single value can be shared by all trials of an insertion event.
#[derive(Clone, Debug)]
pub struct Region {
    shape: Shape,
    bounds: Bounds,
}

#[derive(Clone, Debug)]
enum Shape {
    Block,
    Sphere(Vec3, f64),
    Ellipsoid(Vec3, Vec3),
    Frustum {
        base: Vec3,
        tip: Vec3,
        axis: Vec3,
        start: f64,
        end: f64,
    },
    Plane(Vec3, Vec3),
    Prism(Vec3, Cell, [f64; 2]),
    Union(Operands<(Region, Region)>),
    Intersect(Operands<(Region, Region)>),
    Difference(Operands<(Region, Region)>),
    Complement(Operands<Region>),
    Periodic(Operands<Region>),
}

#[derive(Clone, Copy, Debug)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}

fn combine(a: Vec3, b: Vec3, f: fn(f64, f64) -> f64) -> Vec3 {
    std::array::from_fn(|i| f(a[i], b[i]))
}

fn frustum_guard(v: f64, start: f64, end: f64) -> f64 {
    64. * f64::EPSILON * (1. + (start + end).powi(2) / v)
}

// Most image queries can use the rounded Cartesian point. Carry the
// original terms through Boolean operations for the uncertain faces.
struct Translation<T> {
    point: T,
    image: T,
}

// For q = round(p + image H), the absolute rounding error in q - c
// scales with |q - c| + |c|. The extra term vanishes for an original point.
fn extra_size(translated: bool, c: Vec3, row: Vec3) -> f64 {
    if translated {
        dot(c.map(f64::abs), row.map(f64::abs))
    } else {
        0.
    }
}

fn sphere_error(translated: bool, c: Vec3, radius2: f64) -> f64 {
    16. * f64::EPSILON * (radius2 + extra_size(translated, c, c)) + f64::from_bits(4)
}

#[inline]
fn sphere_contains<'a>(
    p: Vec3,
    c: Vec3,
    r: f64,
    translated: bool,
    precise: impl FnOnce() -> exact::regions::Point<'a>,
) -> bool {
    let d = sub(p, c);
    let d2 = dot(d, d);
    let r2 = r * r;
    if (d2 - r2).abs() <= sphere_error(translated, c, r2) {
        precise().sphere(c, r)
    } else {
        d2 <= r2
    }
}

#[inline]
fn prism_contains<'a>(
    p: Vec3,
    c: Vec3,
    axes: &Cell,
    err: f64,
    precise: impl FnOnce() -> exact::regions::Point<'a>,
) -> bool {
    let d = sub(p, c);
    for row in axes.reciprocal {
        let q = (dot(row, d) - 0.5).abs();
        if q > 0.5 + err {
            return false;
        }
        if q < 0.5 - err {
            continue;
        }
        return precise().prism(c, &axes.vectors());
    }
    true
}

fn ellipsoid_error(translated: bool, c: Vec3, axes: Vec3) -> f64 {
    let extra = if translated {
        let u = std::array::from_fn(|i| c[i] / axes[i]);
        dot(u, u)
    } else {
        0.
    };
    16. * f64::EPSILON * (1. + extra)
}

fn finite(p: Vec3) -> bool {
    p.into_iter().all(f64::is_finite)
}

// Enclose exact sums used to derive candidate boxes. TwoSum gives the
// signed residual, so representable endpoints stay put. Explicit block
// coordinates are also its physical faces and never pass through here.
pub(crate) fn upper_sum(a: f64, b: f64) -> f64 {
    let sum = a + b;
    let v = sum - a;
    let residual = (a - (sum - v)) + (b - v);
    if residual > 0. { sum.next_up() } else { sum }
}

impl Bounds {
    const ALL: Self = Self {
        lo: [f64::NEG_INFINITY; 3],
        hi: [f64::INFINITY; 3],
    };

    fn finite(self) -> bool {
        finite(self.lo) && finite(self.hi)
    }

    fn union(self, b: Self) -> Self {
        Self {
            lo: combine(self.lo, b.lo, f64::min),
            hi: combine(self.hi, b.hi, f64::max),
        }
    }

    fn intersection(self, b: Self) -> Self {
        Self {
            lo: combine(self.lo, b.lo, f64::max),
            hi: combine(self.hi, b.hi, f64::min),
        }
    }

    fn around(center: Vec3, r: Vec3) -> Result<Self> {
        let bounds = Self {
            lo: combine(center, r, |x, r| -upper_sum(-x, r)),
            hi: combine(center, r, upper_sum),
        };
        if !bounds.finite() {
            return invalid("non-finite region extent");
        }
        Ok(bounds)
    }

    // Evaluate the shift to the midpoint as (lo - point) + half in
    // both paths. Forming lo + half first can lose part of the width
    // when the region and point share a large translation. The projection
    // guard already covers rounding on the scale of |d| + half.
    fn slab(self, cell: &Cell) -> Option<(Vec3, Vec3)> {
        let half = mul(sub(self.hi, self.lo), 0.5);
        if half.iter().any(|&r| r < 0.) {
            return None;
        }
        let extent = cell.reciprocal.map(|row| dot(row.map(f64::abs), half));
        Some((half, extent))
    }

    fn contains(self, p: Vec3) -> bool {
        (0..3).all(|k| p[k] >= self.lo[k] && p[k] <= self.hi[k])
    }

    fn widths(self) -> Result<Vec3> {
        let lengths = sub(self.hi, self.lo);
        if !lengths.into_iter().all(positive) || !positive(lengths.into_iter().product()) {
            return invalid("sampling needs a bounded region of positive representable volume");
        }
        Ok(lengths)
    }
}

impl Region {
    const VACANT: Self = Self {
        shape: Shape::Block,
        bounds: Bounds::ALL,
    };

    /// Axis-aligned block between opposite lower and upper corners.
    pub fn block(lo: Vec3, hi: Vec3) -> Result<Self> {
        if !finite(lo) || !finite(hi) || !(0..3).all(|i| lo[i] < hi[i]) {
            return invalid("block needs finite, strictly ordered corners");
        }
        Ok(Self {
            shape: Shape::Block,
            bounds: Bounds { lo, hi },
        })
    }

    /// Solid ball with positive radius.
    pub fn sphere(center: Vec3, radius: f64) -> Result<Self> {
        if !positive(radius) || !positive(radius * radius) {
            return invalid("sphere radius must be positive with a representable square");
        }
        Ok(Self {
            shape: Shape::Sphere(center, radius),
            bounds: Bounds::around(center, [radius; 3])?,
        })
    }

    /// Axis-aligned ellipsoid with three positive semiaxes.
    pub fn ellipsoid(center: Vec3, axes: Vec3) -> Result<Self> {
        if !axes.into_iter().all(positive) {
            return invalid("ellipsoid semiaxes must be positive and finite");
        }
        Ok(Self {
            shape: Shape::Ellipsoid(center, axes),
            bounds: Bounds::around(center, axes)?,
        })
    }

    /// Closed cone or frustum between two circular end faces. At most one
    /// end radius may be zero. The axis need not be parallel to a cell edge.
    pub fn cone(base: Vec3, tip: Vec3, start: f64, end: f64) -> Result<Self> {
        let axis = sub(tip, base);
        if !positive(dot(axis, axis)) || start < 0. || end < 0. || !positive(start + end) {
            return invalid(
                "cone needs distinct endpoints and nonnegative radii, at least one positive",
            );
        }
        // Each end disk fits in the box around its circumscribed ball.
        let bounds = Bounds::around(base, [start; 3])?.union(Bounds::around(tip, [end; 3])?);
        Ok(Self {
            shape: Shape::Frustum {
                base,
                tip,
                axis,
                start,
                end,
            },
            bounds,
        })
    }

    /// Finite cylinder between two circular end faces.
    pub fn cylinder(base: Vec3, tip: Vec3, radius: f64) -> Result<Self> {
        Self::cone(base, tip, radius, radius)
    }

    /// Half-space (p − point) · normal ≥ 0.
    pub fn plane(point: Vec3, normal: Vec3) -> Result<Self> {
        if !finite(point) || !positive(dot(normal, normal)) {
            return invalid("plane needs a finite point and a nonzero finite normal");
        }
        let mut bounds = Bounds::ALL;
        for i in 0..3 {
            if normal[(i + 1) % 3] == 0. && normal[(i + 2) % 3] == 0. {
                if normal[i] > 0. {
                    bounds.lo[i] = point[i];
                } else {
                    bounds.hi[i] = point[i];
                }
            }
        }
        Ok(Self {
            shape: Shape::Plane(point, normal),
            bounds,
        })
    }

    /// Parallelepiped with one vertex at origin and three independent edge
    /// vectors as rows. Both lattice orientations are allowed.
    pub fn prism(origin: Vec3, edges: Tensor) -> Result<Self> {
        let basis = Cell::new(edges)?;
        let mut bounds = Bounds {
            lo: origin,
            hi: origin,
        };
        for edge in edges {
            bounds.lo = combine(bounds.lo, edge, |x, e| -upper_sum(-x, (-e).max(0.)));
            bounds.hi = combine(bounds.hi, edge, |x, e| upper_sum(x, e.max(0.)));
        }
        if !bounds.finite() {
            return invalid("non-finite prism extent");
        }
        // For exact fractional coordinates q and the stored inverse B,
        // B(p-origin)-q = (BA-I)q. Include the rounded projection and,
        // for translated points, the rounding of p near a large origin.
        // With guard <= 1/4, any possible inside answer has |B d| <= 1.25
        // and hence |q|_inf < 2. A more distant point cannot be inside.
        let (size, defect) = basis.image_bounds(origin.map(f64::abs));
        let guard = [1., size].map(|extra| {
            let error = 4. * defect + crate::geometry::INVERSE_PAD * extra;
            if error <= 0.25 { error } else { f64::INFINITY }
        });
        Ok(Self {
            shape: Shape::Prism(origin, basis, guard),
            bounds,
        })
    }

    /// The union contains the overlap only once.
    pub fn union(self, other: Self) -> Self {
        Self {
            bounds: self.bounds.union(other.bounds),
            shape: Shape::Union(Operands::fixed((self, other))),
        }
    }

    /// Points in both operands.
    pub fn intersect(self, other: Self) -> Self {
        Self {
            bounds: self.bounds.intersection(other.bounds),
            shape: Shape::Intersect(Operands::fixed((self, other))),
        }
    }

    /// Points in this region and outside the second, excluding its boundary.
    pub fn difference(self, other: Self) -> Self {
        Self {
            bounds: self.bounds,
            shape: Shape::Difference(Operands::fixed((self, other))),
        }
    }

    /// Set complement in all of space.
    pub fn complement(self) -> Self {
        if let Shape::Complement(inner) = &self.shape {
            return (**inner).clone();
        }
        Self {
            bounds: Bounds::ALL,
            shape: Shape::Complement(Operands::fixed(self)),
        }
    }

    /// Repeat a bounded region with every lattice translation. Membership
    /// tests include all images, even in tilted cells and where copies overlap.
    pub fn periodic(self) -> Result<Self> {
        Ok(Self {
            bounds: Bounds::ALL,
            shape: Shape::Periodic(Operands::fixed(
                self.bounded(&mut enclosure::Projection::default())?,
            )),
        })
    }

    fn bounded(mut self, work: &mut enclosure::Projection) -> Result<Self> {
        if !self.bounds.finite() {
            self.bounds = self.enclosure(work)?;
        }
        if !self.bounds.finite() {
            return invalid("periodic repetition requires a bounded region");
        }
        Ok(self)
    }

    /// Center and radius of a resolved spherical primitive, if applicable.
    pub fn sphere_parameters(&self) -> Option<(Vec3, f64)> {
        match &self.shape {
            Shape::Sphere(c, r) => Some((*c, *r)),
            Shape::Periodic(base) => base.sphere_parameters(),
            _ => None,
        }
    }

    pub(super) fn select(&self, state: super::SpatialState<'_>, out: &mut [u8]) -> Result<()> {
        use crate::simulation::Cpu;
        let s = state.system();
        let cpu = state.cpu();
        let weight = match self.shape {
            Shape::Block | Shape::Sphere(..) | Shape::Plane(..) => 1,
            Shape::Periodic(..) => 32,
            _ => 4,
        };
        let work = out.len().saturating_mul(weight);
        state.select_rows(out, work, |first, rows| {
            let positions = &s.positions[first..first + rows.len()];
            let done = match cpu {
                Cpu::Portable => 0,
                #[cfg(target_arch = "x86_64")]
                Cpu::Wide(token) => {
                    // SAFETY: token certifies the selected ISA.
                    unsafe { packets::select(token, self, positions, &s.cell, rows)? }
                }
            };
            // Hoist the shape and fixed bounds out of simple scans. These
            // rows are unshifted, including the tail of a wide packet pass.
            let points = rows[done..].iter_mut().zip(&positions[done..]);
            match self.shape {
                Shape::Block => {
                    for (dst, &p) in points {
                        *dst = u8::from(self.bounds.contains(p));
                    }
                }
                Shape::Sphere(c, r) => {
                    for (dst, &p) in points {
                        *dst =
                            u8::from(sphere_contains(p, c, r, false, || exact::regions::Point {
                                p,
                                image: [0.; 3],
                                cell: &s.cell,
                            }));
                    }
                }
                Shape::Prism(c, ref axes, guard) => {
                    for (dst, &p) in points {
                        *dst = u8::from(prism_contains(p, c, axes, guard[0], || {
                            exact::regions::Point {
                                p,
                                image: [0.; 3],
                                cell: &s.cell,
                            }
                        }));
                    }
                }
                _ => {
                    for (dst, &p) in points {
                        *dst = u8::from(self.test(p, &s.cell)?);
                    }
                }
            }
            Ok(())
        })
    }

    /// Test an unwrapped point. Only explicitly periodic operands use the cell.
    pub fn contains(&self, p: Vec3, cell: &Cell) -> Result<bool> {
        if !finite(p) {
            return invalid("non-finite test point");
        }
        self.test(p, cell)
    }

    #[inline]
    pub(super) fn test(&self, p: Vec3, cell: &Cell) -> Result<bool> {
        self.at(p, cell, None)
    }

    fn at(&self, p: Vec3, cell: &Cell, shift: Option<&Translation<Vec3>>) -> Result<bool> {
        use Shape::*;
        let translated = shift.is_some();
        let precise = || exact::regions::Point {
            p: shift.map_or(p, |s| s.point),
            image: shift.map_or([0.; 3], |s| s.image),
            cell,
        };
        let operand = |r: &Region| r.at(p, cell, shift);
        Ok(match &self.shape {
            Block => {
                let b = self.bounds;
                b.contains(p)
                    && (!translated
                        || (0..3).all(|k| p[k] != b.lo[k] && p[k] != b.hi[k])
                        || precise().block(b.lo, b.hi))
            }
            Sphere(c, r) => sphere_contains(p, *c, *r, translated, precise),
            Ellipsoid(c, axes) => {
                let v = std::array::from_fn(|i| (p[i] - c[i]) / axes[i]);
                let norm = dot(v, v);
                if (norm - 1.).abs() > ellipsoid_error(translated, *c, *axes) {
                    norm <= 1.
                } else {
                    precise().ellipsoid(*c, *axes)
                }
            }
            Frustum {
                base,
                tip,
                axis,
                start,
                end,
            } => {
                let d = sub(p, *base);
                let u = dot(d, *axis);
                let v = dot(*axis, *axis);
                let t = u / v;
                let radial = sub(d, mul(*axis, t));
                let radius = (1. - t) * start + t * end;
                let margin = radius * radius - dot(radial, radial);
                // The projection error scales with the offset and axis.
                // Taper amplifies it in proportion to the squared slope.
                let size = v + extra_size(translated, *base, *base);
                let error = frustum_guard(v, *start, *end) * (size + dot(d, d)) + f64::MIN_POSITIVE;
                if u.abs() > error && (v - u).abs() > error && margin.abs() > error {
                    u >= 0. && u <= v && margin >= 0.
                } else {
                    precise().frustum(*base, *tip, *start, *end)
                }
            }
            Plane(c, normal) => {
                let d = sub(p, *c);
                let proj = dot(d, *normal);
                let size = dot(d.map(f64::abs), normal.map(f64::abs))
                    + extra_size(translated, *c, *normal);
                if proj.abs() > 8. * f64::EPSILON * size + f64::MIN_POSITIVE {
                    proj >= 0.
                } else {
                    precise().plane(*c, *normal)
                }
            }
            Prism(c, axes, guard) => {
                prism_contains(p, *c, axes, guard[translated as usize], precise)
            }
            Union(pair) => operand(&pair.0)? || operand(&pair.1)?,
            Intersect(pair) => operand(&pair.0)? && operand(&pair.1)?,
            Difference(pair) => operand(&pair.0)? && !operand(&pair.1)?,
            Complement(inner) => !operand(inner)?,
            // An inner periodic operand is invariant under the outer shift.
            Periodic(base) => base.images(shift.map_or(p, |s| s.point), cell, true)? != 0,
        })
    }

    fn images(&self, p: Vec3, cell: &Cell, first: bool) -> Result<usize> {
        let Some((half, extent)) = self.bounds.slab(cell) else {
            return Ok(0);
        };
        let d = add(sub(self.bounds.lo, p), half);
        let ranges = images(cell, d, extent)?;
        let mut count = 0;
        for a in ranges[0].clone() {
            for b in ranges[1].clone() {
                for c in ranges[2].clone() {
                    let image = [a as f64, b as f64, c as f64];
                    let matches = if image == [0.; 3] {
                        self.test(p, cell)?
                    } else {
                        let q = exact::translated(p, image, &cell.vectors());
                        self.at(q, cell, Some(&Translation { point: p, image }))?
                    };
                    if matches {
                        count += 1;
                        if first {
                            return Ok(1);
                        }
                    }
                }
            }
        }
        Ok(count)
    }
}

// Reciprocal projections bound the entire Cartesian box. Fractional
// rounding alone would miss admissible translations in a skew cell.
pub(super) fn images(
    cell: &Cell,
    d: Vec3,
    extent: Vec3,
) -> Result<[std::ops::RangeInclusive<i64>; 3]> {
    let center = cell.fractional(d);
    let (size, residual) = cell.image_bounds(d.map(f64::abs));
    let padding =
        (size + extent.into_iter().fold(0., f64::max) + 1.) * (32. * f64::EPSILON + 4. * residual);
    if !padding.is_finite() || size > 4.5e15 || residual >= 0.5 {
        return invalid("periodic image bounds exceed numerical range");
    }
    let mut budget = 1u64;
    let mut ranges = [0..=0, 0..=0, 0..=0];
    for i in 0..3 {
        let lo = (center[i] - extent[i] - padding).ceil() as i64;
        let hi = (center[i] + extent[i] + padding).floor() as i64;
        budget = budget.saturating_mul(hi.saturating_sub(lo).max(0) as u64 + 1);
        if budget > 10_000_000 {
            return Err(Error("region spans too many periodic images".into()));
        }
        ranges[i] = lo..=hi;
    }
    Ok(ranges)
}

impl super::Geometry {
    /// Union following both operands.
    pub fn union(self, other: Self) -> Self {
        #[cfg(feature = "cuda")]
        if self.compiled() || other.compiled() {
            return self.compose(crate::cuda::region::UNION, Some(other));
        }
        self.binary(other, Shape::Union, Bounds::union)
    }

    /// Intersection following both operands.
    pub fn intersect(self, other: Self) -> Self {
        #[cfg(feature = "cuda")]
        if self.compiled() || other.compiled() {
            return self.compose(crate::cuda::region::INTERSECT, Some(other));
        }
        self.binary(other, Shape::Intersect, Bounds::intersection)
    }

    /// Set difference following both operands.
    pub fn difference(self, other: Self) -> Self {
        #[cfg(feature = "cuda")]
        if self.compiled() || other.compiled() {
            return self.compose(crate::cuda::region::DIFFERENCE, Some(other));
        }
        self.binary(other, Shape::Difference, |a, _| a)
    }

    fn binary(
        self,
        other: Self,
        join: fn(Operands<(Region, Region)>) -> Shape,
        bounds: fn(Bounds, Bounds) -> Bounds,
    ) -> Self {
        use super::Definition::Fixed;
        if let (Fixed(a), Fixed(b)) = (self.0.as_ref(), other.0.as_ref()) {
            return Region {
                shape: join(Operands::fixed((a.clone(), b.clone()))),
                bounds: bounds(a.bounds, b.bounds),
            }
            .into();
        }
        let store = Operands::reusable(|| (Region::VACANT, Region::VACANT));
        Self::update(self.1.max(other.1), move |s| {
            let pair = store((self.resolve(s)?, other.resolve(s)?));
            Ok(Region {
                bounds: bounds(pair.0.bounds, pair.1.bounds),
                shape: join(pair),
            })
        })
    }

    /// Complement following the operand.
    pub fn complement(self) -> Self {
        #[cfg(feature = "cuda")]
        if self.compiled() {
            return self.compose(crate::cuda::region::COMPLEMENT, None);
        }
        if let super::Definition::Fixed(r) = self.0.as_ref() {
            return r.clone().complement().into();
        }
        self.unary(Shape::Complement, Ok)
    }

    /// Periodic copies of a bounded live region. A changing operand is
    /// checked for boundedness when first requested at each new state.
    pub fn periodic(self) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if self.compiled() {
            return Ok(self.compose(crate::cuda::region::PERIODIC, None));
        }
        if let super::Definition::Fixed(r) = self.0.as_ref() {
            return Ok(r.clone().periodic()?.into());
        }
        let mut work = enclosure::Projection::default();
        Ok(self.unary(Shape::Periodic, move |r| r.bounded(&mut work)))
    }

    fn unary(
        self,
        wrap: fn(Operands<Region>) -> Shape,
        mut prepare: impl FnMut(Region) -> Result<Region> + Send + 'static,
    ) -> Self {
        let store = Operands::reusable(|| Region::VACANT);
        Self::update(self.1, move |s| {
            let base = store(prepare(self.resolve(s)?)?);
            Ok(Region {
                shape: wrap(base),
                bounds: Bounds::ALL,
            })
        })
    }
}

#[cfg(feature = "cuda")]
impl Region {
    pub(crate) fn compile(&self, b: &mut crate::cuda::Builder<'_>) -> Result<usize> {
        use crate::cuda::region::{
            BLOCK, COMPLEMENT, CONE, DIFFERENCE, ELLIPSOID, INTERSECT, PERIODIC, PLANE, PRISM,
            SPHERE, Spec, UNION,
        };
        let mut op = Spec::default();
        op.code = match &self.shape {
            Shape::Block => {
                op.p[..3].copy_from_slice(&self.bounds.lo);
                op.p[3..6].copy_from_slice(&self.bounds.hi);
                BLOCK
            }
            Shape::Sphere(c, r) => {
                op.p[..3].copy_from_slice(c);
                op.p[3] = *r;
                SPHERE
            }
            Shape::Ellipsoid(c, axes) => {
                op.p[..3].copy_from_slice(c);
                op.p[3..6].copy_from_slice(axes);
                ELLIPSOID
            }
            Shape::Frustum {
                base,
                tip,
                start,
                end,
                ..
            } => {
                op.p[..3].copy_from_slice(base);
                op.p[3..6].copy_from_slice(tip);
                op.p[6] = *start;
                op.p[7] = *end;
                CONE
            }
            Shape::Plane(c, n) => {
                op.p[..3].copy_from_slice(c);
                op.p[3..6].copy_from_slice(n);
                PLANE
            }
            Shape::Prism(c, axes, _) => {
                op.p[..3].copy_from_slice(c);
                op.p[3..].copy_from_slice(axes.vectors().as_flattened());
                PRISM
            }
            Shape::Union(pair) | Shape::Intersect(pair) | Shape::Difference(pair) => {
                op.a = pair.0.compile(b)?;
                op.b = pair.1.compile(b)?;
                match self.shape {
                    Shape::Union(_) => UNION,
                    Shape::Intersect(_) => INTERSECT,
                    _ => DIFFERENCE,
                }
            }
            Shape::Complement(x) => {
                op.a = x.compile(b)?;
                COMPLEMENT
            }
            Shape::Periodic(x) => {
                op.a = x.compile(b)?;
                PERIODIC
            }
        };
        Ok(b.shape(op))
    }
}
