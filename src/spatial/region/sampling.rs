//! Prepare the proposal distribution once per use. Each rejection consumes
//! one attempt. Proposal weights include the space rejected inside a box.
use super::*;
use std::f64::consts::PI;

pub(in crate::spatial) struct Sampler<'a> {
    cell: &'a Cell,
    repeat: Option<&'a Region>,
    cover: Cover<'a>,
}

enum Cover<'a> {
    Cell(&'a Region),
    Single(Piece<'a>),
    Union(Vec<Piece<'a>>),
}

struct Piece<'a> {
    region: &'a Region,
    lo: Vec3,
    width: Vec3,
    end: f64,
}

impl Region {
    /// Uniform volume sample keyed by seed and independent draw number.
    /// For an explicitly repeated region return a point in the primary cell.
    /// The trial budget includes proposals outside Boolean operands.
    pub fn sample(&self, cell: &Cell, seed: u64, draw: u64, attempts: usize) -> Result<Vec3> {
        let prepared = self.sampler(cell)?;
        let mut rng = Stream::new(seed, draw);
        for _ in 0..attempts {
            if let Some(p) = prepared.propose(&mut rng)? {
                return Ok(p);
            }
        }
        invalid(format!(
            "no point in {attempts} attempts; region may be empty or have zero or very small volume"
        ))
    }

    // A Boolean combination of repeated operands lives on the cell, even
    // when it has no finite unwrapped bounding box. Mixed expressions still
    // need a finite enclosure in unwrapped coordinates.
    fn repeats(&self) -> bool {
        match &self.shape {
            Shape::Periodic(_) => true,
            Shape::Union(p) | Shape::Intersect(p) | Shape::Difference(p) => {
                p.0.repeats() && p.1.repeats()
            }
            Shape::Complement(inner) => inner.repeats(),
            _ => false,
        }
    }

    pub(in crate::spatial) fn sampler<'a>(&'a self, cell: &'a Cell) -> Result<Sampler<'a>> {
        let primary = || Sampler {
            cell,
            repeat: None,
            cover: Cover::Cell(self),
        };
        let repeat = match &self.shape {
            Shape::Periodic(base) => Some(&**base),
            _ if self.repeats() => return Ok(primary()),
            _ => None,
        };
        let base = repeat.unwrap_or(self);
        let full = Piece::new(base)?;
        let mut volume = full.end;
        let mut cover = Cover::Single(full);
        if matches!(base.shape, Shape::Union(_)) {
            let mut pieces = Vec::new();
            if base.split(&mut pieces) && pieces.last().unwrap().end < volume {
                volume = pieces.last().unwrap().end;
                cover = Cover::Union(pieces);
            }
        }
        // Sampling one cell directly beats thinning many overlapping copies.
        if repeat.is_some() && cell.volume() <= volume {
            return Ok(primary());
        }
        Ok(Sampler {
            cell,
            repeat,
            cover,
        })
    }

    fn split<'a>(&'a self, pieces: &mut Vec<Piece<'a>>) -> bool {
        if let Shape::Union(pair) = &self.shape {
            return pair.0.split(pieces) && pair.1.split(pieces);
        }
        // Empty or degenerate operands, or too many pieces to retain, can
        // still be tested with a single enclosing box.
        if pieces.len() >= enclosure::MAX_PIECES {
            return false;
        }
        let Ok(mut piece) = Piece::new(self) else {
            return false;
        };
        let start = pieces.last().map_or(0., |p| p.end);
        piece.end += start;
        if !piece.end.is_finite() || piece.end <= start {
            return false;
        }
        pieces.push(piece);
        true
    }
}

impl<'a> Piece<'a> {
    fn new(region: &'a Region) -> Result<Self> {
        let bounds = if region.bounds.finite() {
            region.bounds
        } else {
            region.enclosure(&mut enclosure::Projection::default())?
        };
        let width = bounds.widths()?;
        // Direct transforms use their actual volume. For every other set,
        // select by the proposal box and reject holes after the draw.
        let end = match &region.shape {
            Shape::Sphere(_, r) => 4. * PI / 3. * r.powi(3),
            Shape::Ellipsoid(_, axes) => 4. * PI / 3. * axes.iter().product::<f64>(),
            Shape::Frustum {
                axis,
                start: a,
                end: b,
                ..
            } => PI / 3. * dot(*axis, *axis).sqrt() * (a * a + a * b + b * b),
            Shape::Prism(_, basis, _) => basis.volume(),
            _ => width.into_iter().product(),
        };
        Ok(Self {
            region,
            lo: bounds.lo,
            width,
            end,
        })
    }

    fn draw(&self, rng: &mut Stream) -> Vec3 {
        let u: Vec3 = std::array::from_fn(|_| rng.uniform());
        let ball = || {
            let z = 2. * u[0] - 1.;
            let rho = (1. - z * z).sqrt();
            let (sin, cos) = (std::f64::consts::TAU * u[1]).sin_cos();
            mul([rho * cos, rho * sin, z], u[2].cbrt())
        };
        match &self.region.shape {
            Shape::Sphere(c, r) => add(*c, mul(ball(), *r)),
            Shape::Ellipsoid(c, axes) => {
                let v = ball();
                std::array::from_fn(|i| c[i] + v[i] * axes[i])
            }
            Shape::Frustum {
                base,
                axis,
                start,
                end,
                ..
            } => {
                // Invert the CDF of the disk area along the axis. Cancel
                // the difference of cubes so nearly cylindrical frusta do
                // not lose precision, including the equal-radius limit.
                let scale = start.max(*end);
                let (a, b) = (start / scale, end / scale);
                let r = ((1. - u[0]) * a.powi(3) + u[0] * b.powi(3)).cbrt();
                let t = u[0] * (a * a + a * b + b * b) / (a * a + a * r + r * r);
                let (_, unit) = direction(*axis);
                let helper = if unit[0].abs() < 0.8 {
                    [1., 0., 0.]
                } else {
                    [0., 1., 0.]
                };
                let (_, e1) = direction(cross(unit, helper));
                let e2 = cross(unit, e1);
                let (sin, cos) = (std::f64::consts::TAU * u[1]).sin_cos();
                let radial = mul(add(mul(e1, cos), mul(e2, sin)), scale * r * u[2].sqrt());
                add(add(*base, mul(*axis, t)), radial)
            }
            Shape::Prism(origin, basis, _) => add(*origin, basis.cartesian(u)),
            _ => std::array::from_fn(|i| self.lo[i] + self.width[i] * u[i]),
        }
    }
}

impl Sampler<'_> {
    pub(in crate::spatial) fn propose(&self, rng: &mut Stream) -> Result<Option<Vec3>> {
        let cell = self.cell;
        let (piece, earlier) = match &self.cover {
            Cover::Cell(shape) => {
                let p = cell.cartesian(std::array::from_fn(|_| rng.uniform()));
                return Ok(shape.test(p, cell)?.then_some(p));
            }
            Cover::Single(piece) => (piece, &[][..]),
            Cover::Union(pieces) => {
                let draw = rng.uniform() * pieces.last().unwrap().end;
                let i = pieces
                    .partition_point(|p| p.end <= draw)
                    .min(pieces.len() - 1);
                (&pieces[i], &pieces[..i])
            }
        };
        let p = piece.draw(rng);
        if !piece.region.test(p, cell)? {
            return Ok(None);
        }
        // Every covering piece contributes density 1 / total proposal volume.
        // Assign overlaps to the first containing piece to keep just one copy.
        for other in earlier {
            if other.region.test(p, cell)? {
                return Ok(None);
            }
        }
        if let Some(base) = self.repeat {
            // A wrapped point with k preimages has proposal density k/V.
            // Thinning by 1/k samples the union on the torus exactly once.
            let k = base.images(p, cell, false)?;
            if k == 0 || rng.uniform() * k as f64 >= 1. {
                return Ok(None);
            }
            return Ok(Some(cell.wrap(p)));
        }
        Ok(Some(p))
    }
}
