//! Derive a sampling box for finite sets defined only by clipping planes
//! (including tilted faces and negated Boolean operands). This work is done
//! once at resolution, and only if direct box propagation was insufficient.
use super::*;

type HalfSpace = (Vec3, f64); // n · p <= b
type Hull = Vec<HalfSpace>;

pub(super) const MAX_PIECES: usize = 4096;

#[derive(Default)]
pub(super) struct Projection {
    planes: Hull,
    first: Hull,
    second: Hull,
}

impl Region {
    pub(super) fn enclosure(&self, work: &mut Projection) -> Result<Bounds> {
        let Projection {
            planes,
            first,
            second,
        } = work;
        planes.clear();
        let mut combined = Bounds {
            lo: [f64::INFINITY; 3],
            hi: [f64::NEG_INFINITY; 3],
        };
        let mut count = 0;
        self.pieces(false, planes, &mut |h| {
            count += 1;
            if count > MAX_PIECES {
                return invalid("too many Boolean pieces for sampling bounds");
            }
            combined = combined.union(project(h, first, second)?);
            Ok(())
        })?;
        Ok(combined)
    }

    // Stream one conservative intersection of half-spaces at a time.
    // Dropping holes can only increase the proposal volume. Membership is
    // always tested against the original region after drawing a point.
    fn pieces(
        &self,
        outside: bool,
        hull: &mut Hull,
        emit: &mut dyn FnMut(&mut Hull) -> Result<()>,
    ) -> Result<()> {
        use Shape::*;
        let start = hull.len();
        if !outside && self.bounds.finite() {
            for k in 0..3 {
                let mut n = [0.; 3];
                n[k] = 1.;
                hull.push((n, self.bounds.hi[k]));
                hull.push((mul(n, -1.), -self.bounds.lo[k]));
            }
        } else {
            match &self.shape {
                Complement(a) => return a.pieces(!outside, hull, emit),
                Plane(p, n) => {
                    let n = if outside { *n } else { mul(*n, -1.) };
                    hull.push((n, dot(n, *p)));
                }
                Union(pair) | Intersect(pair) | Difference(pair) => {
                    let invert = outside ^ matches!(self.shape, Difference(_));
                    if matches!(self.shape, Union(_)) ^ outside {
                        pair.0.pieces(outside, hull, emit)?;
                        return pair.1.pieces(invert, hull, emit);
                    }
                    // Distribute intersection across the union in either
                    // operand without retaining a Cartesian product of hulls.
                    return pair
                        .0
                        .pieces(outside, hull, &mut |h| pair.1.pieces(invert, h, emit));
                }
                _ => {}
            }
        }
        emit(hull)?;
        hull.truncate(start);
        Ok(())
    }
}

// Fourier–Motzkin elimination to bound each coordinate. Every positive
// coefficient gives an upper limit, every negative one a lower limit.
// Pairing them removes one variable. Only two eliminations are required.
fn eliminate(h: &[HalfSpace], k: usize, next: &mut Hull) -> Result<()> {
    next.clear();
    for &(n, b) in h {
        if n[k] == 0. {
            next.push((n, b));
        } else if n[k] > 0. {
            for &(m, c) in h {
                if m[k] >= 0. {
                    continue;
                }
                let mut row = add(mul(n, -m[k]), mul(m, n[k]));
                row[k] = 0.;
                let bound = n[k] * c - m[k] * b;
                if !finite(row) || !bound.is_finite() || next.len() >= 65536 {
                    return invalid("plane intersection exceeds sampling limits");
                }
                next.push((row, bound));
            }
        }
    }
    Ok(())
}

fn project(h: &[HalfSpace], first: &mut Hull, second: &mut Hull) -> Result<Bounds> {
    let mut out = Bounds::ALL;
    for k in 0..3 {
        eliminate(h, (k + 1) % 3, first)?;
        eliminate(first, (k + 2) % 3, second)?;
        for &(n, b) in second.iter() {
            if n[k] > 0. {
                out.hi[k] = out.hi[k].min((b / n[k]).next_up());
            } else if n[k] < 0. {
                out.lo[k] = out.lo[k].max((b / n[k]).next_down());
            } else if b < 0. {
                return Ok(Bounds {
                    lo: [f64::INFINITY; 3],
                    hi: [f64::NEG_INFINITY; 3],
                });
            }
        }
    }
    Ok(out)
}
