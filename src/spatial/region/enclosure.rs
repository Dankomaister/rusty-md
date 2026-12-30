//! Derive a sampling box for finite sets defined only by clipping planes
//! (including tilted faces and negated Boolean operands). This work is done
//! once at resolution, and only if direct box propagation was insufficient.
use super::*;

use crate::exact::clipping::{self, Plane as HalfSpace};

type Hull = Vec<HalfSpace>;

pub(super) const MAX_PIECES: usize = 4096;

#[derive(Default)]
pub(super) struct Projection {
    planes: Hull,
    reduced: Vec<clipping::Row>,
}

fn half_space(n: Vec3, p: Vec3) -> HalfSpace {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        #[target_feature(enable = "fma")]
        fn hardware(n: Vec3, p: Vec3) -> HalfSpace {
            HalfSpace::new(n, p)
        }
        // SAFETY: The guard above checks FMA and OS support.
        return unsafe { hardware(n, p) };
    }
    HalfSpace::new(n, p)
}

impl Region {
    pub(super) fn enclosure(&self, work: &mut Projection) -> Result<Bounds> {
        let make = || self.project(work);
        match &self.shape {
            Shape::Union(p) | Shape::Intersect(p) | Shape::Difference(p) => p.projection(make),
            Shape::Complement(p) => p.projection(make),
            _ => self.project(work),
        }
    }

    fn project(&self, work: &mut Projection) -> Result<Bounds> {
        let Projection { planes, reduced } = work;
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
            reduced.resize(clipping::capacity(h.len()), clipping::Row::default());
            let slab = clipping::project(h, reduced)
                .ok_or_else(|| Error("plane intersection exceeds sampling limits".into()))?;
            combined = combined.union(Bounds {
                lo: slab.map(|s| s[0]),
                hi: slab.map(|s| s[1]),
            });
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
                hull.push(half_space(n, self.bounds.hi));
                hull.push(half_space(mul(n, -1.), self.bounds.lo));
            }
        } else {
            match &self.shape {
                Complement(a) => return a.pieces(!outside, hull, emit),
                Plane(p, n) => {
                    let n = if outside { *n } else { mul(*n, -1.) };
                    hull.push(half_space(n, *p));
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
