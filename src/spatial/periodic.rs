use crate::geometry::{dot, sub};
use crate::{Cell, Result, Vec3, exact, invalid};

impl Cell {
    // Every nonzero lattice vector is at least one cell height long.
    // Below half the shortest height the direct distance is minimal.
    // Reduce the bound for inverse residual and squared-distance rounding.
    pub(super) fn direct_radius2(&self) -> f64 {
        let (_, residual) = self.image_bounds([0.; 3]);
        let inverse = self
            .reciprocal
            .map(|b| dot(b, b))
            .into_iter()
            .fold(0., f64::max);
        (0.5 * (1. - residual - 32. * f64::EPSILON).max(0.)).powi(2) / inverse
    }

    // At a threshold even the correctly rounded nearest displacement can
    // lose the deciding bit. Test the original points and integer images,
    // including possibly tied closest images in a skew cell.
    #[cold]
    pub(super) fn contact_at_edge(
        &self,
        a: Vec3,
        b: Vec3,
        radius: f64,
        inclusive: bool,
    ) -> Result<bool> {
        let extent = self.reciprocal.map(|r| dot(r, r).sqrt() * radius);
        let ranges = super::region::images(self, sub(a, b), extent)?;
        for i in ranges[0].clone() {
            for j in ranges[1].clone() {
                for k in ranges[2].clone() {
                    let image = [i as f64, j as f64, k as f64];
                    let cmp = exact::distance(a, b, image, &self.vectors(), radius, 0.).0;
                    if cmp.is_lt() || (inclusive && cmp.is_eq()) {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Displacement from a to the closest image of b. For a tilted lattice
    /// fractional rounding is only an initial upper bound on the distance.
    pub fn nearest_displacement(&self, a: Vec3, b: Vec3) -> Result<Vec3> {
        let d = sub(a, b);
        let f = self.fractional(d);
        if f.iter().any(|x| !x.is_finite() || x.abs() > 4.5e15) {
            return invalid("separation exceeds periodic image range");
        }
        let h = self.vectors();
        let mut image = f.map(f64::round);
        let mut best = if image == [0.; 3] {
            sub(b, a)
        } else {
            exact::displacement(a, b, image, &h)
        };
        if matches!(h, [[_, 0., 0.], [0., _, 0.], [0., 0., _]]) {
            for k in 0..3 {
                if 2. * best[k].abs() >= h[k][k].abs() {
                    // Bound the refinement to adjacent candidates even
                    // when the stored reciprocal is poorly conditioned.
                    let guess = (d[k] / h[k][k]).round();
                    if guess.abs() > 4.5e15 {
                        return invalid("separation exceeds periodic image range");
                    }
                    best[k] = exact::regions::nearest_axis(a[k], b[k], h[k][k], guess);
                }
            }
            return Ok(best);
        }
        let mut limit = dot(best, best);
        let extent = self.reciprocal.map(|r| (dot(r, r) * limit).sqrt());
        let ranges = super::region::images(self, d, extent)?;
        for i in ranges[0].clone() {
            for j in ranges[1].clone() {
                for k in ranges[2].clone() {
                    let trial = [i as f64, j as f64, k as f64];
                    if trial == image {
                        continue;
                    }
                    let delta = exact::displacement(a, b, trial, &h);
                    let r2 = dot(delta, delta);
                    let error = 16. * f64::EPSILON * limit + f64::from_bits(4);
                    let closer = if (r2 - limit).abs() <= error {
                        exact::regions::nearer(a, b, &h, trial, image)
                    } else {
                        r2 < limit
                    };
                    if closer {
                        best = delta;
                        image = trial;
                        limit = r2;
                    }
                }
            }
        }
        Ok(best)
    }
}
