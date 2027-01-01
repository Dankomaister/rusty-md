use crate::{Result, invalid};

pub(crate) const INVERSE_PAD: f64 = 32. * f64::EPSILON;

/// A Cartesian vector or three fractional coordinates.
pub type Vec3 = [f64; 3];
/// A row-major 3 × 3 matrix.
pub type Tensor = [Vec3; 3];

#[inline]
pub(crate) fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub(crate) fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub(crate) fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub(crate) fn mul(a: Vec3, b: f64) -> Vec3 {
    [a[0] * b, a[1] * b, a[2] * b]
}
/// Norm and direction of a nonzero displacement even if its square
/// underflows or its reciprocal overflows. Divide before squaring.
#[cold]
pub(crate) fn direction(d: Vec3) -> (f64, Vec3) {
    let scale = d[0].abs().max(d[1].abs()).max(d[2].abs());
    let v = d.map(|x| x / scale);
    let len = dot(v, v).sqrt();
    (scale * len, v.map(|x| x / len))
}

/// Finite force components need not have representable squares. Keep
/// the usual rounding for normal sums, and scale only at the extremes.
#[inline]
pub(crate) fn force_norm(f: Vec3) -> f64 {
    let square = dot(f, f);
    if square.is_normal() || f == [0.; 3] {
        square.sqrt()
    } else {
        direction(f).0
    }
}

pub(crate) fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Fixed, fully periodic lattice. Both handednesses are supported.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    basis: Tensor,
    pub(crate) reciprocal: Tensor,
    volume: f64,
}

impl Cell {
    #[cfg(feature = "cuda")]
    pub(crate) fn prepared(basis: Tensor, reciprocal: Tensor, volume: f64) -> Self {
        Self {
            basis,
            reciprocal,
            volume,
        }
    }
    /// Construct from three linearly independent lattice vectors, one per row.
    pub fn new(basis: Tensor) -> Result<Self> {
        let [a, b, c] = basis;
        let cofactors = [cross(b, c), cross(c, a), cross(a, b)];
        let det = dot(a, cofactors[0]);
        let scale = basis.map(|v| dot(v, v).sqrt()).into_iter().product::<f64>();
        if !det.is_finite() || !scale.is_finite() || det.abs() <= 1e-12 * scale {
            return invalid("singular, ill-conditioned or non-finite lattice");
        }
        let reciprocal = cofactors.map(|row| mul(row, 1.0 / det));
        if !reciprocal.iter().flatten().all(|v| v.is_finite()) {
            return invalid("lattice inverse is not representable");
        }
        Ok(Self {
            basis,
            reciprocal,
            volume: det.abs(),
        })
    }
    /// Axis-aligned cell with positive side lengths in Å.
    pub fn orthorhombic([x, y, z]: Vec3) -> Result<Self> {
        if x <= 0. || y <= 0. || z <= 0. {
            return invalid("cell lengths must be positive");
        }
        Self::new([[x, 0., 0.], [0., y, 0.], [0., 0., z]])
    }
    /// Lattice vectors in Å.
    pub fn vectors(&self) -> Tensor {
        self.basis
    }
    /// Volume in Å³.
    pub fn volume(&self) -> f64 {
        self.volume
    }
    /// Lattice coordinates of a Cartesian vector.
    #[inline]
    pub fn fractional(&self, xyz: Vec3) -> Vec3 {
        self.reciprocal.map(|row| dot(row, xyz))
    }
    /// Cartesian vector given its lattice coordinates.
    #[inline]
    pub fn cartesian(&self, frac: Vec3) -> Vec3 {
        let [a, b, c] = self.basis;
        add(add(mul(a, frac[0]), mul(b, frac[1])), mul(c, frac[2]))
    }
    // Bound |Bp| and the infinity norm of BA-I, including the error of
    // computing the residual itself. B is the stored reciprocal matrix.
    #[inline]
    pub(crate) fn image_bounds(&self, extent: Vec3) -> (f64, f64) {
        let axes = self.basis;
        let span = axes.map(|a| a.map(f64::abs)).into_iter().fold([0.; 3], add);
        let mut defect = 0.0_f64;
        let mut images = 1.0_f64;
        for (i, &b) in self.reciprocal.iter().enumerate() {
            images = images.max(1. + dot(b.map(f64::abs), extent));
            // Infinity norm of BA-I plus dot/translation roundoff.
            let error: f64 = axes
                .iter()
                .enumerate()
                .map(|(j, &a)| (dot(b, a) - f64::from(i == j)).abs())
                .sum();
            defect = defect.max(error + INVERSE_PAD * dot(b.map(f64::abs), span));
        }
        (images, defect)
    }

    /// Return the periodic representative in the primary cell.
    ///
    /// Select the half-open fractional cell before rounding the Cartesian
    /// result. A point just inside a face can round onto it. As in the
    /// neighbor list, keep tilted-cell image counts within 4.5e15. Outside
    /// the exact integer range this method uses approximate arithmetic.
    pub fn wrap(&self, xyz: Vec3) -> Vec3 {
        self.wrap_with(xyz, crate::exact::translated)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn wrap_device(&self, xyz: Vec3) -> Vec3 {
        self.wrap_with(xyz, |p, image, h| {
            crate::exact::device_displacement([0.; 3], p, image, h)
        })
    }

    fn wrap_with(&self, xyz: Vec3, translated: impl FnOnce(Vec3, Vec3, &Tensor) -> Vec3) -> Vec3 {
        if matches!(self.basis, [[_, 0., 0.], [0., _, 0.], [0., 0., _]]) {
            return std::array::from_fn(|i| {
                let side = self.basis[i][i];
                let sign = side.signum();
                sign * (xyz[i] * sign).rem_euclid(side.abs())
            });
        }
        let f = self.fractional(xyz);
        const LIMIT: f64 = (1_u64 << 53) as f64;
        if f.iter().any(|x| !x.is_finite() || x.abs() > LIMIT) {
            return sub(xyz, self.cartesian(f.map(f64::floor)));
        }
        // For q = A^-1 p, Bp - q = (BA-I)q. When the defect is below
        // 1/2, |q| <= 2|Bp|. Also allow for rounding Bp and the bounds.
        let (images, defect) = self.image_bounds(xyz.map(f64::abs));
        let error = if defect < 0.5 {
            images * (INVERSE_PAD + 4. * defect)
        } else {
            f64::INFINITY
        };
        let mut orientation = None;
        let image = std::array::from_fn(|i| {
            let mut lo = (f[i] - error).floor().max(-LIMIT) as i64;
            let mut hi = (f[i] + error).floor().min(LIMIT) as i64;
            if lo != hi {
                // Find the last face at or below p. Usually there is
                // just one possible face between the two bounds.
                let h = &self.basis;
                let below =
                    orientation.get_or_insert_with(|| crate::exact::face(h[0], h, 0, 0).reverse());
                while lo < hi {
                    let mid = lo + (hi - lo + 1) / 2;
                    if crate::exact::face(xyz, h, i, mid) == *below {
                        hi = mid - 1;
                    } else {
                        lo = mid;
                    }
                }
            }
            -(lo as f64)
        });
        translated(xyz, image, &self.basis)
    }
}
