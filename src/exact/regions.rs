//! Boundary predicates for ambiguous Cartesian tests. A product of three
//! binary64 inputs fits in the same accumulator used for a cell determinant.
//! Squaring these cubic forms avoids every division or rounded subtraction.
use super::{Fixed, N, Vec3, volume_term};

type Terms = [i128; 3 * N];
type Total = [u64; 6 * N];

// A signed leading word and its binary scale. The full determinant
// can exceed the binary64 exponent range even if its ratio is small.
fn leading(terms: Terms) -> (f64, i32) {
    let value = Fixed::normalize(&terms);
    let w = &value.words;
    let Some(i) = w.iter().rposition(|&x| x != 0) else {
        return (0., 0);
    };
    let shift = w[i].leading_zeros();
    let mut top = w[i] << shift;
    if i > 0 && shift > 0 {
        top |= w[i - 1] >> (64 - shift);
    }
    let a = top as f64;
    (
        if value.negative { -a } else { a },
        (64 * i) as i32 - shift as i32,
    )
}

// Slow replay for uncertain compact-cluster spans. Subtract the image
// from the *numerator* of Cramer's rule before rounding either determinant.
// A half-period has the same significand as the volume, one power lower.
#[cold]
pub(crate) fn reduced(a: Vec3, b: Vec3, h: &crate::Tensor, image: Vec3) -> Vec3 {
    let (v, e) = leading(super::face_terms([(h[0], 1)], h, 0, 0));
    std::array::from_fn(|i| {
        let (x, k) = leading(super::face_terms(
            [(b, 1), (a, -1)],
            h,
            i,
            -(image[i] as i64),
        ));
        if x == 0. {
            0.
        } else {
            x / v * 2f64.powi(k - e)
        }
    })
}

// On a diagonal axis the reciprocal estimate can land on the wrong side
// of a half period. Walk toward zero only while the exact distance shrinks.
#[cold]
pub(crate) fn nearest_axis(a: f64, b: f64, period: f64, image: f64) -> f64 {
    closest_axis(a, b, period, image).0
}

// Also retain the integer translation for strict contact comparisons.
pub(crate) fn closest_axis(a: f64, b: f64, period: f64, image: f64) -> (f64, f64) {
    let delta = |n| super::Coordinate::sum(&[(b, 1), (a, -1), (period, n)]);
    let mut n = image as i64;
    let mut best = delta(n);
    loop {
        let previous = n;
        n += if best.negative == period.is_sign_negative() {
            -1
        } else {
            1
        };
        let next = delta(n);
        if next.words.iter().rev().cmp(best.words.iter().rev()).is_ge() {
            return (best.rounded(), previous as f64);
        }
        best = next;
    }
}

// Two rounded vectors can be equally long while the exact images differ.
#[cold]
pub(crate) fn nearer(a: Vec3, b: Vec3, h: &crate::Tensor, trial: Vec3, best: Vec3) -> bool {
    let distance = |image| {
        let mut d2 = [0; 2 * N];
        for i in 0..3 {
            super::component(a, b, image, h, i).add_square(&mut d2);
        }
        d2
    };
    distance(trial)
        .iter()
        .rev()
        .cmp(distance(best).iter().rev())
        .is_lt()
}

fn add_square(sum: &mut Total, v: &Terms) {
    Fixed::normalize(v).add_square(sum);
}

fn within(sum: &Total, limit: &Terms) -> bool {
    let mut bound = [0; 6 * N];
    add_square(&mut bound, limit);
    sum.iter().rev().cmp(bound.iter().rev()).is_le()
}

/// Only needed at uncertain faces. Keep the original point and the exact
/// lattice translation separate even if their sum rounds onto a face.
#[derive(Clone, Copy)]
pub(crate) struct Point<'a> {
    pub p: Vec3,
    pub image: Vec3,
    pub cell: &'a crate::Cell,
}

impl Point<'_> {
    fn terms(self) -> impl Iterator<Item = (Vec3, i64)> {
        std::iter::once((self.p, 1))
            .chain(
                self.cell
                    .vectors()
                    .into_iter()
                    .zip(self.image.map(|x| x as i64)),
            )
            .filter(|&(_, n)| n != 0)
    }

    fn relative(self, origin: Vec3) -> impl Iterator<Item = (Vec3, i64)> {
        self.terms().chain([(origin, -1)])
    }

    #[cold]
    pub(crate) fn block(self, lo: Vec3, hi: Vec3) -> bool {
        (0..3).all(|i| {
            let sign = |c, s| {
                super::Coordinate::from_terms(self.relative(c).map(|(p, n)| (p[i], s * n))).negative
            };
            !sign(lo, 1) && !sign(hi, -1)
        })
    }

    #[cold]
    pub(crate) fn prism(self, c: Vec3, h: &crate::Tensor) -> bool {
        let sign = super::face(h[0], h, 0, 0);
        (0..3).all(|i| {
            super::face_sum(self.relative(c), h, i, 0) != sign.reverse()
                && super::face_sum(self.relative(c), h, i, 1) != sign
        })
    }

    #[cold]
    pub(crate) fn sphere(self, c: Vec3, radius: f64) -> bool {
        super::distance(c, self.p, self.image, &self.cell.vectors(), radius, 0.)
            .0
            .is_le()
    }

    #[cold]
    pub(crate) fn ellipsoid(self, c: Vec3, axes: Vec3) -> bool {
        let mut sum = [0; 6 * N];
        for i in 0..3 {
            let (a, b) = (axes[(i + 1) % 3], axes[(i + 2) % 3]);
            let mut q = [0; 3 * N];
            for (p, n) in self.relative(c) {
                volume_term(&mut q, n, [p[i], a, b]);
            }
            add_square(&mut sum, &q);
        }
        let mut limit = [0; 3 * N];
        volume_term(&mut limit, 1, axes);
        within(&sum, &limit)
    }

    // Add k (p - q) · (a - b), expanding all differences before rounding.
    fn axial(self, out: &mut Terms, k: f64, q: Vec3, a: Vec3, b: Vec3) {
        for (p, n) in self.relative(q) {
            for i in 0..3 {
                volume_term(out, n, [k, p[i], a[i]]);
                volume_term(out, -n, [k, p[i], b[i]]);
            }
        }
    }

    fn behind(self, q: Vec3, a: Vec3, b: Vec3) -> bool {
        let mut v = [0; 3 * N];
        self.axial(&mut v, 1., q, a, b);
        Fixed::normalize(&v).negative
    }

    #[cold]
    pub(crate) fn plane(self, q: Vec3, normal: Vec3) -> bool {
        !self.behind(q, normal, [0.; 3])
    }

    #[cold]
    pub(crate) fn frustum(self, a: Vec3, b: Vec3, start: f64, end: f64) -> bool {
        if self.behind(a, b, a) || self.behind(b, a, b) {
            return false;
        }
        // With u = b - a, multiply the radial inequality by |u|².
        // |u| |u × (p - a)| <= start (b - p) · u + end (p - a) · u.
        let mut radius = [0; 3 * N];
        self.axial(&mut radius, -start, b, b, a);
        self.axial(&mut radius, end, a, b, a);
        let mut sum = [0; 6 * N];
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            for l in 0..3 {
                if a[l] == b[l] {
                    continue;
                }
                // Component i of the cross product times component l of u.
                let mut q = [0; 3 * N];
                for (sign, z) in [(1, b[l]), (-1, a[l])] {
                    for (p, n) in self.relative(a) {
                        for (s, x) in [(sign * n, b), (-sign * n, a)] {
                            volume_term(&mut q, s, [z, x[j], p[k]]);
                            volume_term(&mut q, -s, [z, x[k], p[j]]);
                        }
                    }
                }
                add_square(&mut sum, &q);
            }
        }
        within(&sum, &radius)
    }
}

#[test]
fn cubic_tests_agree_with_integer_projections_and_all_three_aspect_scales() {
    // Scale all lengths by an exact power of two. Intermediate sixth
    // powers overflow or underflow binary64 at the two extreme scales.
    for scale in [2_f64.powi(-350), 1., 2_f64.powi(350)] {
        let v = |x: [i64; 3]| x.map(|a| a as f64 * scale);
        let cell = crate::Cell::orthorhombic([10.; 3]).unwrap();
        let a = [-2, 1, 0];
        let b = [1, -3, 5];
        let axis = [3, -4, 5];
        let length2 = 50;
        for i in 0..151 {
            let p = [i % 7 - 3, i % 11 - 5, i % 13 - 5];
            let d: [i64; 3] = std::array::from_fn(|k| p[k] - a[k]);
            let z = (0..3).map(|k| d[k] * axis[k]).sum::<i64>();
            let d2 = d.map(|x| x * x).into_iter().sum::<i64>();
            let r = 5 * (length2 - z) + z;
            let inside =
                (0..=length2).contains(&z) && d2 * length2 * length2 - z * z * length2 <= r * r;
            let point = Point {
                p: v(p),
                image: [0.; 3],
                cell: &cell,
            };
            assert_eq!(point.frustum(v(a), v(b), 5. * scale, scale), inside);
            assert_eq!(point.plane(v(a), v(axis)), z >= 0);
            let [x, y, z] = d;
            assert_eq!(
                point.ellipsoid(v(a), v([6, 3, 2])),
                x * x + 4 * y * y + 9 * z * z <= 36
            );
        }
    }
}
