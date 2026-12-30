//! A last-bit libdevice error can change a discontinuous feedback branch.
//! Keep the residual of each operation through the small-angle expansion.
//! Only scalar protocol sine and cosine use this slow path. Potential
//! evaluation keeps its separately validated native math.
use std::f64::consts::{FRAC_2_PI, FRAC_PI_2};

#[derive(Clone, Copy)]
struct Pair(f64, f64);

impl Pair {
    fn sum(a: f64, b: f64) -> Self {
        let x = a + b;
        let v = x - a;
        Self(x, (a - (x - v)) + (b - v))
    }
    fn add(self, b: Self) -> Self {
        let Self(x, e) = Self::sum(self.0, b.0);
        Self::sum(x, e + (self.1 + b.1))
    }
    fn mul(self, b: Self) -> Self {
        let p = self.0 * b.0;
        Self::sum(p, self.0.mul_add(b.0, -p) + (self.0 * b.1 + self.1 * b.0))
    }
    fn divide(self, n: f64) -> Self {
        let q = self.0 / n;
        Self::sum(q, ((-q).mul_add(n, self.0) + self.1) / n)
    }
}

pub(super) fn wave(x: f64, cosine: bool) -> f64 {
    if x == 0. || x.abs() > 1_048_576. {
        return if cosine { x.cos() } else { x.sin() };
    }
    let n = (x * FRAC_2_PI).round();
    let quadrant = n as i32 + i32::from(cosine);
    // Three successive binary64 parts of pi/2. Reduce the leading
    // product *before* adding the next term to retain near-axis accuracy.
    let a = Pair(-n, 0.);
    let r = Pair(x, 0.).add(a.mul(Pair(FRAC_PI_2, 0.))).add(a.mul(Pair(
        6.123_233_995_736_766e-17,
        -1.497_384_904_859_169_8e-33,
    )));
    let z = r.mul(r);
    let even = quadrant & 1 != 0;
    let mut term = if even { Pair(1., 0.) } else { r };
    let mut total = term;
    // |r| <= pi/4 plus reduction rounding. At degree 24 the next
    // cosine term has magnitude below 5e-30.
    for i in 1..=12 {
        let k = 2 * i + i32::from(!even);
        term = term.mul(z).divide(-(k * (k - 1)) as f64);
        total = total.add(term);
    }
    if quadrant & 2 == 0 { total.0 } else { -total.0 }
}
