//! Angular invariants and their chain rule. Both CUDA policies share
//! the generated polynomials, band order and transposed adjoint layout.
use super::{Array, DeviceCopy, Shape, angular, mixed};

pub(super) trait Scalar: Copy + DeviceCopy + std::ops::Mul<Output = Self> {
    const MAX_DEGREE: usize;
    const ZERO: Self;
    const TWO: Self;
    fn mul_add(self, other: Self, acc: Self) -> Self;
    fn extra<const BACK: bool>(term: usize, m: &[Self], g: &mut [Self], scale: Self) -> Self;
}

impl Scalar for f64 {
    const MAX_DEGREE: usize = usize::MAX;
    const ZERO: Self = 0.;
    const TWO: Self = 2.;
    #[inline(always)]
    fn mul_add(self, other: Self, acc: Self) -> Self {
        self.mul_add(other, acc)
    }
    #[inline(always)]
    fn extra<const BACK: bool>(term: usize, m: &[Self], g: &mut [Self], scale: Self) -> Self {
        angular::extra::<BACK>(term, m, g, scale)
    }
}

impl Scalar for f32 {
    const MAX_DEGREE: usize = mixed::MAX_DEGREE;
    const ZERO: Self = 0.;
    const TWO: Self = 2.;
    #[inline(always)]
    fn mul_add(self, other: Self, acc: Self) -> Self {
        self.mul_add(other, acc)
    }
    #[inline(always)]
    fn extra<const BACK: bool>(term: usize, m: &[Self], g: &mut [Self], scale: Self) -> Self {
        mixed::angular::extra::<BACK>(term, m, g, scale)
    }
}

/// Each thread handles one channel n. Its moments are contiguous.
/// Consecutive channel threads publish adjacent adjoint elements.
#[inline(always)]
pub(super) fn channel<T: Scalar, const BACK: bool, const TERMS: usize>(
    s: Shape,
    n: usize,
    source: Array<T>,
    values: Array<T>,
    output: Array<T>,
) {
    // Higher-body terms couple only degrees through four. Give each
    // such band compile-time indices for its moment and adjoint. Higher
    // degrees need just their squared norms, without any local arrays.
    let mut m = [T::ZERO; 24];
    let mut g = [T::ZERO; 24];
    let mut q = s.nr + n;
    macro_rules! band {
        ($l:literal) => {
            if s.degree >= $l {
                let mut norm = T::ZERO;
                let scale = if BACK {
                    T::TWO * values.get(q)
                } else {
                    T::ZERO
                };
                for k in ($l * $l - 1)..($l * ($l + 2)) {
                    let h = source.get(k);
                    m[k] = h;
                    if BACK {
                        g[k] = scale * h;
                    } else {
                        norm = h.mul_add(h, norm);
                    }
                }
                if !BACK {
                    values.set(q, norm);
                }
                q += s.na;
            }
        };
    }
    band!(1);
    band!(2);
    band!(3);
    band!(4);
    // Drop the extended loop from the mixed program. Setup restricts
    // that program to the four bands unrolled above.
    for l in 5..=s.degree.min(T::MAX_DEGREE) {
        let mut norm = T::ZERO;
        let scale = if BACK {
            T::TWO * values.get(q)
        } else {
            T::ZERO
        };
        for k in l * l - 1..l * (l + 2) {
            let h = source.get(k);
            if BACK {
                output.set(k * s.na, scale * h);
            } else {
                norm = h.mul_add(h, norm);
            }
        }
        if !BACK {
            values.set(q, norm);
        }
        q += s.na;
    }
    // Exclude unsupported couplings from the compiled reverse program.
    // Terms through 112 use degrees one and two, and 123 adds degree three.
    for term in 0..TERMS {
        if s.extra & (1 << term) != 0 {
            let scale = if BACK { values.get(q) } else { T::ZERO };
            let value = T::extra::<BACK>(term, &m, &mut g, scale);
            if !BACK {
                values.set(q, value);
            }
            q += s.na;
        }
    }
    if BACK {
        macro_rules! store_band {
            ($l:literal) => {
                if s.degree >= $l {
                    for k in ($l * $l - 1)..($l * ($l + 2)) {
                        output.set(k * s.na, g[k]);
                    }
                }
            };
        }
        store_band!(1);
        store_band!(2);
        store_band!(3);
        store_band!(4);
    }
}

/// Take the radial derivative and return the harmonic derivatives for
/// one active angular edge. Start each table at this edge's first angular channel.
#[inline(always)]
pub(super) fn contract<T: Scalar, const C: usize, const FACTORED: bool>(
    s: Shape,
    pitch: usize,
    project: impl Fn(usize) -> (T, T),
    adjoint: Array<T>,
    y: &[T],
    radial: &mut T,
    weight: T,
) -> [T; C] {
    let mut g = [T::ZERO; C];
    // A radial value and its derivative are shared across adjacent
    // harmonic components. Keep the order of both contractions fixed.
    macro_rules! contract {
        ($first:expr,$width:literal) => {{
            let m = $first;
            let mut dr = [T::ZERO; $width];
            let mut dy = [T::ZERO; $width];
            for n in 0..s.na {
                let idx = n * pitch;
                let (value, slope) = project(idx);
                let base = m * s.na + n;
                for k in 0..$width {
                    let w = adjoint.get(base + k * s.na);
                    dr[k] = w.mul_add(slope, dr[k]);
                    dy[k] = w.mul_add(value, dy[k]);
                }
            }
            for k in 0..$width {
                *radial = dr[k].mul_add(y[m + k], *radial);
                g[m + k] = dy[k] * weight;
            }
        }};
    }
    // A degree through four has 3, 8, 15 or 24 harmonic components.
    // Use fixed blocks for the short adjoint to bound thread-local storage.
    if FACTORED && s.nc == 24 {
        // With the radial matrix factored out, the entire fourth-degree
        // expansion fits in registers. Load each angular value and slope
        // once while preserving channel and component order.
        contract!(0, 24);
        return g;
    }
    if C == 24 {
        if s.nc == 3 {
            contract!(0, 3);
        } else {
            contract!(0, 8);
            if s.nc > 8 {
                if s.nc == 15 {
                    contract!(8, 7);
                } else {
                    contract!(8, 8);
                    contract!(16, 8);
                }
            }
        }
    } else {
        let mut m = 0;
        while m + 31 < s.nc {
            contract!(m, 32);
            m += 32;
        }
        // Degrees 5 through 8 have 35, 48, 63 and 80 components.
        if m + 31 == s.nc {
            contract!(m, 31);
        } else if m + 16 == s.nc {
            contract!(m, 16);
        } else if m < s.nc {
            contract!(m, 3);
        }
    }
    g
}
