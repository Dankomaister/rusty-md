//! Boundary reductions over resident arrays. Eight independent partial
//! sums give the two implementations a common order, including short tails.
use crate::geometry::{dot, sub};
use crate::simulation::Cpu;
use crate::{MASS_VELOCITY_TO_EV, System, Vec3};

impl Cpu {
    pub(crate) fn displacement(
        self,
        positions: &[Vec3],
        origin: &[Vec3],
        cohort: Option<&[u8]>,
        selected: Option<&[u8]>,
    ) -> (usize, f64) {
        let (start, mut n, mut sums) = match self {
            Cpu::Portable => (0, 0, [0.; 8]),
            #[cfg(target_arch = "x86_64")]
            Cpu::Wide(token) => {
                // SAFETY: token certifies the selected ISA.
                unsafe { wide::displacement(token, positions, origin, cohort, selected) }
            }
        };
        for i in start..positions.len() {
            if cohort.is_none_or(|m| m[i] != 0) && selected.is_none_or(|m| m[i] != 0) {
                let d = sub(positions[i], origin[i]);
                sums[i % 8] += dot(d, d);
                n += 1;
            }
        }
        (n, sums.into_iter().sum())
    }

    fn quadratic<const SHEAR: bool>(self, s: &System, mask: Option<&[u8]>) -> Vec3 {
        let (start, mut sums) = match self {
            Cpu::Portable => (0, [[0.; 8]; 3]),
            #[cfg(target_arch = "x86_64")]
            Cpu::Wide(token) => {
                // SAFETY: token certifies the selected ISA.
                unsafe { wide::quadratic::<SHEAR>(token, s, mask) }
            }
        };
        for i in start..s.velocities.len() {
            if mask.is_some_and(|m| m[i] == 0) {
                continue;
            }
            let v = s.velocities[i];
            let m = s.masses[i];
            if SHEAR {
                sums[0][i % 8] += m * v[0] * v[1];
                sums[1][i % 8] += m * v[0] * v[2];
                sums[2][i % 8] += m * v[1] * v[2];
            } else {
                sums[0][i % 8] += m * dot(v, v);
            }
        }
        sums.map(|x| x.into_iter().sum())
    }

    pub(crate) fn shear(self, s: &System, mask: Option<&[u8]>) -> Vec3 {
        // Below two packets, reducing three separate vectors costs more
        // than updating the three independent scalar sums directly.
        if s.velocities.len() < 2 * 8 && mask.is_none() {
            let mut sum = [0.; 3];
            for (&[x, y, z], &m) in s.velocities.iter().zip(&s.masses) {
                sum[0] += m * x * y;
                sum[1] += m * x * z;
                sum[2] += m * y * z;
            }
            return sum;
        }
        self.quadratic::<true>(s, mask)
    }

    pub(crate) fn kinetic(self, s: &System, mask: &[u8]) -> f64 {
        0.5 * MASS_VELOCITY_TO_EV * self.quadratic::<false>(s, Some(mask))[0]
    }

    pub(crate) fn max_force(self, forces: &[Vec3], mask: Option<&[u8]>) -> f64 {
        let (start, mut max) = match self {
            Cpu::Portable => (0, 0_f64),
            #[cfg(target_arch = "x86_64")]
            Cpu::Wide(token) => {
                // SAFETY: token certifies the selected ISA.
                unsafe { wide::maximum(token, forces, mask) }
            }
        };
        for (i, &f) in forces.iter().enumerate().skip(start) {
            if mask.is_none_or(|m| m[i] != 0) {
                max = max.max(dot(f, f));
            }
        }
        if max.is_normal() {
            return max.sqrt();
        }
        // A squared maximum of zero can hide nonzero components.
        // Revisit only exceptional reductions, with the original mask.
        forces
            .iter()
            .enumerate()
            .filter(|&(i, _)| mask.is_none_or(|m| m[i] != 0))
            .map(|(_, &f)| crate::geometry::force_norm(f))
            .fold(0., f64::max)
    }
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use crate::avx512::{Avx512, V, ZERO, lanes, mask8, vector, xyz8};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn square([x, y, z]: [V; 3]) -> V {
        _mm512_add_pd(
            _mm512_add_pd(_mm512_mul_pd(x, x), _mm512_mul_pd(y, y)),
            _mm512_mul_pd(z, z),
        )
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma,popcnt")]
    pub(super) fn displacement(
        _: Avx512,
        positions: &[Vec3],
        origin: &[Vec3],
        cohort: Option<&[u8]>,
        selected: Option<&[u8]>,
    ) -> (usize, usize, [f64; 8]) {
        let mut sum = ZERO;
        let mut n = 0;
        let chunks = positions.as_chunks::<8>().0;
        for (i, (p, start)) in chunks.iter().zip(origin.as_chunks::<8>().0).enumerate() {
            let keep = mask8(cohort, i) & mask8(selected, i);
            n += keep.count_ones() as usize;
            let (a, b) = (xyz8(p), xyz8(start));
            let norm = square(std::array::from_fn(|k| _mm512_sub_pd(a[k], b[k])));
            sum = _mm512_mask_add_pd(sum, keep, sum, norm);
        }
        (chunks.len() * 8, n, lanes(sum))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    pub(super) fn quadratic<const SHEAR: bool>(
        _: Avx512,
        s: &System,
        mask: Option<&[u8]>,
    ) -> (usize, [[f64; 8]; 3]) {
        let mut sums = [ZERO; 3];
        let speeds = s.velocities.as_chunks::<8>().0;
        for (i, (v, &m)) in speeds.iter().zip(s.masses.as_chunks::<8>().0).enumerate() {
            let mass = vector(m);
            let keep = mask8(mask, i);
            let xyz = xyz8(v);
            if SHEAR {
                for (k, (a, b)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
                    let term = _mm512_mul_pd(_mm512_mul_pd(mass, xyz[a]), xyz[b]);
                    sums[k] = _mm512_mask_add_pd(sums[k], keep, sums[k], term);
                }
            } else {
                let term = _mm512_mul_pd(mass, square(xyz));
                sums[0] = _mm512_mask_add_pd(sums[0], keep, sums[0], term);
            }
        }
        (speeds.len() * 8, sums.map(lanes))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    pub(super) fn maximum(_: Avx512, forces: &[Vec3], mask: Option<&[u8]>) -> (usize, f64) {
        let chunks = forces.as_chunks::<8>().0;
        let mut max = ZERO;
        for (i, f) in chunks.iter().enumerate() {
            max = _mm512_mask_max_pd(max, mask8(mask, i), max, square(xyz8(f)));
        }
        (chunks.len() * 8, _mm512_reduce_max_pd(max))
    }
}
