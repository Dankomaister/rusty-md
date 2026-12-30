//! Dense hidden layer. Tile both axes so each weight block can serve
//! forward and reverse passes before moving on to the next eight neurons.
use super::parameters::Network;
use crate::avx512::{V, ZERO, horizontal, lanes, tanh, transpose, vector};
use std::arch::x86_64::*;

// Single-site batches load a whole row. Eight-site batches broadcast
// individual coefficients. Keeping scalar rows in a cache-aligned tile
// avoids a full vector spill on each scalar access with older LLVM.
#[repr(align(64))]
struct Tile([[f64; 8]; 8]);

pub(super) struct Dense {
    blocks: Vec<Tile>,
    biases: Vec<V>,
    outputs: Vec<V>,
    offset: f64,
}

impl Dense {
    pub fn pack(network: Network) -> Self {
        let hidden = network.bias.len();
        let dim = network.weights.len() / hidden;
        let mut blocks = Vec::new();
        let mut biases = Vec::new();
        let mut outputs = Vec::new();
        let tile = |a: &[f64], start| {
            vector(std::array::from_fn(|i| {
                a.get(start + i).copied().unwrap_or(0.)
            }))
        };
        for i in (0..hidden).step_by(8) {
            biases.push(tile(&network.bias, i));
            outputs.push(tile(&network.readout, i));
            for j in (0..dim).step_by(8) {
                blocks.push(Tile(std::array::from_fn(|lane| {
                    let k = i + lane;
                    if k >= hidden {
                        [0.; 8]
                    } else {
                        lanes(tile(&network.weights[k * dim..(k + 1) * dim], j))
                    }
                })));
            }
        }
        Self {
            blocks,
            biases,
            outputs,
            offset: network.offset,
        }
    }

    /// Reuse a tile for up to three adjacent sites of the same element.
    /// This leaves room for 24 independent forward sums in registers.
    /// Each descriptor buffer is padded to eight at setup.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    pub fn evaluate<const E: bool, const S: usize>(
        &self,
        q: [&[f64]; S],
        gradient: [&mut [f64]; S],
    ) -> f64 {
        let inputs = q.map(|x| x.as_chunks::<8>().0);
        let width = inputs[0].len();
        for data in inputs {
            assert_eq!(width, data.len());
        }
        let mut gradient = gradient.map(|g| {
            g.fill(0.);
            g.as_chunks_mut::<8>().0
        });
        for g in &gradient {
            assert_eq!(width, g.len());
        }
        let mut energy = ZERO;
        for ((tile, &bias), &readout) in self
            .blocks
            .chunks_exact(width)
            .zip(&self.biases)
            .zip(&self.outputs)
        {
            let mut rows = [[ZERO; 8]; S];
            for (j, w) in tile.iter().enumerate() {
                let x = inputs.map(|v| vector(v[j]));
                for (i, &weight) in w.0.iter().enumerate() {
                    let weight = vector(weight);
                    for s in 0..S {
                        rows[s][i] = _mm512_fmadd_pd(weight, x[s], rows[s][i]);
                    }
                }
            }
            let mut factors = [[0.; 8]; S];
            for i in 0..S {
                let y = tanh(_mm512_sub_pd(horizontal(rows[i]), bias));
                if E {
                    energy = _mm512_fmadd_pd(readout, y, energy);
                }
                factors[i] = lanes(_mm512_mul_pd(
                    readout,
                    _mm512_fnmadd_pd(y, y, _mm512_set1_pd(1.)),
                ));
            }
            for (j, w) in tile.iter().enumerate() {
                let mut sums: [V; S] = std::array::from_fn(|s| vector(gradient[s][j]));
                for (k, &weight) in w.0.iter().enumerate() {
                    let weight = vector(weight);
                    for s in 0..S {
                        sums[s] = _mm512_fmadd_pd(weight, _mm512_set1_pd(factors[s][k]), sums[s]);
                    }
                }
                for (g, sum) in gradient.iter_mut().zip(sums) {
                    g[j] = lanes(sum);
                }
            }
        }
        _mm512_reduce_add_pd(energy) - S as f64 * self.offset
    }
}

impl Dense {
    /// Evaluate eight environments of one species. A weight now
    /// broadcasts across centers. Each lane does a complete dot product,
    /// avoiding a horizontal reduction per hidden neuron and center.
    /// Both sweeps use the same weight tile while it is still hot.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    pub fn evaluate_eight<const E: bool>(
        &self,
        sites: [(&[f64], &mut [f64]); 8],
        q: &mut [V],
        gradient: &mut [V],
    ) -> f64 {
        let inputs = sites.each_ref().map(|(x, _)| x.as_chunks::<8>().0);
        let width = q.len() / 8;
        for x in inputs {
            assert_eq!(x.len(), width);
        }
        let q = q.as_chunks_mut::<8>().0;
        for (j, chunk) in q.iter_mut().enumerate() {
            let mut rows = [ZERO; 8];
            for i in 0..8 {
                rows[i] = vector(inputs[i][j]);
            }
            *chunk = transpose(rows);
        }
        let gradient = gradient.as_chunks_mut::<8>().0;
        assert_eq!(gradient.len(), width);
        let result = self.columns::<E>(q, gradient, u8::MAX);
        let mut outputs = sites.map(|(_, g)| g.as_chunks_mut::<8>().0);
        for dst in &outputs {
            assert_eq!(dst.len(), width);
        }
        for (j, &chunk) in gradient.iter().enumerate() {
            for (dst, v) in outputs.iter_mut().zip(transpose(chunk)) {
                dst[j] = lanes(v);
            }
        }
        result
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    pub fn columns<const E: bool>(&self, q: &[[V; 8]], gradient: &mut [[V; 8]], mask: u8) -> f64 {
        let width = q.len();
        let mut energy = ZERO;
        let v = _mm512_set1_pd;
        for (block, ((tile, &bias), &readout)) in self
            .blocks
            .chunks_exact(width)
            .zip(&self.biases)
            .zip(&self.outputs)
            .enumerate()
        {
            let mut sums = [ZERO; 8];
            for (x, w) in q.iter().zip(tile) {
                for (k, &a) in x.iter().enumerate() {
                    for (h, sum) in sums.iter_mut().enumerate() {
                        *sum = _mm512_fmadd_pd(a, v(w.0[h][k]), *sum);
                    }
                }
            }
            // Keeping neuron indices constant avoids spilling the eight
            // activations to the stack in the middle of the tile.
            let mut activate = |h: usize| {
                let y = tanh(_mm512_sub_pd(sums[h], v(lanes(bias)[h])));
                let c = v(lanes(readout)[h]);
                if E {
                    energy = _mm512_fmadd_pd(y, c, energy);
                }
                _mm512_mul_pd(c, _mm512_fnmadd_pd(y, y, v(1.)))
            };
            let factors = [
                activate(0),
                activate(1),
                activate(2),
                activate(3),
                activate(4),
                activate(5),
                activate(6),
                activate(7),
            ];
            for (dst, w) in gradient.iter_mut().zip(tile) {
                let mut sum = if block == 0 { [ZERO; 8] } else { *dst };
                for (h, &factor) in factors.iter().enumerate() {
                    for (k, a) in sum.iter_mut().enumerate() {
                        *a = _mm512_fmadd_pd(factor, v(w.0[h][k]), *a);
                    }
                }
                *dst = sum;
            }
        }
        _mm512_reduce_add_pd(_mm512_maskz_mov_pd(mask, energy))
            - mask.count_ones() as f64 * self.offset
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{avx512::Avx512, random::Stream};

    #[test]
    fn eight_site_energy_and_each_input_derivative() {
        if Avx512::detect().is_none() {
            return;
        }
        let mut rng = Stream::new(28, 891);
        for (dim, hidden) in [
            (1usize, 1),
            (3, 17),
            (8, 8),
            (29, 63),
            (68, 120),
            (480, 19),
            (11, 1024),
        ] {
            let width = dim.next_multiple_of(8);
            let mut random = |n| (0..n).map(|_| rng.normal() * 0.2).collect::<Vec<_>>();
            let model = Network {
                weights: random(dim * hidden),
                bias: random(hidden),
                readout: random(hidden),
                offset: 0.72,
            };
            let mut sites: [_; 8] = std::array::from_fn(|_| (random(width), vec![f64::NAN; width]));
            let mut expected = -8. * model.offset;
            let mut gradients = vec![vec![0.; width]; 8];
            for ((q, _), g) in sites.iter().zip(&mut gradients) {
                for (h, w) in model.weights.chunks_exact(dim).enumerate() {
                    let y =
                        (q.iter().zip(w).map(|(x, w)| x * w).sum::<f64>() - model.bias[h]).tanh();
                    expected += y * model.readout[h];
                    for (dst, x) in g.iter_mut().zip(w) {
                        *dst += model.readout[h] * (1. - y * y) * x;
                    }
                }
            }
            let dense = Dense::pack(model);
            let mut q = vec![vector([f64::NAN; 8]); width];
            let mut g = q.clone();
            for energy in [true, false] {
                let input = sites
                    .each_mut()
                    .map(|(q, g)| (q.as_slice(), g.as_mut_slice()));
                // SAFETY: this test is gated by the full CPU/OS check above.
                unsafe {
                    if energy {
                        let e = dense.evaluate_eight::<true>(input, &mut q, &mut g);
                        assert!((e - expected).abs() < 2e-12);
                    } else {
                        dense.evaluate_eight::<false>(input, &mut q, &mut g);
                    }
                }
                for ((_, actual), reference) in sites.iter_mut().zip(&gradients) {
                    for (x, y) in actual.iter().zip(reference) {
                        assert!((x - y).abs() < 2e-13);
                    }
                    actual.fill(f64::NAN);
                }
            }
        }
    }
}
