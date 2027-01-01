//! Model-wide eligibility for the CUDA NEP kernels. Run once before
//! the rank fork. This classifies file data without constructing a CPU
//! potential, inspecting a trajectory or sampling the current species.
use crate::{Nep4, Result, invalid};

// The first field selects the mixed network width. The second enables
// the FP64 change of summation order for a wide, single-species matrix.
pub(super) fn select(model: &Nep4) -> Result<(usize, bool)> {
    match std::env::var("RMD_CUDA_PRECISION").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("fp64") => {
            let d = model.dimensions();
            // Use the same parameter and gain bounds as the mixed
            // network. All operations here still use double precision.
            let map = model.species().len() == 1
                && d.radial_basis <= d.radial
                && d.radial_basis * d.radial > 64
                && tile(model) != 0;
            Ok((0, map))
        }
        Ok("mixed") => Ok((mixed_tile(model), false)),
        _ => invalid("expected RMD_CUDA_PRECISION=fp64 or mixed"),
    }
}

// Two tanh terms with opposite readout weights can lose their entire
// signal, including its derivative, when FP32 erases a bias difference.
// Check magnitudes because tanh is odd. Equal magnitudes have no gap to
// preserve. Use the actual rounding errors of the two file parameters.
fn mixed_tile(model: &Nep4) -> usize {
    let width = tile(model);
    if width == 0 {
        return 0;
    }
    let d = model.dimensions();
    let h = d.hidden;
    let layer = h * (d.descriptors() + 2);
    let network = &model.parameters()[..model.species().len() * layer];
    let error = |x: f64| (x - f64::from(x as f32)).abs();
    for species in network.chunks_exact(layer) {
        let biases = &species[layer - 2 * h..layer - h];
        for (i, &a) in biases.iter().enumerate() {
            for &b in &biases[..i] {
                let gap = (a.abs() - b.abs()).abs();
                if gap != 0. && gap <= error(a) + error(b) {
                    return 0;
                }
            }
        }
    }
    width
}

// A zero tile always selects the complete FP64 CUDA path, including
// parameter preparation. See docs/CUDA_V010.md for the accuracy contract.
fn tile(model: &Nep4) -> usize {
    let d = model.dimensions();
    let inputs = d.descriptors();
    let h = d.hidden;
    let width = inputs.max(h);
    if width > 128
        || d.l_max > super::mixed::MAX_DEGREE
        || d.radial_basis.max(d.angular_basis) > 9
        || d.radial.max(d.angular) > 16
    {
        return 0;
    }
    // Leave room for a product of two file parameters in normal FP32.
    let raw = model.parameters();
    const MIN: f64 = 1. / (1_u64 << 63) as f64;
    if model
        .cutoffs()
        .iter()
        .flatten()
        .any(|r| !(0.0625..=64.).contains(r))
        || raw
            .iter()
            .any(|x| *x != 0. && !(MIN..=64.).contains(&x.abs()))
    {
        return 0;
    }
    let scales = &raw[raw.len() - inputs..];
    let layer = h * (inputs + 2);
    for weights in raw[..model.species().len() * layer].chunks_exact(layer) {
        let output = &weights[layer - h..];
        if output.iter().map(|x| x.abs()).sum::<f64>() > 256. {
            return 0;
        }
        // |tanh'| <= 1. This bounds the absolute response of the
        // readout to an input perturbation even if neurons cancel.
        for (q, &scale) in scales.iter().enumerate() {
            let mut gain = 0.;
            for (neuron, &out) in output.iter().enumerate() {
                let w = (weights[neuron * inputs + q] * scale).abs();
                if w > 1. {
                    return 0;
                }
                gain += w * out.abs();
            }
            if gain > 8. {
                return 0;
            }
        }
    }
    if width <= 64 { 64 } else { 128 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unresolved_bias_gaps_disable_both_mixed_network_widths() {
        for h in [2, 65] {
            let fit = |b: f64| {
                let mut raw = vec![0.; 2 * h * 4 + 1 + 8 + 2];
                // Only the second species has a sensitive pair of neurons.
                let i = h * 4;
                raw[i] = 1.;
                raw[i + 2] = 1.;
                raw[i + 2 * h] = 31.4999991;
                raw[i + 2 * h + 1] = b;
                raw[i + 3 * h] = 4.;
                raw[i + 3 * h + 1] = -4.;
                raw[8 * h + 9..].fill(1.);
                let values = raw.iter().map(f64::to_string).collect::<Vec<_>>().join(" ");
                format!("nep4 2 C Si\ncutoff 4 2 0 0\nn_max 0 0\nbasis_size 0 0\nl_max 1 0 0\nANN {h} 0\n{values}")
                    .parse::<Nep4>()
                    .unwrap()
            };
            for b in [31.5000009, -31.5000009] {
                assert_eq!(mixed_tile(&fit(b)), 0);
            }
            for b in [31.4999991, 31.51] {
                assert_eq!(mixed_tile(&fit(b)), if h == 2 { 64 } else { 128 });
            }
        }
    }

    #[test]
    fn one_sensitive_neuron_keeps_the_entire_fit_in_double_precision() {
        let fit = |input: f64, output: f64, scale: f64| {
            let s = format!(
                "nep4 1 C\ncutoff 4 2 0 0\nn_max 0 0\nbasis_size 0 0\nl_max 1 0 0\nANN 1 0\n\
                 {input} 0 0 {output} 0 1 1 {scale} 1"
            );
            s.parse::<Nep4>().unwrap()
        };
        assert_eq!(tile(&fit(0.5, 2., 1.)), 64);
        assert_eq!(tile(&fit(0.5, 2., 3.)), 0);
        assert_eq!(tile(&fit(0.5, 17., 1.)), 0);
        assert_eq!(tile(&fit(1e-80, 2., 1.)), 0);
        assert_eq!(tile(&fit(1e-30, 1e30, 1.)), 0);
    }
}
