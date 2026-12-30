//! Exercise model-shape boundaries and arbitrary layouts independently of
//! the installed potentials. An angular cutoff can exceed the radial one.
mod common;
use common::*;
use rusty_md::{Backend, Cell, Nep4, Settings, Simulation, System, Vec3};
use std::fmt::Write as _;

fn model([nr, na]: [usize; 2], [br, ba]: [usize; 2], l: usize, mask: u8, hidden: usize) -> Nep4 {
    let mut source = format!(
        "nep4 1 C\ncutoff 3.65 5.13 0 0\nn_max {} {}\nbasis_size {} {}\nl_max {l}",
        nr - 1,
        na - 1,
        br - 1,
        ba - 1
    );
    for bit in 0..6 {
        write!(source, " {}", (mask >> bit) & 1).unwrap();
    }
    write!(source, "\nANN {hidden} 0\n").unwrap();
    let width = nr + na * (l + mask.count_ones() as usize);
    let params = hidden * (width + 2) + 1 + nr * br + na * ba;
    for k in 0..params {
        let v = ((k * 157 + 3) % 211) as i32 - 105;
        write!(source, "{v}e-3 ").unwrap();
    }
    source.push_str(&"1 ".repeat(width));
    source.parse().unwrap()
}

fn primitive() -> System {
    // Left-handed skew cell with self images in both neighbor shells.
    System::new(
        Cell::new([[3.2, 0., 0.], [1.2, 3.8, 0.], [-1.3, -1.7, -3.9]]).unwrap(),
        ["C"; 3],
        vec![[0.1, 0., 1.5], [1.9, -1.75, 0.2], [0.2, 1.3, 1.67]],
    )
    .unwrap()
}

fn compare_models(m: Nep4, s: &System) {
    let run = |backend| {
        Simulation::new(
            s.clone(),
            m.clone(),
            Settings {
                backend,
                ..Settings::default()
            },
        )
        .unwrap()
    };
    let first = run(Backend::Portable);
    for backend in backends() {
        let other = run(backend);
        let a = first.sample().unwrap();
        let b = other.sample().unwrap();
        close(a.potential.unwrap(), b.potential.unwrap(), 2e-11, 1e-11);
        for (x, y) in a
            .virial
            .unwrap()
            .into_iter()
            .flatten()
            .zip(b.virial.unwrap().into_iter().flatten())
        {
            close(x, y, 2e-10, 1e-11);
        }
        for (&x, &y) in first
            .forces()
            .iter()
            .flatten()
            .zip(other.forces().iter().flatten())
        {
            close(x, y, 2e-10, 1e-11);
        }
    }
}

#[test]
fn irregular_channels_and_all_optional_switch_combinations() {
    let s = primitive();
    for flags in 0..64 {
        // Vary both dense-transform tails independently of packet occupancy.
        let k = flags as usize;
        let m = model(
            [k % 11 + 1, k % 13 + 1],
            [k % 7 + 1, k % 9 + 1],
            4 + k % 5,
            flags,
            k % 17 + 1,
        );
        compare_models(m, &s);
    }
    for l in 0..=3 {
        let m = model([1, 1], [1, 1], l, 0, 1);
        compare_models(m.clone(), &s);
        for backend in backends() {
            check_derivatives(&s, m.clone().into(), backend, &[0, 1, 2], 1e-8);
        }
    }
    // Maximum descriptor width and maximum neuron count, respectively.
    compare_models(model([32, 32], [32, 32], 8, 63, 23), &s);
    compare_models(model([12, 3], [8, 14], 3, 7, 1024), &s);
}

#[test]
fn angular_tiles_in_full_and_partial_site_batches() {
    // At most two packets per center keep the eight-site path live
    // even at degree eight. Vary the number of trailing sites as well
    // as the number of full eight-channel tiles preceding the last one.
    let positions: Vec<Vec3> = (0..17)
        .map(|i| {
            [
                2. + 1.53 * (i % 3) as f64 + 0.02 * i as f64,
                2. + 1.71 * (i / 3 % 3) as f64 - 0.01 * i as f64,
                2. + 1.94 * (i / 9) as f64 + 0.04 * (i % 7) as f64,
            ]
        })
        .collect();
    for l in 1..=8 {
        let flags = match l {
            1 => 2,
            2 => 7,
            3 => 31,
            _ => 63,
        };
        for channels in 1..=32 {
            let tiles = (channels - 1) / 8;
            let n = 9 + (l + 2 * tiles) % 9;
            let s = System::new(
                Cell::orthorhombic([12.; 3]).unwrap(),
                vec!["C"; n],
                positions[..n].to_vec(),
            )
            .unwrap();
            for mask in [0, flags] {
                let fit = model([l, channels], [6, 9], l, mask, 19);
                compare_models(fit.clone(), &s);
                if matches!((l, channels, mask), (8, 25 | 28, 63)) {
                    for backend in backends() {
                        check_derivatives(&s, fit.clone().into(), backend, &[1, 7, n - 1], 3e-7);
                    }
                }
            }
        }
    }
}

#[test]
fn angular_batches_mix_recovered_bonds_with_ordinary_neighbors() {
    // Five isolated triangles and a dimer. Several negative coordinates
    // wrap onto the face in binary64, and some bonds square to zero.
    // Vary which site supplies each lane in the two full batches.
    let cell = Cell::orthorhombic([20., 20., 96.]).unwrap();
    let mut positions = Vec::new();
    for (i, r) in [-1e-300, 1e-157, 2.3, -1e-8, 1e-200, -1e-300]
        .into_iter()
        .enumerate()
    {
        let z = 16. * i as f64;
        positions.push([0., 0., z]);
        positions.push([r, 0., z]);
        if i < 5 {
            positions.push([1.4, 1.1, z + 0.25]);
        }
    }
    // An additional lattice translation leaves the shorter axes intact.
    positions[0][2] += 3. * 96.;
    for channels in [1, 2, 3, 9, 18, 27] {
        let fit = model([5, channels], [7, 9], 5, 63, 23);
        for _ in 0..4 {
            let system = System::new(cell, ["C"; 17], positions.clone()).unwrap();
            compare_models(fit.clone(), &system);
            positions.rotate_left(5);
        }
    }
}

#[test]
fn rotation_lattice_translation_and_supercell_covariance() {
    // Rodrigues rotation about (1,1,1)/sqrt(3).
    let rotate = |v: Vec3| -> Vec3 {
        let (s, c) = 0.937_f64.sin_cos();
        std::array::from_fn(|i| {
            v[i] * c
                + (1. - c) * v.iter().sum::<f64>() / 3.
                + s * (v[(i + 2) % 3] - v[(i + 1) % 3]) / 3f64.sqrt()
        })
    };
    let m = model([8, 5], [6, 9], 8, 63, 29);
    let s = primitive();
    let base = Simulation::new(s.clone(), m.clone(), Settings::default()).unwrap();
    let sample = base.sample().unwrap();
    let mut changed = s.replicate([2, 3, 2]).unwrap();
    changed.cell = Cell::new(changed.cell.vectors().map(rotate)).unwrap();
    for (i, p) in changed.positions.iter_mut().enumerate() {
        let shift = changed
            .cell
            .cartesian([i as f64 - 17., (i % 2) as f64, -3.]);
        *p = std::array::from_fn(|k| rotate(*p)[k] + shift[k]);
    }
    let rotated = sample.virial.unwrap().map(rotate);
    let expected: [Vec3; 3] =
        std::array::from_fn(|k| rotate(std::array::from_fn(|j| rotated[j][k])));
    for backend in backends() {
        let replica = Simulation::new(
            changed.clone(),
            m.clone(),
            Settings {
                backend,
                workers: common::workers_for(backend, 3),
                ..Settings::default()
            },
        )
        .unwrap();
        let observed = replica.sample().unwrap();
        close(
            observed.potential.unwrap() / 12.,
            sample.potential.unwrap(),
            1e-11,
            1e-11,
        );
        for (k, row) in observed.virial.unwrap().into_iter().enumerate() {
            for (j, entry) in row.into_iter().enumerate() {
                close(entry / 12., expected[j][k], 1e-10, 1e-11);
            }
        }
        for (i, &f) in replica.forces().iter().enumerate() {
            for (a, b) in f.into_iter().zip(rotate(base.forces()[i % 3])) {
                close(a, b, 1e-10, 1e-11);
            }
        }
    }
}

#[test]
fn short_rows_at_every_projection_width() {
    // The skew wire has exactly two nonzero self images per atom.
    let wire = System::new(
        Cell::new([[3., 1., -1.], [2., 240., 0.], [-1., 0.2, 16.]]).unwrap(),
        ["C"; 17],
        (0..17).map(|i| [1.32, 14. * i as f64, 0.5]).collect(),
    )
    .unwrap();
    // Two batches and a tail for each center in these independent trimers.
    // Include angular-only edges, active radial edges and skin entries.
    let points: Vec<Vec3> = (0..17)
        .flat_map(|i| {
            let z = 8. + 14. * i as f64;
            let x = 2.1 + 0.2 * i as f64;
            [[0., 1.5, z], [x, 1.3, z + 0.02], [2.5, 4.2, z - 0.8]]
        })
        .collect();
    let groups = System::new(
        Cell::orthorhombic([21., 22., 240.]).unwrap(),
        ["C"; 51],
        points,
    )
    .unwrap();
    for n in 1..=32 {
        let l = n % 9;
        let flags = match l {
            0 => 0,
            1 => 2,
            2 => 7,
            3 => 31,
            _ => 63,
        };
        let m = model(
            [n, 33 - n],
            [1 + (13 * n) % 32, 1 + (21 * n) % 32],
            l,
            flags,
            7 + n,
        );
        for s in [&wire, &groups] {
            compare_models(m.clone(), s);
        }
        if n == 17 || n == 28 {
            for backend in backends() {
                check_derivatives(&groups, m.clone().into(), backend, &[0, 14, 39], 2e-8);
                check_derivatives(&wire, m.clone().into(), backend, &[0, 16], 2e-8);
            }
        }
    }
}

#[test]
fn odd_angular_order_and_derivative_row_boundaries() {
    // Fifteen angular orders at degree eight leave an unpaired order.
    // The total network width is 127, 128 or 129. Adjacent environments
    // can start in the same block or straddle a block boundary.
    let cell = primitive();
    let repeated = cell.replicate([3, 1, 1]).unwrap();
    for radial in 7..=9 {
        let fit = model([radial, 15], [9, 16], 8, 0, 7);
        compare_models(fit.clone(), &cell);
        compare_models(fit.clone(), &repeated);
        for backend in backends() {
            check_derivatives(&cell, fit.clone().into(), backend, &[0, 2], 1e-8);
        }
    }
}
