//! Exercise model-shape boundaries and arbitrary layouts independently of
//! the installed potentials. An angular cutoff can exceed the radial one.
mod common;
use common::*;
use rusty_md::{Backend, Cell, Nep4, Settings, Simulation, System, Vec3};
use std::fmt::Write as _;

fn model(channels: [usize; 2], basis: [usize; 2], l: usize, mask: u8, hidden: usize) -> Nep4 {
    compound("C", channels, basis, l, mask, hidden)
}

fn compound(
    elements: &str,
    [nr, na]: [usize; 2],
    [br, ba]: [usize; 2],
    l: usize,
    mask: u8,
    hidden: usize,
) -> Nep4 {
    let types = elements.split_whitespace().count();
    let mut source = format!(
        "nep4 {types} {elements}\ncutoff 3.65 5.13 0 0\nn_max {} {}\nbasis_size {} {}\nl_max {l}",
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
    let params = types * hidden * (width + 2) + 1 + types * types * (nr * br + na * ba);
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

#[cfg(feature = "cuda")]
#[test]
fn cuda_projection_storage_can_grow_without_a_longer_neighbor_row() -> rusty_md::Result<()> {
    let Some(backend) = required_cuda() else {
        return Ok(());
    };
    // At step four the two halves of each cluster cross. Padding rises
    // from one to two warps per site. The initial 64-entry neighbor
    // stride still suffices for every site, including the crossing.
    const N: usize = 25 * 42;
    let xyz = (0..N)
        .map(|i| {
            let j = i % 42;
            [
                if j < 21 { 16. } else { 48. },
                (j % 7) as f64 / 2.,
                (16 * (i / 42)) as f64 + (j / 7) as f64 / 2.,
            ]
        })
        .collect();
    let mut system = System::new(Cell::orthorhombic([128., 32., 400.])?, ["C"; N], xyz)?;
    for (p, v) in system.positions.iter().zip(&mut system.velocities) {
        v[0] = (32. - p[0]) / 4.;
    }
    let fit = model([2, 2], [2, 2], 2, 0, 7);
    let start = |period| {
        Simulation::new(
            system.clone(),
            fit.clone(),
            Settings {
                backend: single_device(backend),
                sampling: rusty_md::Sampling::Full(period),
                ..Settings::default()
            },
        )
    };
    let mut batch = start(8)?;
    let mut split = start(4)?;
    assert_eq!(batch.try_statistics()?.buffered_entries, N * 20);
    batch.advance(8)?;
    split.advance(4)?;
    assert_eq!(split.try_statistics()?.buffered_entries, N * 41);
    let mixed = std::env::var("RMD_CUDA_PRECISION").as_deref() == Ok("mixed");
    check(&split, split.try_system()?.clone(), &fit, mixed)?;
    split.advance(4)?;
    assert_eq!(batch.try_statistics()?.buffered_entries, N * 20);
    assert_eq!(batch.try_statistics()?.force_evaluations, 9);
    assert_eq!(batch.try_system()?, split.try_system()?);
    assert_eq!(batch.try_forces()?, split.try_forces()?);
    assert_eq!(batch.try_sample()?, split.try_sample()?);

    // The first insertion creates an alternate with room for another
    // quarter of the population. At the crossing, 64*N packed slots
    // exceed even that reserve of 48 slots per allocated row, while
    // 41 neighbors still fit the stride. Two more edits return to the
    // grown allocation with two additional rows. Exercise both the
    // factored moments and the species queue in the mixed kernels.
    for model in [fit.clone(), compound("C Si", [2, 2], [2, 2], 2, 0, 7)] {
        let mut edited = Simulation::new(
            system.clone(),
            model.clone(),
            Settings {
                backend: single_device(backend),
                ..Settings::default()
            },
        )?;
        edited.insert(rusty_md::Atom::new("C", [80., 2., 2.])?)?;
        edited.advance(4)?;
        assert_eq!(edited.try_statistics()?.buffered_entries, N * 41);
        for i in 1..=2 {
            edited.insert(rusty_md::Atom::new("C", [80. + i as f64, 2., 2.])?)?;
            let state = edited.try_system()?.clone();
            assert_eq!(state.ids.len(), N + 1 + i);
            assert_eq!(edited.try_forces()?.len(), state.ids.len());
            check(&edited, state, &model, mixed)?;
        }
        edited.advance(1)?;
        check(&edited, edited.try_system()?.clone(), &model, mixed)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn check(sim: &Simulation, state: System, fit: &Nep4, mixed: bool) -> rusty_md::Result<()> {
    let n = state.ids.len() as f64;
    let fresh = Simulation::new(
        state,
        fit.clone(),
        Settings {
            backend: Backend::Portable,
            skin: 0.,
            ..Settings::default()
        },
    )?;
    let (a, b) = (sim.try_sample()?.unwrap(), fresh.try_sample()?.unwrap());
    let (u, w, f) = if mixed {
        ((2e-6 * n, 2e-6), (1e-5 * n, 1e-5), (1e-4, 2e-5))
    } else {
        ((2e-11, 1e-11), (2e-10, 1e-11), (2e-10, 1e-11))
    };
    close(a.potential.unwrap(), b.potential.unwrap(), u.0, u.1);
    for (x, y) in a
        .virial
        .unwrap()
        .into_iter()
        .flatten()
        .zip(b.virial.unwrap().into_iter().flatten())
    {
        close(x, y, w.0, w.1);
    }
    for (&x, &y) in sim
        .try_forces()?
        .iter()
        .flatten()
        .zip(fresh.forces().iter().flatten())
    {
        close(x, y, f.0, f.1);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_radial_transforms_keep_angular_offsets_across_edits() -> rusty_md::Result<()> {
    let Some(backend) = required_cuda() else {
        return Ok(());
    };
    let mixed = std::env::var("RMD_CUDA_PRECISION").as_deref() == Ok("mixed");
    // Include a square transform, narrow and wide rectangular ones,
    // a basis wider than the radial outputs and both sides of 64.
    let state = primitive();
    for (nr, br) in [(9, 9), (13, 5), (16, 8), (8, 9), (8, 8)] {
        let fit = model([nr, 3], [br, 7], 4, 63, 23);
        let mut sim = Simulation::new(
            state.clone(),
            fit.clone(),
            Settings {
                backend,
                ..Settings::default()
            },
        )?;
        check(&sim, state.clone(), &fit, mixed)?;
        sim.advance(3)?;
        check(&sim, sim.try_system()?.clone(), &fit, mixed)?;
        sim.delete(state.ids[1])?;
        check(&sim, sim.try_system()?.clone(), &fit, mixed)?;
        sim.insert(rusty_md::Atom::new("C", state.positions[1])?)?;
        sim.advance(2)?;
        check(&sim, sim.try_system()?.clone(), &fit, mixed)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn split_shells(backend: Backend) -> rusty_md::Result<()> {
    let fit = model([9, 8], [9, 9], 4, 7, 64);
    let compare = |pos: Vec<Vec3>| -> rusty_md::Result<()> {
        let cell = Cell::orthorhombic([32.; 3])?;
        let state = System::new(cell, vec!["C"; pos.len()], pos)?;
        let make = |skin| {
            Simulation::new(
                state.clone(),
                fit.clone(),
                Settings {
                    backend,
                    skin,
                    ..Settings::default()
                },
            )
        };
        let a = make(0.)?;
        let b = make(0.6)?;
        assert!(a.try_statistics()?.buffered_entries < b.try_statistics()?.buffered_entries);
        check(&a, state.clone(), &fit, true)?;
        check(&b, state, &fit, true)?;
        for (x, y) in a
            .try_forces()?
            .iter()
            .flatten()
            .zip(b.try_forces()?.iter().flatten())
        {
            close(*x, *y, 2e-10, 1e-11);
        }
        let (a, b) = (a.try_sample()?.unwrap(), b.try_sample()?.unwrap());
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
        Ok(())
    };

    // Two inactive entries ahead of four 3 Å bonds can split
    // their quartet 2+2 across consecutive loads or join a split
    // quartet. Exercise the 32-, 64- and 96-bond boundaries.
    for count in [28, 29, 30, 31, 60, 62, 92, 94] {
        let mut pos = vec![[0.; 3], [5.5, 0., 0.], [0., 5.5, 0.]];
        for i in 0..count {
            let r = 1.25 + 1.3125 * (i as f64 / count as f64);
            let a = 2.4 * i as f64;
            let z = (i as f64 - 0.43 * count as f64) / (count as f64 * 4. / 7.);
            let xy = r * (1. - z * z).sqrt();
            pos.push([xy * a.cos(), xy * a.sin(), r * z]);
        }
        pos.extend([[3., 0., 0.], [0., 3., 0.], [0., 0., 3.], [-3., 0., 0.]]);
        compare(pos)?;
    }

    // Six distinct radii. Two opposite pairs cancel exactly and
    // the other two unit vectors sum to 6/4096 along x. Inserting a
    // zero between the middle pair moved the FP32 sum across the
    // threshold for full-precision evaluation.
    let a = 1. / 3_f64.sqrt();
    let b = 1. / 11_f64.sqrt();
    let x = 3. / 4096.;
    let y = (1_f64 - x * x).sqrt();
    let directions = [
        [-a; 3],
        [x, -y, 0.],
        [3. * b, b, b],
        [-3. * b, -b, -b],
        [a; 3],
        [x, y, 0.],
    ];
    let mut pos = vec![[0.; 3]];
    for (i, d) in directions.into_iter().enumerate() {
        pos.push(d.map(|t| t * (1.35 + i as f64 * 0.44)));
    }
    pos.insert(4, [5.5, 0., 0.]);
    compare(pos)
}

#[cfg(feature = "cuda")]
fn short_angular_rows(backend: Backend) -> rusty_md::Result<()> {
    // Each batch includes isolated atoms, ordinary shells with one to
    // four directions, and a fourth direction crossing the angular
    // cutoff at 5.13 in each sense without a neighbor-list rebuild.
    let mut positions = Vec::new();
    let mut transitions = Vec::new();
    for i in 0..130 {
        let start = positions.len();
        let delta = if i % 2 == 0 { 0.04 } else { -0.04 };
        let cluster = [
            [0.; 3],
            [1.1, -0.5, 1.3],
            [0.2, 2.4, -0.1],
            [-1.6, -0.3, 1.6],
            [5.13 - delta, 0., 0.],
        ];
        for &[x, y, z] in &cluster[..=i % 5] {
            positions.push([x + i as f64 * 16., y, z]);
        }
        if i % 5 == 4 {
            transitions.push((start, delta));
        }
    }
    let elements: Vec<_> = (0..positions.len())
        .map(|i| if i % 3 == 0 { "Si" } else { "C" })
        .collect();
    let cell = Cell::orthorhombic([130. * 16., 32., 32.])?;
    let mut state = System::new(cell, elements, positions)?;
    for &(i, delta) in &transitions {
        state.velocities[i + 4][0] = 2. * delta;
    }
    for l in 2..=4 {
        for mask in 0..8 {
            let fit = compound(
                "C Si",
                [4, 1 + 2 * mask as usize],
                [7, 9],
                l,
                mask,
                if mask % 2 == 0 { 48 } else { 96 },
            );
            let mut sim = Simulation::new(
                state.clone(),
                fit.clone(),
                Settings {
                    backend: single_device(backend),
                    skin: 0.6,
                    dt: 1.,
                    ..Settings::default()
                },
            )?;
            check(&sim, state.clone(), &fit, true)?;
            sim.advance(1)?;
            let end = sim.try_system()?;
            for &(i, delta) in &transitions {
                let d = end.positions[i + 4][0] - end.positions[i][0];
                assert_eq!(d.abs() > 5.13, delta > 0.);
            }
            assert_eq!(sim.try_statistics()?.neighbor_builds, 1);
            check(&sim, end.clone(), &fit, true)?;
        }
    }
    Ok(())
}

fn check_hidden_bias_gap(backend: Backend) -> rusty_md::Result<()> {
    // At r = 2 the cosine cutoff is 1/2, so the two pre-bias
    // activations are both 32. The two biases coincide in binary32.
    let fit: Nep4 = "nep4 1 C\ncutoff 4 2 0 0\nn_max 0 0\nbasis_size 0 0\n\
        l_max 1 0 0\nANN 2 0\n1 0 1 0 31.4999991 31.5000009 4 -4 0 64 0 1 1"
        .parse()?;
    let state = System::new(
        Cell::orthorhombic([16.; 3])?,
        ["C"; 2],
        vec![[4.; 3], [6., 4., 4.]],
    )?;
    let sim = Simulation::new(
        state,
        fit,
        Settings {
            backend,
            ..Settings::default()
        },
    )?;
    // Independent two-site expression and its radial derivative.
    let [a, b] = [31.4999991, 31.5000009].map(|bias| (32_f64 - bias).tanh());
    let energy = 8. * (a - b);
    let force = -64. * std::f64::consts::PI * (b * b - a * a);
    let sample = sim.try_sample()?.unwrap();
    close(sample.potential.unwrap(), energy, 2e-11, 1e-11);
    for (i, row) in sim.try_forces()?.iter().enumerate() {
        let expected = if i == 0 { force } else { -force };
        for (&value, target) in row.iter().zip([expected, 0., 0.]) {
            close(value, target, 2e-10, 1e-11);
        }
    }
    for (i, value) in sample.virial.unwrap().into_iter().flatten().enumerate() {
        close(value, if i == 0 { -2. * force } else { 0. }, 2e-10, 1e-11);
    }
    Ok(())
}

#[test]
fn two_carbon_readout_resolves_hidden_bias_gaps() -> rusty_md::Result<()> {
    for backend in backends() {
        check_hidden_bias_gap(backend)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_mixed_blocks_and_fp64_limits() -> rusty_md::Result<()> {
    use rusty_md::spatial::{Group, Selection};
    if std::env::var_os("RMD_CUDA_REQUIRED").is_none() {
        return Ok(());
    }
    // Keep every original test on its FP64 path. A child process can
    // opt in without mutating the environment of concurrent tests.
    if std::env::var("RMD_CUDA_PRECISION").as_deref() != Ok("mixed") {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .env("RMD_CUDA_PRECISION", "mixed")
            .args([
                "--exact",
                "cuda_mixed_blocks_and_fp64_limits",
                "--nocapture",
            ])
            .status()
            .unwrap();
        assert!(status.success());
        return Ok(());
    }
    let backend = required_cuda().unwrap();
    check_hidden_bias_gap(backend)?;
    short_angular_rows(backend)?;
    split_shells(single_device(backend))?;
    // The bias alone gives an isolated site 24*tanh(1) eV, enough
    // to request an FP64 readout. Two such sites follow a dimer in
    // the same correction block. Cover both network layouts, and
    // empty sites with and without neighbors in the skin.
    let high: Nep4 = "nep4 1 C\ncutoff 3 2 0 0\nn_max 0 0\nbasis_size 0 0\n\
                     l_max 1 0 0\nANN 1 0\n0.25 0.125 -1 24 0 1 1 1 1"
        .parse()?;
    for (n, gap, skin) in [(4, 6., 0.), (4, 3.2, 0.6), (385, 6., 0.)] {
        let mut xyz = vec![[0.; 3], [1.3, 0., 0.]];
        xyz.extend((2..n).map(|k| [0., gap * k as f64, 0.]));
        let cell = Cell::orthorhombic([32., (n + 3) as f64 * gap, 32.])?;
        let state = System::new(cell, vec!["C"; n], xyz)?;
        let sim = Simulation::new(
            state.clone(),
            high.clone(),
            Settings {
                backend: single_device(backend),
                skin,
                ..Settings::default()
            },
        )?;
        check(&sim, state, &high, true)?;
    }

    // Two buffered dimers cross the radial cutoff in opposite directions.
    // A row that becomes empty must discard its old gradient, even if a
    // large bias requests an FP64 readout on the next observation.
    for n in [4, 385] {
        let mut xyz = vec![[0.; 3], [2.98, 0., 0.], [0., 8., 0.], [3.02, 8., 0.]];
        xyz.extend((4..n).map(|k| [0., 5. * k as f64, 0.]));
        let cell = Cell::orthorhombic([32., (n + 4) as f64 * 5., 32.])?;
        let mut state = System::new(cell, vec!["C"; n], xyz)?;
        state.velocities[1][0] = 0.06;
        state.velocities[3][0] = -0.06;
        let mut sim = Simulation::new(
            state.clone(),
            high.clone(),
            Settings {
                backend: single_device(backend),
                skin: 0.6,
                dt: 1.,
                sampling: rusty_md::Sampling::Full(2),
                ..Settings::default()
            },
        )?;
        check(&sim, state, &high, true)?;
        for step in 0..=2 {
            if step > 0 {
                sim.advance(1)?;
            }
            let f = sim.try_forces()?;
            for (i, &force) in f[..4].iter().enumerate() {
                assert_eq!(force == [0.; 3], (i < 2) == (step != 0));
            }
        }
        assert_eq!(sim.try_statistics()?.neighbor_builds, 1);
        check(&sim, sim.try_system()?.clone(), &high, true)?;
    }

    // On the supplied fit the two C sites 0.63 Å apart contribute
    // over 10 eV, but the total is only -0.165 eV. The error in the
    // sum used to exceed both the portable and independent bounds.
    let fit = Nep4::read(common::model("FeCH"))?;
    // The second cluster has no short bonds, but a single site gives
    // over 19 eV. Correcting its energy must leave the forces unchanged.
    for name in ["cancellation", "readout"] {
        let state = System::read_xyz(format!("tests/fixtures/nep/{name}.xyz"))?;
        let start = |sampling| {
            Simulation::new(
                state.clone(),
                fit.clone(),
                Settings {
                    backend,
                    dt: 0.001,
                    skin: 0.6,
                    sampling,
                    ..Settings::default()
                },
            )
        };
        let mut sim = start(rusty_md::Sampling::Full(1))?;
        let mut quiet = start(rusty_md::Sampling::None)?;
        check(&sim, state, &fit, true)?;
        assert_eq!(quiet.try_forces()?, sim.try_forces()?);
        sim.advance(9)?;
        quiet.advance(9)?;
        assert_eq!(quiet.try_system()?, sim.try_system()?);
        assert_eq!(quiet.try_forces()?, sim.try_forces()?);
    }

    let mut cases: Vec<_> = (0..64)
        .map(|mask| {
            let k = usize::from(mask);
            (
                model(
                    [1 + k % 16, 1 + k % 9],
                    [1 + k % 9, 1 + k % 8],
                    4,
                    mask,
                    k + 1,
                ),
                true,
            )
        })
        .collect();
    cases.extend([
        (model([1, 1], [1, 1], 0, 0, 1), true),
        (model([16, 16], [9, 9], 4, 7, 128), true),
        (model([16, 16], [9, 9], 4, 7, 129), false),
        (model([8, 3], [9, 10], 4, 63, 23), false),
        (model([8, 3], [8, 7], 5, 63, 23), false),
    ]);
    for (fit, mixed) in cases {
        let run = |sampling| {
            Simulation::new(
                primitive(),
                fit.clone(),
                Settings {
                    backend,
                    dt: 0.1,
                    skin: 0.2,
                    sampling,
                    ..Settings::default()
                },
            )
        };
        let mut sim = run(rusty_md::Sampling::Full(1))?;
        let mut sparse = run(rusty_md::Sampling::Kinetic(3))?;
        // The primitive includes skew translations, repeated images
        // and a larger angular cutoff. Compare at the exact same state.
        for edit in 0..3 {
            let state = sim.try_system()?.clone();
            assert_eq!(sparse.try_system()?, &state);
            assert_eq!(sparse.try_forces()?, sim.try_forces()?);
            check(&sim, state, &fit, mixed)?;
            match edit {
                0 => {
                    sim.advance(3)?;
                    sparse.advance(1)?;
                    sparse.advance(2)?;
                }
                1 => {
                    let id = sim.try_system()?.ids[1];
                    sim.delete(id)?;
                    sparse.delete(id)?;
                }
                _ => {}
            }
        }
    }
    if supplied() {
        // All separations exceed 1/8 of the radial cutoff. The smallest
        // contacts still amplify error enough to spoil different fields.
        for (model, field) in [("C", "energy"), ("FeC_set_5", "stress"), ("YC", "force")] {
            let fit = Nep4::read(common::model(model))?;
            for radius in ["radial", "angular"] {
                let state =
                    System::read_xyz(format!("tests/fixtures/nep/contact-{field}-{radius}.xyz"))?;
                let sim = Simulation::new(
                    state.clone(),
                    fit.clone(),
                    Settings {
                        backend,
                        skin: 0.6,
                        ..Settings::default()
                    },
                )?;
                check(&sim, state, &fit, true)?;
            }
        }
        // Long, symmetry-equivalent rows can add the same rounding error
        // at every site. Compression tests energy, and smaller strains
        // near equilibrium test cancellation in the diagonal virial.
        let fit = Nep4::read(common::model("C"))?;
        // A vacancy breaks first-moment cancellation for its neighbors.
        // Repeated shells must still trigger FP64 there, even when
        // inactive images change which bonds share a warp.
        for skin in [0., 0.6] {
            let mut state = System::read_xyz(xyz("C"))?;
            state.thermalize(110., 123)?;
            let id = state.ids[state.ids.len() / 2];
            let mut sim = Simulation::new(
                state,
                fit.clone(),
                Settings {
                    backend,
                    dt: 0.01,
                    skin,
                    ..Settings::default()
                },
            )?;
            sim.advance(3)?;
            sim.delete(id)?;
            check(&sim, sim.try_system()?.clone(), &fit, false)?;
            sim.advance(1)?;
            check(&sim, sim.try_system()?.clone(), &fit, false)?;
        }
        // Displace one fcc sublattice uniformly. Opposite sites have
        // opposite moments, but their virial errors add coherently.
        let mut crystal = System::read_xyz(xyz("C"))?;
        let scale = |p: Vec3| p.map(|x| 0.99925 * x);
        crystal.cell = Cell::new(crystal.cell.vectors().map(scale))?;
        let side = crystal.cell.vectors()[0][0];
        let shift = [
            -0.004641611459825295,
            0.0033247318277570873,
            0.0012307704275167622,
        ];
        for p in &mut crystal.positions {
            *p = scale(*p);
            if (p[0] / side * 12.).round() as i32 % 2 != 0 {
                *p = std::array::from_fn(|k| p[k] + shift[k]);
            }
        }
        let sim = Simulation::new(
            crystal.clone(),
            fit.clone(),
            Settings {
                backend,
                skin: 0.6,
                ..Settings::default()
            },
        )?;
        check(&sim, crystal, &fit, true)?;
        for factor in [0.81, 0.99715, 1.00185, 1.0051] {
            let mut state = System::read_xyz(xyz("C"))?;
            let scale = |p: Vec3| p.map(|x| factor * x);
            state.cell = Cell::new(state.cell.vectors().map(scale))?;
            for p in &mut state.positions {
                *p = scale(*p);
            }
            state.thermalize(300., 529)?;
            let run = |sampling| {
                Simulation::new(
                    state.clone(),
                    fit.clone(),
                    Settings {
                        backend,
                        skin: 1.,
                        sampling,
                        ..Settings::default()
                    },
                )
            };
            let mut sim = run(rusty_md::Sampling::Full(1))?;
            // Every original row is symmetric. Require FP64 accuracy
            // here, then break the symmetry locally and by thermal motion.
            check(&sim, state.clone(), &fit, false)?;
            let mut sparse = run(rusty_md::Sampling::Kinetic(3))?;
            sim.delete(state.ids[0])?;
            sparse.delete(state.ids[0])?;
            check(&sim, sim.try_system()?.clone(), &fit, true)?;
            sim.advance(3)?;
            sparse.advance(1)?;
            sparse.advance(2)?;
            assert_eq!(sparse.try_system()?, sim.try_system()?);
            assert_eq!(sparse.try_forces()?, sim.try_forces()?);
            check(&sim, sim.try_system()?.clone(), &fit, true)?;
        }
    }
    // The isolated workspace keeps its full launch capacity. Only
    // compaction on the device knows how many centers are active.
    // Shrink and expand the same workspace across both mixed block
    // widths and a fit that stays on the FP64 path.
    for hidden in [31, 83, 129] {
        let fit = model([9, 8], [9, 6], 4, 3, hidden);
        let state = primitive();
        let options = Settings {
            backend,
            ..Settings::default()
        };
        let parent = Simulation::new(state.clone(), fit.clone(), options)?;
        for keep in [&[0, 2][..], &[1], &[0, 1, 2], &[1, 2]] {
            let ids = keep.iter().map(|&i| state.ids[i]).collect();
            let group = Group::dynamic(Selection::Ids(ids));
            let actual = parent.group_sample(&group)?;
            let selected = System::new(
                state.cell,
                vec!["C"; keep.len()],
                keep.iter().map(|&i| state.positions[i]).collect(),
            )?;
            let fresh = Simulation::new(selected, fit.clone(), options)?;
            let expected = fresh.try_sample()?.unwrap();
            assert_eq!(actual.potential, expected.potential);
            assert_eq!(actual.virial, expected.virial);
        }
    }

    // More live images per row than threads in either single-site
    // kernel. The skew cell avoids a symmetric shell of equal radii.
    let cell = Cell::new([
        [1.8123, 0., 0.],
        [0.1731, 1.8691, 0.],
        [-0.2563, 0.4091, 1.7139],
    ])?;
    let state = System::new(
        cell,
        ["C", "Si", "C"],
        vec![[0.1, 0.24, 0.32], [1.0, 1.14, 0.12], [0.35, 1.47, 1.43]],
    )?;
    for hidden in [57, 97] {
        let fit = compound("C Si", [9, 8], [9, 9], 4, 1, hidden);
        let mut sim = Simulation::new(
            state.clone(),
            fit.clone(),
            Settings {
                backend,
                skin: 0.,
                dt: 0.01,
                sampling: rusty_md::Sampling::Full(1),
                ..Settings::default()
            },
        )?;
        for _ in 0..3 {
            assert!(sim.try_statistics()?.buffered_entries > 3 * 256);
            check(&sim, sim.try_system()?.clone(), &fit, true)?;
            sim.advance(1)?;
        }
    }

    // At 1024 centers geometry packs four neighbors into a group.
    // Include empty groups and long rows in the same warp, then cross
    // the boundary with an edit.
    let fit = model([9, 8], [9, 7], 4, 7, 64);
    let mut positions = Vec::new();
    for i in 0..256 {
        let size = [1, 2, 3, 4, 5, 6, 7, 4][i % 8];
        for k in 0..size {
            let x = 16. * i as f64 + (k % 3) as f64;
            positions.push([x, (k / 3) as f64, 0.]);
        }
    }
    assert_eq!(positions.len(), 1024);
    let cell = Cell::orthorhombic([4096., 16., 16.])?;
    let state = System::new(cell, vec!["C"; positions.len()], positions)?;
    let mut sim = Simulation::new(
        state.clone(),
        fit.clone(),
        Settings {
            backend,
            skin: 0.2,
            sampling: rusty_md::Sampling::Full(1),
            ..Settings::default()
        },
    )?;
    check(&sim, state.clone(), &fit, true)?;
    sim.delete(state.ids[1])?;
    check(&sim, sim.try_system()?.clone(), &fit, true)?;

    // Both matrix widths, partial blocks and padded columns. A one-species
    // fit can use either radial layout. Cross each batch threshold with
    // an edit. In the compound, one species disappears and another enters.
    // Include unbatched compounds on both sides of the block-size and
    // gradient storage transitions for a 36-SM device.
    for (sites, channels, degree, mask, hidden) in [
        (72, [9, 7], 4, 3, 91),
        (73, [9, 7], 4, 3, 91),
        (145, [9, 7], 4, 3, 91),
        (181, [9, 7], 4, 3, 57),
        (384, [9, 7], 4, 3, 57),
        (192, [9, 7], 4, 3, 91),
        (193, [8, 3], 0, 0, 83),
        (385, [8, 1], 1, 0, 64),
        (385, [12, 9], 2, 7, 61),
        (193, [8, 10], 3, 31, 103),
        (385, [3, 3], 4, 3, 57),
        (193, [3, 3], 4, 3, 91),
        (1024, [9, 7], 4, 3, 57),
        (1024, [9, 7], 4, 3, 91),
        (1024, [5, 3], 0, 0, 83),
        (1024, [1, 1], 1, 0, 64),
        (1024, [12, 9], 2, 7, 61),
        (1024, [8, 10], 3, 31, 103),
        (1024, [16, 16], 4, 3, 128),
    ] {
        let (species, elements, inserted) = if sites == 1024 || sites < 192 {
            let mut rows: Vec<_> = (0..sites).map(|i| ["C", "N", "C"][i % 3]).collect();
            rows[2] = "Si";
            ("C Si Ar N", rows, "Ar")
        } else {
            ("C", vec!["C"; sites], "C")
        };
        let fit = compound(species, channels, [8, 7], degree, mask, hidden);
        let system = System::new(cell, elements, state.positions[..sites].to_vec())?;
        let mut sim = Simulation::new(
            system.clone(),
            fit.clone(),
            Settings {
                backend,
                dt: 0.01,
                skin: 0.2,
                sampling: rusty_md::Sampling::Full(1),
                ..Settings::default()
            },
        )?;
        check(&sim, system.clone(), &fit, true)?;
        // Isolated samples reuse the layout and capacity of the parent.
        // Include the full sparse row layout, with long rows near the tail
        // of the isolated assembly grid as well as tiny selections.
        for n in [19, 0, 1, 23]
            .into_iter()
            .chain((sites == 1024).then_some(sites))
        {
            let group = Group::dynamic(Selection::Ids(system.ids[..n].to_vec()));
            if n == 0 {
                let error = sim.group_sample(&group).unwrap_err();
                assert!(error.to_string().contains("empty group"), "{error}");
                continue;
            }
            let actual = sim.group_sample(&group)?;
            let subset = System::new(
                cell,
                system.species[..n].to_vec(),
                system.positions[..n].to_vec(),
            )?;
            let control = Simulation::new(subset, fit.clone(), Settings::default())?;
            let expected = control.try_sample()?.unwrap();
            close(
                actual.potential.unwrap(),
                expected.potential.unwrap(),
                2e-6 * n as f64,
                2e-6,
            );
            for (x, y) in actual
                .virial
                .unwrap()
                .into_iter()
                .flatten()
                .zip(expected.virial.unwrap().into_iter().flatten())
            {
                close(x, y, 1e-5 * n as f64, 1e-5);
            }
        }
        sim.delete(system.ids[2])?;
        check(&sim, sim.try_system()?.clone(), &fit, true)?;
        sim.insert(rusty_md::Atom::new(inserted, system.positions[2])?)?;
        sim.advance(3)?;
        check(&sim, sim.try_system()?.clone(), &fit, true)?;
    }

    // Each corner of an isolated box has a large first angular moment.
    // The squared invariant would overflow the scaled FP16 input even
    // though its network weight is small. Require FP64 site correction.
    let fit: Nep4 = "nep4 1 C
cutoff 7 6 0 0
n_max 0 0
basis_size 0 0
l_max 1 0 0
ANN 1 0
0.01 0.00004 0 1 0 1 64 1 1"
        .parse()?;
    let mut corners = Vec::new();
    for i in 0..48 {
        for j in 0..8 {
            corners.push([
                16. * i as f64 + (j & 1) as f64 * 1.125,
                (j >> 1 & 1) as f64 * 1.375,
                (j >> 2) as f64 * 2.25,
            ]);
        }
    }
    let boxes = System::new(Cell::orthorhombic([768., 16., 16.])?, ["C"; 384], corners)?;
    let sim = Simulation::new(
        boxes.clone(),
        fit.clone(),
        Settings {
            backend,
            ..Settings::default()
        },
    )?;
    check(&sim, boxes, &fit, false)?;

    // Every center has a very short bond. Its full energy and all
    // derivatives must be corrected, including contributions from
    // ordinary neighbors. Demand the stricter FP64 comparison here.
    // Exercise several tiles in one center and packed rows with a tail.
    for (clusters, pairs) in [(1, 21), (1, 29), (1, 57), (257, 2)] {
        let fit = model([9, 9], [9, 9], 4, 63, 23);
        let mut positions = Vec::new();
        for i in 0..clusters {
            for k in 0..pairs {
                let x = 16. * i as f64 + (k % 3) as f64;
                let y = (k / 3 % 3) as f64;
                let z = (k / 9) as f64;
                positions.push([x, y, z]);
                positions.push([x + 0.003, y - 0.004, z + 0.002]);
            }
        }
        let cell = Cell::orthorhombic([16. * clusters as f64, 16., 16.])?;
        let state = System::new(cell, vec!["C"; positions.len()], positions)?;
        let sim = Simulation::new(
            state.clone(),
            fit.clone(),
            Settings {
                backend,
                skin: 0.2,
                sampling: rusty_md::Sampling::Full(1),
                ..Settings::default()
            },
        )?;
        check(&sim, state, &fit, false)?;
    }

    // Compare diagonal cells on either side of the close-contact guard,
    // both unequal cutoff radii and the one-period translation limit.
    // A translated first atom leaves the exact separation unchanged.
    let fit = model([9, 8], [9, 7], 4, 7, 64);
    for origin in [0., 16., 32., 1024., 33554432.] {
        for r in [0.03125_f64, 0.125, 1.65, 3.65, 4.33, 5.13] {
            for x in [r.next_down(), r, r.next_up()] {
                let state = System::new(
                    Cell::orthorhombic([16.; 3])?,
                    ["C"; 2],
                    vec![[origin, 0., 0.], [x, 0., 0.]],
                )?;
                let sim = Simulation::new(
                    state.clone(),
                    fit.clone(),
                    Settings {
                        backend,
                        skin: 0.2,
                        sampling: rusty_md::Sampling::Full(1),
                        ..Settings::default()
                    },
                )?;
                assert_eq!(sim.statistics().buffered_entries, 2);
                check(&sim, state, &fit, true)?;
                if x >= 5.13 {
                    assert_eq!(sim.try_forces()?, &[[0.; 3]; 2]);
                }
            }
        }
    }
    // The first point is exactly h[0] + h[1] - h[2]. Subtracting
    // 1023 rounds away the distinction between adjacent cutoff probes
    // until the exact image calculation restores the low component.
    let skew = Cell::new([[960., 0., 0.], [18., -16., 0.], [-45., -1.5, 16.]])?;
    let origin = [1023., -14.5, -16.];
    let zbl: Nep4 = "nep4_zbl 1 C\nzbl 1 2\ncutoff 1.5 1.2 0 0\nn_max 0 0\n\
                     basis_size 0 0\nl_max 1 0 0\nANN 1 0\n0 0 0 0 0 0 0 1 1"
        .parse()?;
    // All network weights in the second fit are zero. Only the FP64
    // repulsion contributes, with a radius beyond both descriptors.
    for (model, radii, end, mixed) in [
        (&fit, [0.125_f64, 3.65 / 8., 2.75, 3.65, 5.13], 5.13, true),
        (&zbl, [0.5, 1., 1.75, 1.99, 2.], 2., false),
    ] {
        for r in radii {
            for x in [r.next_down(), r, r.next_up()] {
                let state = System::new(skew, ["C"; 2], vec![origin, [x, 0., 0.]])?;
                let sim = Simulation::new(
                    state.clone(),
                    model.clone(),
                    Settings {
                        backend,
                        skin: 0.2,
                        sampling: rusty_md::Sampling::Full(1),
                        ..Settings::default()
                    },
                )?;
                assert_eq!(sim.statistics().buffered_entries, 2);
                check(&sim, state, model, mixed)?;
                if x >= end {
                    assert_eq!(sim.try_forces()?, &[[0.; 3]; 2]);
                }
            }
        }
    }
    Ok(())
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
