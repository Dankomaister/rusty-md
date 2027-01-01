//! Release gate for explicit hardware selection, random streams and rank
//! boundaries. tools/test_cuda.sh requires this target and names every GPU.
mod common;
use rusty_md::{
    Backend, Cell, Ensemble, Initialization, Nep4, Potential, Sampling, SimulationSpec, System,
    spatial::{Insertion, Region},
};
use std::process::Command;

#[test]
fn explicit_hardware_cannot_fall_back() {
    let bad = Command::new(env!("CARGO_BIN_EXE_rusty-md"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "--backend",
            "cuda",
            "--devices",
            "0,1",
            "--check",
            "examples/fixed.rmd",
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(bad.stdout.is_empty());
    let error = String::from_utf8_lossy(&bad.stderr);
    assert!(error.contains("CUDA"), "{error}");
    #[cfg(not(feature = "cuda"))]
    assert!(error.contains("without CUDA support"), "{error}");
    // If requested, this assertion is mandatory even in CPU-only builds.
    if let Some(b) = common::required_cuda() {
        let Backend::Cuda(devices) = b else {
            unreachable!()
        };
        let id = devices.ordinals().next().unwrap();
        let hidden = Command::new(env!("CARGO_BIN_EXE_rusty-md"))
            .env("CUDA_VISIBLE_DEVICES", id.to_string())
            .args([
                "--backend",
                "cuda",
                "--devices",
                "0,1",
                "--check",
                "examples/fixed.rmd",
            ])
            .output()
            .unwrap();
        assert!(!hidden.status.success());
        assert!(hidden.stdout.is_empty());
        let err = String::from_utf8_lossy(&hidden.stderr);
        assert!(err.contains("device 1 unavailable"), "{err}");
    }
}

#[test]
#[cfg(feature = "cuda")]
fn cpu_worker_trace_rejects_gpu_timings_before_running() {
    // The rejection is independent of device availability or ordinal.
    let path = std::env::temp_dir().join(format!("rmd-workers-{}.csv", std::process::id()));
    assert!(!path.exists());
    let run = Command::new(env!("CARGO_BIN_EXE_rmd-bench"))
        .env("RMD_TRACE", &path)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "gas:64", "cuda:0", "1", "4", "1", "1", "nhc", "0.6", "full:1",
        ])
        .output()
        .unwrap();
    assert!(!run.status.success() && run.stdout.is_empty());
    assert!(!path.exists());
    let message = String::from_utf8_lossy(&run.stderr);
    assert!(
        message.contains("CPU worker") && message.contains("cuda-trace.sh"),
        "{message}"
    );
}

#[test]
fn seeded_draws_and_restarts_follow_event_keys() {
    // A force-free common trajectory isolates the random choices from
    // possible long-term divergence of interacting floating-point paths.
    let selected = common::required_cuda().unwrap_or(Backend::Portable);
    let mut controls = vec![selected];
    if let Backend::Cuda(devices) = selected {
        controls.extend(devices.ordinals().map(|id| Backend::cuda(&[id]).unwrap()));
    }
    for n in [1, 3, 33, 65] {
        let mut s = System::new(
            Cell::orthorhombic([128.; 3]).unwrap(),
            vec!["Ar"; n],
            (0..n).map(|i| [1.5 * i as f64, 0., 0.]).collect(),
        )
        .unwrap();
        s.ids[0] = i64::MIN + 23;
        let mut spec = SimulationSpec::new(
            s,
            Potential::LennardJones {
                epsilon: 0.,
                sigma: 1.,
                cutoff: 2.,
            },
        );
        spec.ensemble = Ensemble::Svr {
            temperature: 120.,
            tau: 50.,
            seed: u64::MAX - 2,
        };
        let mut source =
            Insertion::new("C", Region::sphere([1., 15., 3.], 2.).unwrap(), 9901).unwrap();
        source.temperature = Some(350.);
        let initial = Initialization {
            thermal: Some((100., 77)),
            repeats: None,
        };
        let mut expected = None;
        for (i, &backend) in controls.iter().enumerate() {
            let mut md = spec
                .clone()
                .start_with(backend, 1, Sampling::Full(1), initial)
                .unwrap();
            assert_eq!(md.settings().backend, backend);
            if let Backend::Cuda(devices) = backend {
                assert_eq!(md.statistics().active_workers, devices.ordinals().count());
            }
            let velocities = md.system().velocities.clone();
            if i == 0 {
                md.advance(17).unwrap();
            } else {
                md.advance(3).unwrap();
                md.advance(14).unwrap();
            }
            let one = md.insert_in(&source, 7).unwrap();
            md.advance(11).unwrap();
            md.delete(one.id).unwrap();
            let two = md.insert_in(&source, u64::MAX - 11).unwrap();
            md.advance(19).unwrap();
            assert_eq!(md.step(), 47);
            let actual = (velocities, one, two, md.system().clone(), md.sample());
            if let Some(reference) = &expected {
                assert_eq!(
                    &actual, reference,
                    "selected {selected:?}, control {backend:?}"
                );
            } else {
                expected = Some(actual);
            }
        }
    }
}

#[test]
fn selected_partition_preserves_full_interacting_environments() -> rusty_md::Result<()> {
    use rusty_md::{Atom, Edit, Simulation};
    fn compare(a: &Simulation, b: &Simulation) -> rusty_md::Result<()> {
        let x = a.try_sample()?.unwrap();
        let y = b.try_sample()?.unwrap();
        assert_eq!(x.step, y.step);
        common::close(x.kinetic, y.kinetic, 1e-8, 1e-10);
        common::close(x.potential.unwrap(), y.potential.unwrap(), 1e-8, 1e-10);
        for (p, q) in x
            .virial
            .unwrap()
            .into_iter()
            .flatten()
            .zip(y.virial.unwrap().into_iter().flatten())
        {
            common::close(p, q, 1e-8, 1e-10);
        }
        let (s, t) = (a.try_system()?, b.try_system()?);
        assert_eq!(s.ids, t.ids);
        assert_eq!(s.species, t.species);
        for (u, v) in [(&s.positions, &t.positions), (&s.velocities, &t.velocities)] {
            for (p, q) in u.iter().flatten().zip(v.iter().flatten()) {
                common::close(*p, *q, 1e-12, 1e-12);
            }
        }
        assert_eq!(a.try_forces()?.len(), b.try_forces()?.len());
        for (p, q) in a
            .try_forces()?
            .iter()
            .flatten()
            .zip(b.try_forces()?.iter().flatten())
        {
            common::close(*p, *q, 1e-9, 1e-10);
        }
        Ok(())
    }

    for selected in common::backends() {
        let reference = common::single_device(selected);
        for name in ["C", "FeC_set_4", "YC", "FeCH"] {
            let system = System::read_xyz(common::xyz(name))?;
            let spec = SimulationSpec::new(system, Nep4::read(common::model(name))?);
            let setup = Initialization {
                thermal: Some((110., 123)),
                repeats: None,
            };
            let make = |backend, skin| {
                let mut spec = spec.clone();
                spec.dt = 0.01;
                spec.skin = skin;
                spec.start_with(backend, 1, Sampling::Full(1), setup)
            };
            let mut a = make(selected, 0.)?;
            let mut b = make(reference, 0.)?;
            for steps in [0, 1, 5] {
                a.advance(steps)?;
                b.advance(steps)?;
                assert_eq!(
                    a.try_statistics()?.buffered_entries,
                    b.try_statistics()?.buffered_entries
                );
                compare(&a, &b)?;
            }
            drop((a, b));
            // Keep the control on one device, rebuilding every step.
            // A rejected deletion must leave reverse slots intact. An
            // accepted one can move a central row across a rank boundary.
            let mut a = make(selected, 0.6)?;
            let mut b = make(reference, 0.)?;
            let initial = a.try_system()?;
            let mid = initial.ids.len() / 2;
            let id = initial.ids[mid];
            let atom = Atom {
                species: initial.species[mid].clone(),
                position: initial.positions[mid],
                velocity: initial.velocities[mid],
                mass: initial.masses[mid],
            };
            a.advance(1)?;
            assert_eq!(a.trial(Edit::Delete(id), |_| false)?, None);
            a.advance(2)?;
            b.advance(3)?;
            compare(&a, &b)?;
            assert!(a.try_statistics()?.neighbor_builds < b.try_statistics()?.neighbor_builds);
            a.delete(id)?;
            b.delete(id)?;
            compare(&a, &b)?;
            a.advance(1)?;
            b.advance(1)?;
            compare(&a, &b)?;
            let fresh = a.insert(atom.clone())?;
            assert_ne!(fresh, id);
            assert_eq!(fresh, b.insert(atom)?);
            compare(&a, &b)?;
            a.advance(3)?;
            b.advance(3)?;
            compare(&a, &b)?;
            if let Backend::Cuda(devices) = selected {
                assert_eq!(
                    a.try_statistics()?.active_workers,
                    devices.ordinals().count()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn periodic_screen_and_precise_rows_preserve_shell_ties() -> rusty_md::Result<()> {
    // Independent dimers separated in y. Some rows force a long-image
    // replay. Neighbor list membership is closed, the interaction is open.
    const PAIRS: usize = 1031;
    let cutoff = 3.0_f64;
    let cell = Cell::orthorhombic([32., (PAIRS + 1) as f64 * 8., 32.])?;
    let mut xyz = Vec::new();
    let mut force = Vec::new();
    let mut energy = 0.;
    let mut virial = 0.;
    let mut included = 0;
    for i in 0..PAIRS {
        let n = if i % 17 == 0 { -9 } else { (i % 5) as i32 - 2 };
        let y = 8. * i as f64;
        let r = [cutoff.next_down(), cutoff, cutoff.next_up(), 2.75, 3.5][i % 5];
        xyz.extend([[32. * n as f64, y, 0.], [r, y, 0.]]);
        let mut f = 0.;
        if r < cutoff {
            let x = (3. - r).exp();
            energy += 0.25 * x * (x - 2.);
            f = 0.5 * x * (1. - x);
            virial -= r * f;
        }
        included += usize::from(r <= cutoff);
        force.extend([f, -f]);
    }
    xyz.push([0., 8. * PAIRS as f64, 0.]);
    force.push(0.);
    let s = System::new(cell, vec!["Ar"; xyz.len()], xyz)?;
    let mut spec = SimulationSpec::new(
        s.clone(),
        Potential::Morse {
            depth: 0.25,
            alpha: 1.,
            equilibrium: 3.,
            cutoff,
        },
    );
    spec.skin = 0.;
    for backend in common::backends() {
        let md = spec.clone().start(backend, 1, Sampling::Full(1))?;
        let sample = md.try_sample()?.unwrap();
        common::close(sample.potential.unwrap(), energy, 1e-12, 1e-13);
        common::close(sample.virial.unwrap()[0][0], virial, 1e-12, 1e-13);
        for (&f, want) in md.try_forces()?.iter().zip(&force) {
            common::close(f[0], *want, 1e-14, 1e-13);
            assert_eq!(f[1..], [0., 0.]);
        }
        if matches!(backend, Backend::Cuda(_)) {
            assert_eq!(md.try_statistics()?.buffered_entries, 2 * included);
        }
        // A force-only launch can screen rows before replaying uncertain
        // images. It must preserve every force and subsequent Verlet step
        // from the unscreened full-observation program.
        let lj = SimulationSpec::new(
            s.clone(),
            Potential::LennardJones {
                epsilon: 0.1,
                sigma: 2.,
                cutoff,
            },
        );
        for mut case in [spec.clone(), lj] {
            case.dt = 0.1;
            for skin in [0., 0.5] {
                case.skin = skin;
                let mut silent = case.clone().start(backend, 1, Sampling::None)?;
                let mut full = case.clone().start(backend, 1, Sampling::Full(1))?;
                for steps in [0, 1, 5] {
                    silent.advance(steps)?;
                    full.advance(steps)?;
                    assert_eq!(silent.try_forces()?, full.try_forces()?);
                    assert_eq!(silent.try_system()?, full.try_system()?);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn shared_pair_screen_recovers_shift_residuals_and_retries_collisions() -> rusty_md::Result<()> {
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    let backend = common::single_device(backend);
    for tilt in [[0., 0.], [0.875, -1.25]] {
        translated_pairs(backend, tilt)?;
    }
    Ok(())
}

fn translated_pairs(backend: Backend, [dy, dz]: [f64; 2]) -> rusty_md::Result<()> {
    // Both orientations of a one-period shift. The rounded high
    // difference loses low bits at the shell and near equilibrium.
    let cutoff = 2.5_f64;
    let gaps = [
        cutoff.next_down(),
        cutoff,
        cutoff.next_up(),
        1.13,
        1.13_f64.next_down(),
        1.625,
        2.1875,
    ];
    let cell = Cell::new([[128., dy, dz], [0., 264., 0.], [0., 0., 256.]])?;
    let mut xyz = Vec::new();
    for i in 0..1056 {
        let y = (i % 33 * 8) as f64;
        let z = (i / 33 * 8) as f64;
        let a = [127.75, y, z];
        let b = [gaps[i % gaps.len()] - 0.25, y - dy, z - dz];
        xyz.extend(if i % 2 == 0 { [a, b] } else { [b, a] });
    }
    let mut system = System::new(cell, vec!["Ar"; xyz.len()], xyz)?;
    for law in [
        Potential::LennardJones {
            epsilon: 0.1,
            sigma: 1.25,
            cutoff,
        },
        Potential::Morse {
            depth: 0.5,
            alpha: 3.,
            equilibrium: 1.13,
            cutoff,
        },
    ] {
        let mut spec = SimulationSpec::new(system.clone(), law);
        spec.dt = 0.125;
        let mut sparse = spec.clone().start(backend, 1, Sampling::Full(17))?;
        let mut full = spec.clone().start(backend, 1, Sampling::Full(1))?;
        // A zero skin rebuilds every step. The directed row screen
        // must agree with both shared edges and the full interaction.
        let mut direct = spec.clone();
        direct.skin = 0.;
        let mut direct = direct.start(backend, 1, Sampling::Full(17))?;
        for n in [1, 15, 1, 2] {
            sparse.advance(n)?;
            full.advance(n)?;
            direct.advance(n)?;
            assert_eq!(sparse.try_system()?, full.try_system()?);
            assert_eq!(sparse.try_forces()?, full.try_forces()?);
            assert_eq!(direct.try_system()?, full.try_system()?);
            assert_eq!(direct.try_forces()?, full.try_forces()?);
            spec.system = sparse.try_system()?.clone();
            let cpu = spec
                .clone()
                .start(Backend::Portable, 1, Sampling::Full(1))?;
            for (p, q) in sparse
                .try_forces()?
                .iter()
                .flatten()
                .zip(cpu.try_forces()?.iter().flatten())
            {
                common::close(*p, *q, 2e-13, 2e-13);
            }
        }
        // A rejected chain clears the device flags, including the
        // compact pair count. Reconstruct the map without a rebuild.
        let builds = sparse.try_statistics()?.neighbor_builds;
        let err = sparse
            .set_ensemble(Ensemble::NoseHoover {
                temperature: 1e-200,
                tau: 20.,
            })
            .unwrap_err();
        assert!(err.to_string().contains("substep"), "{err}");
        sparse.advance(2)?;
        full.advance(2)?;
        assert_eq!(sparse.try_statistics()?.neighbor_builds, builds);
        assert_eq!(sparse.try_system()?, full.try_system()?);
        assert_eq!(sparse.try_forces()?, full.try_forces()?);

        // Delete the first endpoint so the row indices and the starts
        // of both planes change. Refill the cached extent after reuse.
        let first = sparse.try_system()?;
        let id = first.ids[0];
        let atom = rusty_md::Atom {
            species: first.species[0].clone(),
            position: first.positions[0],
            velocity: first.velocities[0],
            mass: first.masses[0],
        };
        for md in [&mut sparse, &mut full] {
            md.delete(id)?;
            md.advance(3)?;
        }
        assert_eq!(sparse.try_forces()?, full.try_forces()?);
        assert_eq!(sparse.insert(atom.clone())?, full.insert(atom)?);
        sparse.advance(10)?;
        full.advance(10)?;
        assert_eq!(sparse.try_system()?, full.try_system()?);
        assert_eq!(sparse.try_sample()?, full.try_sample()?);
        assert_eq!(sparse.try_forces()?, full.try_forces()?);
    }
    // Even a force-free pair must report a coincident image. Exercise
    // both a retained pair and an indexed row screened during rebuild.
    system.positions[1][0] = 0.25;
    system.velocities[0][0] = 0.25;
    system.velocities[1][0] = -0.25;
    let mut spec = SimulationSpec::new(
        system,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff,
        },
    );
    for skin in [1., 0.] {
        spec.skin = skin;
        let mut md = spec.clone().start(backend, 1, Sampling::None)?;
        let error = md.advance(1).unwrap_err();
        assert!(error.to_string().contains("overlap"), "{error}");
    }
    Ok(())
}

#[test]
fn skew_screen_preserves_closed_lists_and_open_forces() -> rusty_md::Result<()> {
    // Every dimer has a separate y plane. Only the central copy and
    // its neighbor along -a can be within 3 Å. In the short cell both
    // copies can lie exactly on the closed list boundary. The signed
    // translations of the first atom are all exactly representable.
    const PAIRS: usize = 1031;
    let height = 8. * (PAIRS + 1) as f64;
    let shifts = [0., 1., -8., 9., -17., 127., -512., 510., -511., 512.];
    for (length, z) in [(32., 32.), (32., -32.), (6., 32.)] {
        let cell = Cell::new([[length, 0., 0.], [1., height, -3.], [8., 0., z]])?;
        for skin in [0., 0.5] {
            let cutoff = 3.0_f64 - skin;
            let distances = [
                3.0_f64.next_down(),
                3.,
                3.0_f64.next_up(),
                cutoff.next_down(),
                cutoff,
                cutoff.next_up(),
                2.25,
                2.875,
                3.5,
            ];
            let mut xyz = Vec::new();
            let mut forces = Vec::new();
            let (mut energy, mut virial, mut included) = (0., 0., 0);
            for i in 0..PAIRS {
                let y = 8. * i as f64;
                let x = distances[i % distances.len()];
                // Keep the first two cells within the fast search's
                // translation range. Use more distant images in the third.
                let n = shifts[i % shifts.len()] * if length == 6. { 4. } else { 1. };
                let k = (i % 7) as f64 - 3.;
                xyz.extend([[n * length + 8. * k, y, z * k], [x, y, 0.]]);
                let mut fx = 0.;
                for d in [x, x - length] {
                    let r = d.abs();
                    included += usize::from(r <= 3.);
                    if r < cutoff {
                        let u = (2.375 - r).exp();
                        let f = d.signum() * 0.5 * u * (1. - u);
                        energy += 0.25 * u * (u - 2.);
                        virial -= d * f;
                        fx += f;
                    }
                }
                forces.extend([fx, -fx]);
            }
            xyz.push([0., 8. * PAIRS as f64, 0.]);
            forces.push(0.);
            let mut spec = SimulationSpec::new(
                System::new(cell, vec!["Ar"; xyz.len()], xyz)?,
                Potential::Morse {
                    depth: 0.25,
                    alpha: 1.,
                    equilibrium: 2.375,
                    cutoff,
                },
            );
            spec.skin = skin;
            for backend in common::backends() {
                let md = spec.clone().start(backend, 1, Sampling::Full(1))?;
                let sample = md.try_sample()?.unwrap();
                common::close(sample.potential.unwrap(), energy, 1e-12, 1e-13);
                for (i, &v) in sample.virial.unwrap().iter().flatten().enumerate() {
                    common::close(v, if i == 0 { virial } else { 0. }, 1e-12, 1e-13);
                }
                for (actual, &expected) in md.try_forces()?.iter().zip(&forces) {
                    common::close(actual[0], expected, 1e-14, 1e-13);
                    assert_eq!(actual[1..], [0., 0.]);
                }
                if matches!(backend, Backend::Cuda(_)) {
                    assert_eq!(md.try_statistics()?.buffered_entries, 2 * included);
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn periodic_masks_keep_distant_partners_and_closed_ties() -> rusty_md::Result<()> {
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    let shifts = [0., 1., -8., 4095., -4096., 4097., -65536.];
    let cutoff = 2.5_f64;
    let gaps = [
        cutoff.next_down(),
        cutoff,
        cutoff.next_up(),
        3.0_f64.next_down(),
        3.,
        3.0_f64.next_up(),
        1.75,
        2.125,
    ];
    // The large cases separate the dimer partners by more than 32 mask
    // words. The unbuffered cases cross a word boundary by deleting the
    // last atom and exercise both full and partial words. Large translations
    // exercise the unfiltered axis in both directions.
    for (z, pairs, skin) in [
        (64., 1025, 0.5),
        (-64., 1025, 0.5),
        (64., 192, 0.),
        (-64., 193, 0.),
    ] {
        let height = 8. * (pairs + 1) as f64;
        let cell = Cell::new([[128., 0., 0.], [0., height, 0.], [0., 0., z]])?;
        let mut xyz = Vec::new();
        let mut other = Vec::new();
        let mut entries = 0;
        for i in 0..pairs {
            let y = 8. * i as f64;
            let r = gaps[i % gaps.len()];
            let k = shifts[i % shifts.len()];
            xyz.push([128. * k, y, -z]);
            other.push([r, y - height, 0.]);
            entries += usize::from(r <= cutoff + skin) * 2;
        }
        xyz.extend(other);
        let system = System::new(cell, vec!["Ar"; xyz.len()], xyz)?;
        let mut spec = SimulationSpec::new(
            system,
            Potential::Morse {
                depth: 0.25,
                alpha: 1.,
                equilibrium: 2.375,
                cutoff,
            },
        );
        spec.skin = skin;
        let mut md = spec.start(backend, 1, Sampling::Full(1))?;
        let before = md.try_forces()?.to_vec();
        assert_eq!(md.try_statistics()?.buffered_entries, entries);
        for i in 0..pairs {
            let r = gaps[i % gaps.len()];
            let u = (2.375 - r).exp();
            let f = if r < cutoff { 0.5 * u * (1. - u) } else { 0. };
            common::close(before[i][0], f, 1e-14, 1e-13);
            assert_eq!(before[i][1..], [0., 0.]);
            assert_eq!(before[pairs + i][0], -before[i][0]);
        }
        // Force an extent change and reuse the original scratch.
        let last = 2 * pairs - 1;
        let state = md.try_system()?;
        let id = state.ids[last];
        let atom = rusty_md::Atom::new("Ar", state.positions[last])?;
        md.delete(id)?;
        assert_eq!(md.try_statistics()?.buffered_entries, entries - 2);
        assert_ne!(md.insert(atom)?, id);
        assert_eq!(md.try_statistics()?.buffered_entries, entries);
        assert_eq!(md.try_forces()?, before);
    }
    Ok(())
}

#[test]
fn scattered_mask_words_cover_multiple_tiles_and_a_partial_tail() -> rusty_md::Result<()> {
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    // Multiplication by an odd number permutes the 4096 lattice sites.
    // This spreads a center's neighbors across sparse words in all four
    // tiles. One interstitial occupies a fifth, single-bit tile.
    let cell = Cell::orthorhombic([32.; 3])?;
    let mut xyz = Vec::new();
    for i in 0..4096 {
        let k = (i * 1511) % 4096;
        xyz.push(std::array::from_fn(|axis| {
            let site = (k >> (4 * axis)) & 15;
            let perturb = (i * (11 + 2 * axis)) % 43;
            2. * site as f64 + perturb as f64 / 512.
        }));
    }
    xyz.push([-1., 33., 1.]);
    let system = System::new(cell, vec!["Ar"; xyz.len()], xyz)?;
    let mut spec = SimulationSpec::new(
        system,
        Potential::Morse {
            depth: 0.02,
            alpha: 1.2,
            equilibrium: 2.,
            cutoff: 3.45,
        },
    );
    spec.dt = 0.125;
    spec.skin = 0.;
    let mut cpu = spec
        .clone()
        .start(Backend::Portable, 1, Sampling::Full(1))?;
    let mut gpu = spec.start(backend, 1, Sampling::Full(1))?;
    for steps in [0, 1, 3] {
        cpu.advance(steps)?;
        gpu.advance(steps)?;
        // A single Portable worker keeps one entry per physical
        // pair. CUDA stores both directed rows, even without skin.
        assert_eq!(
            gpu.try_statistics()?.buffered_entries,
            2 * cpu.try_statistics()?.buffered_entries
        );
        let a = gpu.try_sample()?.unwrap();
        let b = cpu.try_sample()?.unwrap();
        common::close(a.potential.unwrap(), b.potential.unwrap(), 5e-13, 5e-13);
        for (u, v) in a
            .virial
            .unwrap()
            .into_iter()
            .flatten()
            .zip(b.virial.unwrap().into_iter().flatten())
        {
            common::close(u, v, 5e-13, 5e-13);
        }
        for (u, v) in gpu
            .try_forces()?
            .iter()
            .flatten()
            .zip(cpu.try_forces()?.iter().flatten())
        {
            common::close(*u, *v, 2e-13, 2e-13);
        }
    }
    Ok(())
}

#[test]
fn cuda_edits_cross_the_single_block_drift_limit() -> rusty_md::Result<()> {
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    let backend = common::single_device(backend);
    // At 224 atoms seven warps can cover the drifts. The eighth
    // performs the reduction. One more atom requires a separate grid.
    let positions = (0..224)
        .map(|i| [4. * (i % 16) as f64, 4. * (i / 16) as f64, 0.])
        .collect();
    let mut gas = System::new(Cell::orthorhombic([80.; 3])?, ["Ar"; 224], positions)?;
    for (i, v) in gas.velocities.iter_mut().enumerate() {
        v[0] = (i % 7) as f64 * 0.0004 - 0.001;
    }
    let mut spec = SimulationSpec::new(gas, common::laws()[0].clone());
    spec.dt = 0.25;
    for ensemble in [
        Ensemble::Nve,
        Ensemble::NoseHoover {
            temperature: 300.,
            tau: 50.,
        },
        Ensemble::Svr {
            temperature: 300.,
            tau: 50.,
            seed: 39,
        },
    ] {
        spec.ensemble = ensemble;
        for sampling in [
            Sampling::Full(19),
            Sampling::Kinetic(1),
            Sampling::Energy(1),
            Sampling::Full(1),
        ] {
            let start = || spec.clone().start(backend, 1, sampling);
            let mut queued = start()?;
            let mut serial = start()?;
            let mut added = None;
            for n in [224, 225, 224] {
                assert_eq!(queued.try_system()?.positions.len(), n);
                let mut observed = Vec::new();
                queued.run_samples(73, |row| observed.push(row))?;
                let mut expected = Vec::new();
                for _ in 0..73 {
                    serial.advance(1)?;
                    expected.extend(serial.try_sample()?);
                }
                assert_eq!(observed, expected);
                assert_eq!(queued.try_system()?, serial.try_system()?);
                assert_eq!(queued.try_forces()?, serial.try_forces()?);
                if let Some(id) = added.take() {
                    queued.delete(id)?;
                    serial.delete(id)?;
                } else if queued.step() == 73 {
                    let atom = rusty_md::Atom::new("Ar", [0., 0., 4.])?;
                    let id = queued.insert(atom.clone())?;
                    assert_eq!(id, serial.insert(atom)?);
                    added = Some(id);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn cuda_sample_callbacks_stop_at_the_last_successful_step() -> rusty_md::Result<()> {
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    let backend = common::single_device(backend);
    let cell = Cell::orthorhombic([512.; 3])?;
    for sampling in [Sampling::Kinetic(1), Sampling::Energy(1), Sampling::Full(1)] {
        let make = |hit: u64, ensemble| {
            let mut gas = System::new(cell, ["Ar"; 2], vec![[0.; 3], [hit as f64, 0., 0.]])?;
            gas.velocities[1][0] = if ensemble == Ensemble::Nve {
                -1.
            } else {
                -0.003
            };
            let mut spec = SimulationSpec::new(
                gas,
                Potential::LennardJones {
                    epsilon: 0.,
                    sigma: 1.,
                    cutoff: 1.5,
                },
            );
            spec.dt = 1.;
            spec.skin = 0.;
            spec.ensemble = ensemble;
            spec.start(backend, 1, sampling)
        };
        // A panic while delivering an earlier record must not expose
        // a trajectory that has already hit a later numerical failure.
        let mut interrupted = make(9, Ensemble::Nve)?;
        let mut seen = Vec::new();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            interrupted.run_samples(93, |sample| {
                seen.push(sample.step);
                if sample.step == 3 {
                    panic!("stop observation");
                }
            })
        }));
        assert!(result.is_err());
        assert_eq!(seen, [1, 2, 3]);
        assert!(interrupted.try_sample()?.is_none());
        assert!(interrupted.advance(1).is_err());
        for hit in [1, 7, 8, 9, 16, 23, 31, 32, 33, 72] {
            let mut md = make(hit, Ensemble::Nve)?;
            let mut seen = Vec::new();
            let err = md.run_samples(93, |s| seen.push(s.step)).unwrap_err();
            assert!(err.to_string().contains("overlap"), "{err}");
            assert_eq!(seen, (1..hit).collect::<Vec<_>>());
            assert_eq!(md.step(), hit - 1);
            assert!(md.try_sample()?.is_none());
        }
        for ensemble in [
            Ensemble::NoseHoover {
                temperature: 300.,
                tau: 20.,
            },
            Ensemble::Svr {
                temperature: 300.,
                tau: 20.,
                seed: 14,
            },
        ] {
            let mut batch = make(150, ensemble)?;
            let mut single = make(150, ensemble)?;
            for md in [&mut batch, &mut single] {
                md.advance(3)?;
                md.set_temperature_expression("300 + (step < 49 || sqrt(48 - step))", &[])?;
            }
            let mut seen = Vec::new();
            let err = batch.run_samples(93, |s| seen.push(s)).unwrap_err();
            for row in seen {
                single.advance(1)?;
                assert_eq!(single.try_sample()?, Some(row));
            }
            assert_eq!(single.step(), 49);
            assert_eq!(batch.step(), 49);
            assert_eq!(err.to_string(), single.advance(1).unwrap_err().to_string());
        }
    }
    Ok(())
}

#[test]
fn cuda_kinetic_refresh_keeps_the_sampled_tree() -> rusty_md::Result<()> {
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    let backend = common::single_device(backend);
    // Compare the single-block path, a full tile and two partial tails.
    // The varied speeds make the sum sensitive to its grouping.
    for n in [137, 256, 257, 1025] {
        let cell = Cell::orthorhombic([n as f64 * 8., 16., 16.])?;
        let positions = (0..n).map(|k| [k as f64 * 8. + 2., 8., 8.]).collect();
        let mut state = System::new(cell, vec!["Ar"; n], positions)?;
        for (i, v) in state.velocities.iter_mut().enumerate() {
            *v = [
                ((i * 13 + 19) % 97) as f64 * 0.00009,
                ((i * 7 + 4) % 31) as f64 * 0.00002,
                ((i * 47 + 1) % 103) as f64 * -0.00001,
            ];
        }
        let spec = SimulationSpec::new(
            state,
            Potential::LennardJones {
                epsilon: 0.,
                sigma: 1.,
                cutoff: 2.,
            },
        );
        let make = |sampling| spec.clone().start(backend, 1, sampling);
        let mut lazy = make(Sampling::None)?;
        let mut sampled = make(Sampling::Full(1))?;
        for ensemble in [
            Ensemble::Nve,
            Ensemble::NoseHoover {
                temperature: 300.,
                tau: 50.,
            },
            Ensemble::Nve,
            Ensemble::Svr {
                temperature: 300.,
                tau: 50.,
                seed: 163,
            },
        ] {
            lazy.set_ensemble(ensemble)?;
            sampled.set_ensemble(ensemble)?;
            lazy.advance(33)?;
            let mut rows = 0;
            sampled.run_samples(11, |_| rows += 1)?;
            sampled.run_samples(22, |_| rows += 1)?;
            assert_eq!(rows, 33);
            assert_eq!(
                lazy.kinetic_energy()?,
                sampled.kinetic_energy()?,
                "n={n} {ensemble:?}"
            );
            assert_eq!(
                lazy.try_system()?.velocities,
                sampled.try_system()?.velocities
            );
            assert_eq!(
                lazy.try_system()?.positions,
                sampled.try_system()?.positions
            );
        }
    }
    Ok(())
}

#[test]
fn cuda_deferred_thermostats_resume_inside_a_batch() -> rusty_md::Result<()> {
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    let backend = common::single_device(backend);
    // Nearly ballistic motion makes all atoms neighbors on step four.
    // The pair of transverse coordinates rules out coincident positions.
    // Cover both the joint finish/drift block and the separate launches.
    for (n, skin) in [(137, 0.25), (417, 0.25), (417, 0.)] {
        let cell = Cell::orthorhombic([131072., 16., 16.])?;
        let positions = (0..n)
            .map(|k| {
                [
                    65536. + 8. * (k as f64 - (n / 2) as f64),
                    (k % 22) as f64 / 32.,
                    (k / 22) as f64 / 32.,
                ]
            })
            .collect();
        let mut state = System::new(cell, vec!["Ar"; n], positions)?;
        for (p, v) in state.positions.iter().zip(&mut state.velocities) {
            v[0] = (65536. - p[0]) / 4.;
        }
        let mut spec = SimulationSpec::new(
            state,
            Potential::LennardJones {
                epsilon: 0.,
                sigma: 1.,
                cutoff: 1.5,
            },
        );
        spec.dt = 1.;
        spec.skin = skin;
        for ensemble in [
            Ensemble::NoseHoover {
                temperature: 300.,
                tau: 1e10,
            },
            Ensemble::Svr {
                temperature: 300.,
                tau: 1e10,
                seed: 39,
            },
        ] {
            spec.ensemble = ensemble;
            let make = || spec.clone().start(backend, 1, Sampling::Full(37));
            let mut batch = make()?;
            let mut single = make()?;
            assert_eq!(batch.try_statistics()?.buffered_entries, 0);
            let mut records = Vec::new();
            batch.run_samples(74, |row| records.push(row))?;
            let mut expected = Vec::new();
            for step in 1..=74 {
                single.advance(1)?;
                if step == 4 {
                    assert_eq!(single.try_statistics()?.buffered_entries, n * (n - 1));
                }
                expected.extend(single.try_sample()?);
            }
            assert_eq!(expected.len(), 2);
            assert_eq!(records, expected);
            assert_eq!(batch.try_system()?, single.try_system()?);
            assert_eq!(batch.try_forces()?, single.try_forces()?);
            assert_eq!(batch.try_sample()?, single.try_sample()?);
            assert_eq!(batch.try_statistics()?.force_evaluations, 75);
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_energy_only_finish_matches_full_observations() -> rusty_md::Result<()> {
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    // The energy-only finish has just two warps. Initcheck must also
    // verify the shared load when the virial warps are absent.
    let spec = SimulationSpec::new(common::argon(), common::laws()[0].clone());
    let mut energy = spec.clone().start(backend, 1, Sampling::Energy(1))?;
    let mut full = spec.start(backend, 1, Sampling::Full(1))?;
    for step in 0..=3 {
        if step != 0 {
            energy.advance(1)?;
            full.advance(1)?;
        }
        let mut expected = full.try_sample()?.unwrap();
        assert!(expected.virial.take().is_some());
        assert!(expected.potential.unwrap().is_finite());
        assert_eq!(energy.try_sample()?, Some(expected));
    }
    Ok(())
}

#[test]
fn queued_steps_resume_once_after_list_growth() -> rusty_md::Result<()> {
    // At step 8 every row goes from zero to 136 neighbors. The next
    // step has none again. The entire ballistic trajectory is dyadic.
    const N: usize = 137;
    let cell = Cell::orthorhombic([4096., 16., 16.])?;
    let xyz = (0..N)
        .map(|k| [16. * k as f64, (k % 13) as f64 / 16., (k / 13) as f64 / 16.])
        .collect();
    let mut system = System::new(cell, ["Ar"; N], xyz)?;
    for (p, v) in system.positions.iter().zip(&mut system.velocities) {
        v[0] = (1024. - p[0]) / 8.;
    }
    let mut spec = SimulationSpec::new(
        system,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 1.5,
        },
    );
    spec.skin = 0.;
    spec.dt = 1.;
    for backend in common::backends() {
        let start = || spec.clone().start(backend, 1, Sampling::Full(4));
        let mut batch = start()?;
        let mut split = start()?;
        batch.advance(16)?;
        split.advance(8)?;
        let dense = split.try_statistics()?;
        assert!(dense.buffered_entries >= N * (N - 1) / 2);
        split.advance(8)?;
        assert_eq!(batch.try_system()?, split.try_system()?);
        assert_eq!(batch.try_sample()?, split.try_sample()?);
        for (i, p) in batch.try_system()?.positions.iter().enumerate() {
            assert_eq!(p[0], 2048. - 16. * i as f64);
        }
        let stats = batch.try_statistics()?;
        assert_eq!(stats.buffered_entries, 0);
        assert_eq!(stats.force_evaluations, 17);
        assert_eq!(stats.virial_evaluations, 5);
        assert_eq!(stats.neighbor_builds, 17);
        assert_eq!(batch.step(), 16);

        // A callback can fall exactly on the blocked step, or later in
        // the same submitted window. A retry must publish only its final
        // completed sample. Compare against synchronous one-step reads.
        for sampling in [
            Sampling::Kinetic(1),
            Sampling::Energy(1),
            Sampling::Full(1),
            Sampling::Kinetic(8),
            Sampling::Energy(11),
            Sampling::Full(8),
            Sampling::Full(13),
        ] {
            let steps = if matches!(
                sampling,
                Sampling::Kinetic(1) | Sampling::Energy(1) | Sampling::Full(1)
            ) {
                73
            } else {
                16
            };
            let start = || spec.clone().start(backend, 1, sampling);
            let mut reference = start()?;
            let mut expected = Vec::new();
            for _ in 0..steps {
                reference.advance(1)?;
                expected.extend(reference.try_sample()?);
            }
            let mut scalars = start()?;
            let mut frames = start()?;
            let mut first = Vec::new();
            let mut second = Vec::new();
            scalars.run_samples(steps, |s| first.push(s))?;
            frames.run(steps, |f| second.push(f.sample))?;
            assert_eq!(first, expected);
            assert_eq!(second, expected);
            for md in [&scalars, &frames] {
                assert_eq!(md.try_sample()?, reference.try_sample()?);
                assert_eq!(md.try_system()?, reference.try_system()?);
                common::same_work(md.try_statistics()?, reference.try_statistics()?);
            }
        }

        // A step can also have several observations with distinct
        // physical deadlines. A capacity retry after the drift cannot
        // duplicate or skip a sample, or lose that step's required virial.
        let commands = "
            compute value step as mark every 0.5 fs
            compute value mark.samples as seen every 1 step
            group dynamic left id <= 101
            compute value (total + pressure) group left as energy every 1 step
            compute viscosity temperature 30 K group left as local every 1 step
            compute rdf cutoff 1.5 A bins 6 as g every 2 steps
            compute value pressure as press every 8 steps
            compute viscosity temperature 30 K as eta every 8 steps
        ";
        let observe = |split: bool| {
            let end = if split {
                "run 8 steps\nrun 8 steps"
            } else {
                "run 16 steps"
            };
            rusty_md::Protocol::from_spec(spec.clone(), &format!("{commands}{end}"), "resume.rmd")?
                .execute(backend, 1, std::io::sink())
        };
        let single = observe(false)?;
        let split = observe(true)?;
        assert_eq!(single.readings, split.readings);
        assert_eq!(single.readings["mark"].samples, 32);
        assert_eq!(single.readings["seen"].values, [32.]);
        assert_eq!(single.readings["g"].samples, 8);
        assert!(single.readings["g"].values.iter().any(|&value| value > 0.));
        assert_eq!(single.readings["eta"].samples, 2);
        for name in ["local", "energy"] {
            assert_eq!(single.readings[name].samples, 16);
            assert_eq!(single.readings[name].atoms, 101);
        }
        assert_eq!(single.simulation.statistics().virial_evaluations, 3);
        assert_eq!(single.simulation.statistics().force_evaluations, 17);

        // Force a growth event in the middle of an unsampled group of
        // eight steps. Recover every remaining step and the final full row.
        let mut fast = spec.clone();
        for v in &mut fast.system.velocities {
            v[0] *= 2.;
        }
        #[cfg(feature = "cuda")]
        if matches!(backend, Backend::Cuda(_)) {
            // The fourth sample needs a larger list halfway through the
            // first graph. Its dense RDF contributes to every later mean.
            let run =
                |prefix: &str| {
                    let source = format!(
                        "{prefix}\ncompute rdf cutoff 1.5 A bins 6 as g every 1 step\nrun 97 steps"
                    );
                    rusty_md::Protocol::from_spec(fast.clone(), &source, "sample-growth.rmd")?
                        .execute(common::single_device(backend), 1, std::io::sink())
                };
            let grouped = run("")?;
            let separate = run("output print step every 1 step")?;
            assert_eq!(grouped.readings, separate.readings);
            assert_eq!(grouped.readings["g"].samples, 97);
            assert!(grouped.readings["g"].values.iter().any(|&v| v > 0.));
            assert_eq!(grouped.simulation.statistics().force_evaluations, 98);
            assert_eq!(grouped.simulation.system(), separate.simulation.system());
        }
        let mut batch = fast.clone().start(backend, 1, Sampling::Full(64))?;
        let mut split = fast.start(backend, 1, Sampling::Full(64))?;
        batch.advance(64)?;
        split.advance(4)?;
        assert!(split.try_statistics()?.buffered_entries >= N * (N - 1) / 2);
        split.advance(60)?;
        assert_eq!(batch.try_system()?, split.try_system()?);
        assert_eq!(batch.try_sample()?, split.try_sample()?);
        assert_eq!(batch.try_forces()?, split.try_forces()?);
        let stats = batch.try_statistics()?;
        assert_eq!(stats.force_evaluations, 65);
        assert_eq!(stats.virial_evaluations, 2);
        assert_eq!(stats.neighbor_builds, 65);
        assert_eq!(batch.step(), 64);
    }
    Ok(())
}

#[test]
fn maxwell_draws_follow_signed_ids_across_row_permutations() {
    let ids = [i64::MAX, -7, 1, 2, i64::MIN, 0, 301, -1, 1 << 60];
    let mut system = System::new(
        Cell::orthorhombic([40.; 3]).unwrap(),
        ["Ar"; 9],
        (0..ids.len()).map(|i| [3. * i as f64, 1., 1.]).collect(),
    )
    .unwrap();
    system.ids.copy_from_slice(&ids);
    for (i, mass) in system.masses.iter_mut().enumerate() {
        *mass += i as f64;
    }
    for backend in common::backends() {
        let start = |s: System| {
            let spec = SimulationSpec::new(
                s,
                Potential::LennardJones {
                    epsilon: 0.,
                    sigma: 1.,
                    cutoff: 1.,
                },
            );
            let md = spec
                .start_with(
                    backend,
                    1,
                    Sampling::Full(1),
                    Initialization {
                        thermal: Some((350., u64::MAX - 313)),
                        repeats: None,
                    },
                )
                .unwrap();
            let sys = md.system();
            sys.ids
                .iter()
                .copied()
                .zip(sys.velocities.iter().copied())
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let expected = start(system.clone());
        let mut permuted = system.clone();
        for i in 1..ids.len() {
            permuted.swap_atoms(i - 1, i);
        }
        assert_eq!(start(permuted), expected);
        // Additional identities leave every existing draw alone.
        let mut larger = system.clone();
        larger.ids.push(7);
        larger.positions.push([30., 1., 1.]);
        larger.velocities.push([0.; 3]);
        larger.masses.push(24.);
        larger.species.push("Ar".into());
        larger.swap_atoms(0, ids.len());
        let mut actual = start(larger);
        assert!(actual.remove(&7).is_some());
        assert_eq!(actual, expected);
    }
}

#[test]
fn explicit_spatial_reads_share_the_current_observation() -> rusty_md::Result<()> {
    for backend in common::backends() {
        let mut spec = SimulationSpec::new(common::argon(), common::laws()[0].clone());
        spec.ensemble = Ensemble::NoseHoover {
            temperature: 35.,
            tau: 100.,
        };
        let mut md = spec.start(backend, 1, Sampling::Energy(3))?;
        md.set_temperature_expression("35 + step", &[])?;
        for k in 1..=7 {
            md.advance(1)?;
            let view = md.spatial()?;
            assert_eq!(view.backend(), backend);
            assert_eq!(view.step(), k);
            let want = Some(34. + k as f64);
            assert_eq!(view.try_target_temperature()?, want);
            assert_eq!(md.try_target_temperature()?, want);
            assert_eq!(md.try_settings()?.ensemble.temperature(), want);
            assert_eq!(view.try_sample()?, md.try_sample()?);
            assert_eq!(view.sample().is_some(), k % 3 == 0);
            assert!(std::ptr::eq(view.try_system()?, md.try_system()?));
            assert!(std::ptr::eq(view.try_forces()?, md.try_forces()?));
        }
        md.set_ensemble(Ensemble::Nve)?;
        assert_eq!(md.try_target_temperature()?, None);
        assert_eq!(md.spatial()?.try_target_temperature()?, None);
    }
    Ok(())
}

#[test]
fn explicit_frames_refresh_across_gaps_and_same_size_trials() -> rusty_md::Result<()> {
    use rusty_md::{Atom, Edit};

    for backend in common::backends() {
        let mut gas = System::new(
            Cell::orthorhombic([36.; 3])?,
            ["Ar", "Ar", "Ar"],
            vec![[0., 0., 0.], [4., 0., 0.], [0., 4., 0.]],
        )?;
        gas.ids = vec![-19, 91, 17];
        gas.velocities[0][0] = 0.001;
        let mut spec = SimulationSpec::new(gas, common::laws()[0].clone());
        spec.dt = 0.25;
        let mut md = spec.start(backend, 1, Sampling::Full(1))?;
        let initial = md.try_system()?.clone();
        let forces = md.try_forces()?.to_vec();
        md.advance(1)?;
        md.run_samples(5, |_| ())?;
        md.advance(1)?;
        let current = md.try_system()?.clone();
        let now = md.try_forces()?.to_vec();
        assert_ne!(initial.positions, current.positions);
        assert_ne!(initial.velocities, current.velocities);
        assert_ne!(forces, now);
        for (i, label) in ["Ne", "Kr", "He"].into_iter().enumerate() {
            let atom = Atom::new(label, [8. + i as f64, 3., 1.])?;
            let result = md.trial(Edit::Insert(atom.clone()), |candidate| {
                let s = candidate.system;
                assert_eq!(s.ids, [-19, 91, 17, 92]);
                assert_eq!(s.species[3], label);
                assert_eq!(s.masses[3], atom.mass);
                assert_eq!(s.positions[3], atom.position);
                assert_eq!(candidate.forces.len(), 4);
                false
            })?;
            assert_eq!(result, None);
            assert_eq!(md.try_system()?, &current);
            assert_eq!(md.try_forces()?, now);
        }
        // The next two edits restore the length while changing row identity.
        // No snapshot of the intermediate two-atom system is requested.
        md.delete(91)?;
        md.advance(1)?;
        let mut atom = Atom::new("Xe", [4., 1., 0.])?;
        atom.mass += 0.25;
        assert_eq!(md.insert(atom.clone())?, 92);
        md.set_ensemble(Ensemble::NoseHoover {
            temperature: 35.,
            tau: 100.,
        })?;
        md.advance(3)?;
        let mut last = None;
        md.run(2, |f| {
            assert_eq!(f.system.ids, [-19, 17, 92]);
            assert_eq!(f.system.species, ["Ar", "Ar", "Xe"]);
            assert_eq!(f.system.masses[2], atom.mass);
            last = Some((f.system.clone(), f.forces.to_vec(), f.sample));
        })?;
        let (s, force, sample) = last.unwrap();
        assert_eq!(&s, md.try_system()?);
        assert_eq!(force, md.try_forces()?);
        assert_eq!(Some(sample), md.try_sample()?);
    }
    Ok(())
}
