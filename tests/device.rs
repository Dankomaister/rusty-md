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
            Sampling::Kinetic(8),
            Sampling::Energy(11),
            Sampling::Full(8),
            Sampling::Full(13),
        ] {
            let start = || spec.clone().start(backend, 1, sampling);
            let mut reference = start()?;
            let mut expected = Vec::new();
            for _ in 0..16 {
                reference.advance(1)?;
                expected.extend(reference.try_sample()?);
            }
            let mut scalars = start()?;
            let mut frames = start()?;
            let mut first = Vec::new();
            let mut second = Vec::new();
            scalars.run_samples(16, |s| first.push(s))?;
            frames.run(16, |f| second.push(f.sample))?;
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
