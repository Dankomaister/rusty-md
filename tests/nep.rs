mod common;
use common::*;
use rusty_md::{Nep4, Settings, Simulation, System};

fn config(name: &str) -> (Nep4, System) {
    (
        Nep4::read(common::model(name)).unwrap(),
        System::read_xyz(common::xyz(name)).unwrap(),
    )
}

fn references(name: &str) -> &'static std::path::Path {
    std::path::Path::new(if common::supplied() || name == "angular" {
        "tests/fixtures/nep"
    } else {
        "tests/fixtures/synthetic/refs"
    })
}

#[test]
fn independent_nep_cpu_references() {
    let cases: &[&str] = if common::supplied() {
        &[
            "angular",
            "ReC",
            "FeC_set_1",
            "FeC_set_2",
            "FeC_set_3",
            "FeC_set_4",
            "FeC_set_5",
            "FeC_set_6",
            "FeC_set_7",
            "FeC_set_8",
            "FeC_set_9",
            "FeC_set_10",
            "C",
            "YC",
            "NiBN_1",
            "NiBN",
            "FeCH",
        ]
    } else {
        &["angular", "C", "FeC", "NiBN", "YC", "FeCH"]
    };
    for &name in cases {
        let (model, system) = config(name);
        check_reference(name, model, system, references(name));
    }
    if let Some(dir) = std::env::var_os("RMD_EXTRA_REFERENCES") {
        for name in ["Si", "SiNW", "GaAs", "PbTe", "LiH", "Diamond"] {
            let model = Nep4::read(format!("assets/extra/{name}/nep.txt")).unwrap();
            let system = System::read_xyz(format!("assets/extra/{name}/model.xyz")).unwrap();
            check_reference(name, model, system, std::path::Path::new(&dir));
        }
    }
}

fn check_reference(name: &str, model: Nep4, system: System, dir: &std::path::Path) {
    check_reference_at(name, &model, &system, dir, Settings::default().skin, None);
}

#[test]
fn angular_contributions_span_many_periodic_image_batches() {
    // All five lists have the same 44 active directed angular bonds.
    // Exhaustive enumeration of the seven-site triclinic fixture gives
    // 994..=1124 entries per row at skin 16, with active angular entries
    // across nine successive 128-edge batches. Exercise packing, prefix
    // sums, partial warps and repeated reuse of the block's scratch.
    let (model, system) = config("angular");
    for (skin, count) in [(0., 90), (5., 840), (8., 1764), (12., 4068), (16., 7538)] {
        check_reference_at(
            "angular",
            &model,
            &system,
            references("angular"),
            skin,
            Some(count),
        );
    }
}

fn check_reference_at(
    name: &str,
    model: &Nep4,
    system: &System,
    dir: &std::path::Path,
    skin: f64,
    expected: Option<usize>,
) {
    let reference: Vec<f64> = std::fs::read_to_string(dir.join(format!("{name}.ref")))
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(reference.len(), 10 + 3 * system.positions.len());
    for backend in backends() {
        for &workers in worker_counts(backend, &[1, 4]) {
            let sim = Simulation::new(
                system.clone(),
                model.clone(),
                Settings {
                    skin,
                    workers,
                    backend,
                    ..Settings::default()
                },
            )
            .unwrap();
            if let Some(count) = expected {
                assert_eq!(
                    sim.statistics().buffered_entries,
                    count,
                    "{backend:?} at skin {skin}"
                );
            }
            let sample = sim.sample().unwrap();
            let virial = sample.virial.unwrap();
            let actual: Vec<_> = std::iter::once(sample.potential.unwrap())
                .chain(virial.iter().flatten().copied())
                .chain(sim.forces().iter().flatten().copied())
                .collect();
            let worst = |r: std::ops::Range<usize>| {
                r.map(|i| (actual[i] - reference[i]).abs())
                    .fold(0., f64::max)
            };
            eprintln!(
                "{name:12} {backend:?} {workers} dU={:.3e} dW={:.3e} dF={:.3e}",
                worst(0..1),
                worst(1..10),
                worst(10..reference.len())
            );
            for (i, (a, &b)) in actual.into_iter().zip(&reference).enumerate() {
                close(a, b, if i < 10 { 1e-8 } else { 1e-9 }, 1e-10);
            }
        }
    }
}

#[test]
fn position_and_strain_derivatives() {
    let (model, system) = config("angular");
    for backend in backends() {
        check_derivatives(
            &system,
            model.clone().into(),
            backend,
            &[0, 1, 2, 3, 4, 5, 6],
            3e-7,
        );
    }
}

#[test]
fn segmented_verlet_all_ensembles() {
    use rusty_md::{Ensemble, Sampling};
    // Exercise both optional repulsion and the plain NEP4 path.
    for name in ["angular", "FeC_set_3"] {
        let (model, mut system) = config(name);
        system.thermalize(65., 1259).unwrap();
        for ensemble in ensembles() {
            for backend in backends() {
                let setup = |backend, workers, sampling| {
                    Simulation::new(
                        system.clone(),
                        model.clone(),
                        Settings {
                            backend,
                            ensemble,
                            dt: 0.1,
                            skin: 0.007,
                            workers: common::workers_for(backend, workers),
                            sampling,
                        },
                    )
                    .unwrap()
                };
                let mut whole = setup(backend, 3, Sampling::Full(3));
                let mut split = setup(backend, 3, Sampling::Full(3));
                let mut serial = setup(single_device(backend), 1, Sampling::Energy(15));
                let start = whole.sample().unwrap().total_energy().unwrap();
                let mut continuous = Vec::new();
                whole.run(15, |f| continuous.push(f.sample)).unwrap();
                let mut samples = Vec::new();
                for n in [2, 0, 9, 4] {
                    split
                        .run(n, |f| {
                            samples.push(f.sample);
                            close(f.sample.kinetic, f.system.kinetic_energy(), 1e-13, 1e-13);
                        })
                        .unwrap();
                }
                serial.advance(15).unwrap();
                assert_eq!(samples, continuous);
                assert!(samples.iter().map(|s| s.step).eq([3, 6, 9, 12, 15]));
                assert_eq!(whole.system(), split.system());
                assert_eq!(whole.forces(), split.forces());
                assert_eq!(whole.sample(), split.sample());
                same_work(whole.statistics(), split.statistics());
                assert_eq!(whole.statistics().force_evaluations, 16);
                assert!(whole.statistics().neighbor_builds > 1);
                for (&a, &b) in whole
                    .system()
                    .velocities
                    .iter()
                    .flatten()
                    .zip(serial.system().velocities.iter().flatten())
                {
                    close(a, b, 1e-12, 1e-11);
                }
                let final_energy = whole.sample().unwrap().total_energy().unwrap();
                close(
                    final_energy,
                    serial.sample().unwrap().total_energy().unwrap(),
                    1e-10,
                    1e-11,
                );
                if ensemble == Ensemble::Nve {
                    // The synthetic case has >60 eV/Å repulsive forces. Compare
                    // at identical physical times as dt is refined.
                    let mut previous = (final_energy - start).abs();
                    for factor in [2, 4] {
                        let mut finer = Simulation::new(
                            system.clone(),
                            model.clone(),
                            Settings {
                                dt: 0.1 / factor as f64,
                                sampling: Sampling::Energy(15 * factor),
                                backend,
                                ..Settings::default()
                            },
                        )
                        .unwrap();
                        finer.advance(15 * factor).unwrap();
                        let end = finer.sample().unwrap().total_energy().unwrap();
                        let error = (end - start).abs();
                        eprintln!(
                            "{name} dt={} coarse={previous:.6e} fine={error:.6e}",
                            0.1 / factor as f64
                        );
                        assert!(error < previous * 0.27 + 1e-10);
                        close(start, end, 2e-3, 1e-6);
                        previous = error;
                    }
                }
            }
        }
    }
}

#[test]
fn species_permutation_and_missing_elements() {
    let (model, mut s) = config("angular");
    let run = |s| {
        Simulation::new(
            s,
            model.clone(),
            Settings {
                backend: required_cuda().unwrap_or_default(),
                ..Settings::default()
            },
        )
    };
    let direct = run(s.clone()).unwrap();
    let n = s.ids.len();
    for i in 0..n / 2 {
        s.swap_atoms(i, n - 1 - i);
    }
    let reverse = run(s.clone()).unwrap();
    assert!(
        direct
            .system()
            .ids
            .iter()
            .eq(reverse.system().ids.iter().rev())
    );
    for (&a, &b) in direct
        .forces()
        .iter()
        .flatten()
        .zip(reverse.forces().iter().rev().flatten())
    {
        close(a, b, 1e-12, 1e-13);
    }
    s.species[1] = "Fe".to_string();
    assert!(run(s).err().unwrap().to_string().contains("Fe"));
}

#[test]
fn interleaved_species_keep_force_owners_across_batches() {
    for name in ["FeC_set_5", "NiBN", "YC"] {
        let (model, original) = config(name);
        let mut order: Vec<_> = (0..original.positions.len()).collect();
        order.sort_unstable_by_key(|&i| (i as u32).wrapping_mul(2_654_435_761));
        let mut mixed = original.clone();
        for (i, &j) in order.iter().enumerate() {
            mixed.ids[i] = original.ids[j];
            mixed.species[i].clone_from(&original.species[j]);
            mixed.masses[i] = original.masses[j];
            mixed.positions[i] = original.positions[j];
            mixed.velocities[i] = original.velocities[j];
        }
        let options = Settings {
            dt: 0.1,
            ..Settings::default()
        };
        for backend in backends() {
            for &workers in worker_counts(backend, &[1, 5]) {
                let mut reference = Simulation::new(
                    original.clone(),
                    model.clone(),
                    Settings {
                        backend: rusty_md::Backend::Portable,
                        workers: 1,
                        ..options
                    },
                )
                .unwrap();
                let mut test = Simulation::new(
                    mixed.clone(),
                    model.clone(),
                    Settings {
                        backend,
                        workers,
                        ..options
                    },
                )
                .unwrap();
                for steps in [0, 1, 2] {
                    reference.advance(steps).unwrap();
                    test.advance(steps).unwrap();
                    let a = test.sample().unwrap();
                    let b = reference.sample().unwrap();
                    close(a.potential.unwrap(), b.potential.unwrap(), 1e-8, 1e-10);
                    for (x, y) in a
                        .virial
                        .unwrap()
                        .into_iter()
                        .flatten()
                        .zip(b.virial.unwrap().into_iter().flatten())
                    {
                        close(x, y, 1e-8, 1e-10);
                    }
                    for (i, &j) in order.iter().enumerate() {
                        assert_eq!(test.system().ids[i], reference.system().ids[j]);
                        for (x, y) in test.forces()[i].into_iter().zip(reference.forces()[j]) {
                            close(x, y, 1e-9, 1e-10);
                        }
                    }
                }
            }
        }
    }
}

fn minimal(zbl: bool) -> Nep4 {
    // All weights zero. The only possible contribution is ZBL.
    let header = if zbl {
        "nep4_zbl 1 C\nzbl 1 2"
    } else {
        "nep4 1 C"
    };
    let data = format!(
        "{header}\ncutoff 1.5 1.2 0 0\nn_max 0 0\nbasis_size 0 0\nl_max 1 0 0\nANN 1 0\n0 0 0 0 0 0 0 1 1"
    );
    data.parse().unwrap()
}

#[test]
fn zbl_resolves_nonzero_gaps_at_a_periodic_overlap() {
    // At the origin the four screening weights sum to one. For r < 2e-18
    // the screening correction is below one unit roundoff. Check the
    // Coulomb limits of r U, r² F and r W even when r² is below 1e-300.
    let c = 14.399645 * 36.;
    let cell = rusty_md::Cell::new([[10.1, -2., 1.5], [1., 20., 2.], [0.2, 0., 20.]]).unwrap();
    for backend in backends() {
        for exponent in [-62, -255, -507] {
            for sign in [-1., 1.] {
                let a = 2f64.powi(exponent);
                let r = 5. * a;
                let unit = [0., sign * 0.6, -0.8];
                // B + 2a₁ − A = (0, ±3a, −4a) exactly in the inputs.
                let s = System::new(
                    cell,
                    ["C"; 2],
                    vec![[31., -4., 3.], [10.8, sign * 3. * a, -4. * a]],
                )
                .unwrap();
                let sim = Simulation::new(
                    s,
                    minimal(true),
                    Settings {
                        backend,
                        workers: common::workers_for(backend, 2),
                        ..Settings::default()
                    },
                )
                .unwrap();
                let sample = sim.sample().unwrap();
                close(sample.potential.unwrap() * r, c, 0., 5e-14);
                for (i, u) in unit.into_iter().enumerate() {
                    close(sim.forces()[0][i] * r * r, -c * u, 0., 5e-14);
                    close(sim.forces()[1][i] * r * r, c * u, 0., 5e-14);
                    for (w, v) in sample.virial.unwrap()[i].into_iter().zip(unit) {
                        close(w * r, c * u * v, 0., 5e-14);
                    }
                }
            }
        }
    }
}

#[test]
fn zbl_covers_its_own_radius_and_switches_smoothly() {
    let potential = minimal(true);
    for backend in backends() {
        let run = |r| {
            let s = System::new(
                rusty_md::Cell::orthorhombic([12.; 3]).unwrap(),
                ["C"; 2],
                vec![[0.; 3], [r, 0., 0.]],
            )
            .unwrap();
            let sim = Simulation::new(
                s,
                potential.clone(),
                Settings {
                    backend,
                    skin: 0.01,
                    ..Settings::default()
                },
            )
            .unwrap();
            (sim.sample().unwrap().potential.unwrap(), sim.forces()[0][0])
        };
        for r in [0.8, 1., 1.4, 1.8, 2., 2.2] {
            let (e, f) = run(r);
            let h = 1e-6;
            close(f, (run(r + h).0 - run(r - h).0) / (2. * h), 3e-5, 1e-7);
            if r >= 2. {
                assert_eq!((e, f), (0., 0.));
            } else {
                assert!(e > 0. && f < 0.);
            }
        }
    }
}

#[test]
fn external_leapfrog_trajectories() {
    // All force calls for these trajectories were made in NEP_CPU. The
    // external driver uses one whole impulse per staggered velocity update.
    for name in ["C", if supplied() { "FeC_set_5" } else { "FeC" }, "angular"] {
        let (model, mut system) = config(name);
        let reference =
            std::fs::read_to_string(references(name).join(format!("{name}.traj"))).unwrap();
        let mut lines = reference.lines();
        let (steps, dt) = lines.next().unwrap().split_once(' ').unwrap();
        let steps = steps.parse::<u64>().unwrap();
        let dt = dt.parse().unwrap();
        let mut fields = lines
            .flat_map(str::split_whitespace)
            .map(|s| s.parse::<f64>().unwrap());
        for v in system.velocities.iter_mut().flatten() {
            *v = fields.next().unwrap();
        }
        let history: Vec<[f64; 11]> = (0..=steps)
            .map(|_| std::array::from_fn(|_| fields.next().unwrap()))
            .collect();
        let end: Vec<[f64; 9]> = (0..system.positions.len())
            .map(|_| std::array::from_fn(|_| fields.next().unwrap()))
            .collect();
        assert_eq!(fields.next(), None);
        for backend in backends() {
            for &workers in worker_counts(backend, &[1, 5]) {
                let mut sim = Simulation::new(
                    system.clone(),
                    model.clone(),
                    Settings {
                        backend,
                        workers,
                        dt,
                        skin: 0.045,
                        ..Settings::default()
                    },
                )
                .unwrap();
                let mut worst = [0f64; 4];
                let mut check = |s: rusty_md::Sample| {
                    let expected = history[s.step as usize];
                    let sample = [s.kinetic, s.potential.unwrap()]
                        .into_iter()
                        .chain(s.virial.unwrap().into_iter().flatten());
                    for (i, (a, b)) in sample.zip(expected).enumerate() {
                        worst[i.min(2)] = worst[i.min(2)].max((a - b).abs());
                        close(a, b, if i == 0 { 1e-10 } else { 1e-8 }, 1e-10);
                    }
                };
                check(sim.sample().unwrap());
                for span in [7, steps - 7] {
                    sim.run(span, |frame| check(frame.sample)).unwrap();
                }
                assert_eq!(sim.statistics().force_evaluations, steps + 1);
                assert!(sim.statistics().neighbor_builds > 1);
                for (i, row) in end.iter().enumerate() {
                    for k in 0..3 {
                        close(sim.system().positions[i][k], row[k], 1e-11, 1e-13);
                        close(sim.system().velocities[i][k], row[k + 3], 1e-12, 1e-11);
                        let f = sim.forces()[i][k];
                        close(f, row[k + 6], 1e-9, 1e-10);
                        worst[3] = worst[3].max((f - row[k + 6]).abs());
                    }
                }
                eprintln!("{name} {backend:?} {workers} max |dK,dU,dW,dF| {worst:?}");
            }
        }
    }
}

#[test]
fn moving_multispecies_environments_match_fresh_lists() {
    // More angular packets may be needed after a rebuild even if the
    // total number of radial packets does not increase. The number of
    // angular channels here also leaves a short final SIMD tile.
    let (model, mut system) = config("NiBN");
    system.thermalize(300., 4815).unwrap();
    compare_fresh(&model, &system, 357, &[1, 3]);
}

#[test]
fn periodic_images_follow_moving_nep_environments() {
    // The small triclinic crystal has many periodic replicas and a
    // long-lived list. The translating carbon lattice crosses faces
    // and soon switches from a worker-local to a global refresh.
    for (name, steps, drift) in [("YC", 187, 0.), ("C", 85, 0.036)] {
        let (model, mut system) = config(name);
        system.thermalize(300., 4815).unwrap();
        for v in &mut system.velocities {
            v[0] += drift;
        }
        compare_fresh(&model, &system, steps, &[4]);
    }
}

fn assert_fresh(model: &Nep4, frame: rusty_md::Frame<'_>) {
    // Check at the same positions, allowing for chaotic motion.
    let fresh = Simulation::new(
        frame.system.clone(),
        model.clone(),
        Settings {
            skin: 0.,
            ..Settings::default()
        },
    )
    .unwrap();
    let expected = fresh.sample().unwrap();
    close(
        frame.sample.potential.unwrap(),
        expected.potential.unwrap(),
        1e-9,
        1e-11,
    );
    for (a, b) in frame
        .sample
        .virial
        .unwrap()
        .into_iter()
        .flatten()
        .zip(expected.virial.unwrap().into_iter().flatten())
    {
        close(a, b, 1e-9, 1e-11);
    }
    for (&a, &b) in frame
        .forces
        .iter()
        .flatten()
        .zip(fresh.forces().iter().flatten())
    {
        close(a, b, 1e-10, 1e-11);
    }
}

fn icosahedron() -> Vec<rusty_md::Vec3> {
    let phi = 0.5 * (1. + 5_f64.sqrt());
    let mut directions = vec![[0.; 3]];
    for x in [-1., 1.] {
        for y in [-phi, phi] {
            for axis in 0..3 {
                let mut v = [0., x, y].map(|c| c / (1. + phi * phi).sqrt());
                v.rotate_right(axis);
                directions.push(v);
            }
        }
    }
    directions
}

#[test]
fn buffered_nep_environments_can_turn_on_and_off_without_a_rebuild() {
    // Vertices of a regular icosahedron. The twelve neighbors of the
    // center span a packet and a tail. Vertex-vertex distances remain
    // outside the interaction sphere for the entire trajectory.
    let directions = icosahedron();
    let network = |cutoffs: &str| {
        let data = format!(
            "nep4 1 C\ncutoff {cutoffs} 0 0\nn_max 0 0\nbasis_size 0 0\nl_max 1 0 0\nANN 1 0\n1 1 0 1 0 1 1 1 1"
        );
        data.parse::<Nep4>().unwrap()
    };
    // One of the radial, angular and universal ZBL cutoffs alone
    // bounds the whole environment in each model.
    for model in [network("2 1.2"), network("1.2 2"), minimal(true)] {
        for sign in [-1., 1.] {
            let r = 2. + sign * 0.035;
            let cell =
                rusty_md::Cell::new([[12., 0., 0.], [1.3, 12., 0.], [-0.7, 1., 12.]]).unwrap();
            let positions = directions.iter().map(|u| u.map(|x| r * x)).collect();
            let mut gas = System::new(cell, ["C"; 13], positions).unwrap();
            for (i, u) in directions.iter().enumerate() {
                gas.velocities[i] = u.map(|x| -sign * x * (0.008 + 0.001 * (i % 4) as f64));
            }
            for backend in backends() {
                for &workers in worker_counts(backend, &[1, 3]) {
                    let mut md = Simulation::new(
                        gas.clone(),
                        model.clone(),
                        Settings {
                            backend,
                            workers,
                            skin: 0.25,
                            ..Settings::default()
                        },
                    )
                    .unwrap();
                    #[cfg(feature = "profile")]
                    let check_packets = |sim: &Simulation, active: bool| {
                        if backend == rusty_md::Backend::Avx512 {
                            let workers = sim.worker_profiles();
                            let evaluated = workers.iter().map(|w| w.packets).sum::<usize>();
                            let skipped = workers.iter().map(|w| w.skipped_packets).sum::<usize>();
                            // The center has two packets. Each vertex sees
                            // the center and five adjacent vertices in the list.
                            // One worker batches eight vertices in six columns,
                            // leaving four ordinary rows. On three workers no
                            // assignment can fill an eight-center batch.
                            assert_eq!(
                                evaluated + skipped,
                                if workers.len() == 1 {
                                    2 + 6 + 4
                                } else {
                                    2 + 12
                                }
                            );
                            assert_eq!(evaluated != 0, active);
                        }
                    };
                    #[cfg(feature = "profile")]
                    check_packets(&md, sign < 0.);
                    let start = md.sample().unwrap().potential.unwrap();
                    assert_eq!(start > 0., sign < 0.);
                    let listed = md.statistics().buffered_entries;
                    assert!(listed >= 24);
                    md.run(8, |frame| assert_fresh(&model, frame)).unwrap();
                    let end = md.sample().unwrap().potential.unwrap();
                    assert_eq!(end > 0., sign > 0.);
                    #[cfg(feature = "profile")]
                    check_packets(&md, sign > 0.);
                    assert_eq!(md.statistics().buffered_entries, listed);
                    assert_eq!(md.statistics().neighbor_builds, 1);
                    assert_eq!(md.statistics().force_evaluations, 9);
                }
            }
        }
    }
}

fn compare_fresh(model: &Nep4, system: &System, steps: u64, counts: &[usize]) {
    use rusty_md::Sampling;
    for backend in backends() {
        for &workers in worker_counts(backend, counts) {
            let mut md = Simulation::new(
                system.clone(),
                model.clone(),
                Settings {
                    backend,
                    workers,
                    sampling: Sampling::Full(if steps < 100 { 5 } else { 17 }),
                    ..Settings::default()
                },
            )
            .unwrap();
            md.run(steps, |frame| assert_fresh(model, frame)).unwrap();
            assert!(md.statistics().neighbor_builds > 1);
        }
    }
}

#[test]
fn cluster_nve_energy_and_momentum_over_rebuilds() {
    // Same physical times, natural Fe and C masses. The cluster moves
    // through many buffer rebuilds under the fitted many-body forces.
    let (model, mut s) = config("FeC_set_5");
    s.thermalize(250., 6283).unwrap();
    let momentum = |s: &System| -> [f64; 3] {
        std::array::from_fn(|a| {
            s.masses
                .iter()
                .zip(&s.velocities)
                .map(|(m, v)| m * v[a])
                .sum()
        })
    };
    let p0 = momentum(&s);
    for backend in backends() {
        for &workers in worker_counts(backend, &[1, 4]) {
            let mut last = None;
            for subdivide in [1, 2, 4] {
                let mut sim = Simulation::new(
                    s.clone(),
                    model.clone(),
                    Settings {
                        backend,
                        workers,
                        skin: 0.25,
                        dt: 1. / subdivide as f64,
                        sampling: rusty_md::Sampling::Energy(subdivide),
                        ..Settings::default()
                    },
                )
                .unwrap();
                let e0 = sim.sample().unwrap().total_energy().unwrap();
                let mut kmax = 0.0_f64;
                let mut tail = 0.0_f64;
                let (mut de, mut dp) = (0.0_f64, 0.0_f64);
                sim.run(256 * subdivide, |f| {
                    let eerr = (f.sample.total_energy().unwrap() - e0).abs();
                    if f.sample.time >= 128. {
                        tail = tail.max(eerr);
                    }
                    kmax = kmax.max(f.sample.kinetic);
                    de = de.max(eerr);
                    for (a, b) in p0.into_iter().zip(momentum(f.system)) {
                        dp = dp.max((b - a).abs());
                    }
                })
                .unwrap();
                let builds = sim.statistics().neighbor_builds;
                eprintln!(
                    "FeC cluster {backend:?} ×{workers} dt={} max |dE|={de:.5e} |dp|={dp:.5e} builds={builds}",
                    sim.settings().dt
                );
                // This unrelaxed cluster converts ~20 eV into kinetic
                // energy. Resolve that motion relative to the kinetic
                // scale, independently of the large binding-energy offset.
                assert!(de < 0.006 * kmax * sim.settings().dt.powi(2));
                assert!(tail < de, "energy excursion grew in the second half");
                assert!(dp < 5e-10);
                assert!(builds > 10);
                if let Some(coarse) = last {
                    assert!(de < 5e-4 * s.positions.len() as f64);
                    assert!(de < 0.28 * coarse, "coarse={coarse} fine={de}");
                }
                last = Some(de);
            }
        }
    }
}

#[test]
fn independent_teams_can_move_between_callers_and_share_a_fit() {
    // All trajectories use one parsed model but own their workspaces,
    // lists, task mailboxes and random streams. Start each on this thread,
    // run the middle segment on separate threads, then bring them back.
    use rusty_md::{Ensemble, Sampling};
    let (fit, mut system) = config("YC");
    system.thermalize(240., 92).unwrap();
    let choices = backends();
    let setup = |i: usize| {
        Simulation::new(
            system.clone(),
            fit.clone(),
            Settings {
                dt: 0.5,
                workers: common::workers_for(choices[i % choices.len()], i + 1),
                backend: choices[i % choices.len()],
                skin: 0.07,
                ensemble: Ensemble::Svr {
                    temperature: 300.,
                    tau: 50.,
                    seed: 171 + i as u64,
                },
                sampling: Sampling::Full(5),
            },
        )
        .unwrap()
    };
    let mut group: Vec<_> = (0..4).map(setup).collect();
    for sim in &mut group {
        sim.advance(7).unwrap();
    }
    let returned = std::thread::scope(|scope| {
        let jobs: Vec<_> = group
            .into_iter()
            .map(|mut sim| {
                scope.spawn(move || {
                    sim.advance(56).unwrap();
                    sim
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap())
            .collect::<Vec<_>>()
    });
    for (i, mut sim) in returned.into_iter().enumerate() {
        sim.advance(17).unwrap();
        let mut alone = setup(i);
        alone.advance(80).unwrap();
        assert_eq!(sim.system(), alone.system());
        assert_eq!(sim.forces(), alone.forces());
        assert_eq!(sim.sample(), alone.sample());
        assert!(sim.statistics().neighbor_builds > 1);
        same_work(sim.statistics(), alone.statistics());
    }
}

#[test]
fn supplied_fits_virtual_work() {
    // Deform the lattice and positions affinely while moving every atom
    // independently. The total work combines the virial and all forces.
    use rusty_md::{Cell, Vec3};
    let strain = [
        [0.10, 0.13, -0.05],
        [0.07, -0.20, 0.11],
        [-0.08, 0.09, 0.12],
    ];
    let dot = |a: Vec3, b: Vec3| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
    for name in ["C", "FeC_set_5", "NiBN", "YC"] {
        let (model, system) = config(name);
        for backend in backends() {
            let run = |s| {
                Simulation::new(
                    s,
                    model.clone(),
                    Settings {
                        backend,
                        workers: common::workers_for(backend, 3),
                        ..Settings::default()
                    },
                )
                .unwrap()
            };
            let sim = run(system.clone());
            let w = sim.sample().unwrap().virial.unwrap();
            let cell_work: f64 = (0..3).map(|b| dot(strain[b], w.map(|row| row[b]))).sum();
            let mut max_error = 0.0_f64;
            for phase in [0.32, 4.65, 7.21] {
                let motion = |i: usize| -> Vec3 {
                    std::array::from_fn(|k| (phase * (i * 3 + k + 1) as f64).sin())
                };
                let expected = cell_work
                    + sim
                        .forces()
                        .iter()
                        .enumerate()
                        .map(|(i, &f)| dot(f, motion(i)))
                        .sum::<f64>();
                let energy = |h: f64| {
                    let affine = |p: Vec3| std::array::from_fn(|b| p[b] + h * dot(strain[b], p));
                    let mut s = system.clone();
                    s.cell = Cell::new(s.cell.vectors().map(affine)).unwrap();
                    for (i, p) in s.positions.iter_mut().enumerate() {
                        let q = affine(*p);
                        let d = motion(i);
                        *p = std::array::from_fn(|k| q[k] + h * d[k]);
                    }
                    run(s).sample().unwrap().potential.unwrap()
                };
                let h = 2e-6;
                let measured = (energy(-h) - energy(h)) / (2. * h);
                close(measured, expected, 3e-6, 3e-9);
                max_error = max_error.max((measured - expected).abs());
            }
            eprintln!("{name} {backend:?} maximum virtual work error {max_error:.4e} eV");
        }
    }
}

#[test]
#[cfg(feature = "profile-workers")]
fn diagnostic_profiles_cover_each_force_assignment() {
    let (model, system) = config("FeC_set_5");
    for backend in backends() {
        let options = Settings {
            workers: common::workers_for(backend, 4),
            backend,
            ..Settings::default()
        };
        let mut sim = Simulation::new(system.clone(), model.clone(), options).unwrap();
        let mut before = rusty_md::Statistics::default();
        for step in 0..3 {
            if step > 0 {
                sim.advance(1).unwrap();
            }
            let stats = sim.statistics();
            let work = sim.worker_profiles();
            if let rusty_md::Backend::Cuda(devices) = backend {
                // A CUDA rank is a device, with its own stream. Never
                // present host worker timings as measurements of GPU work.
                assert_eq!(stats.active_workers, devices.ordinals().count());
                assert_eq!(stats.force_evaluations, step + 1);
                assert!(stats.buffered_entries > 0);
                assert_eq!(stats.profile, rusty_md::Profile::default());
                assert!(work.is_empty() && sim.last_wrapping_time().is_zero());
                continue;
            }
            assert_eq!(work.len(), stats.active_workers);
            assert_eq!(
                work.iter().map(|w| w.centers).sum::<usize>(),
                system.positions.len()
            );
            assert_eq!(
                work.iter().map(|w| w.edges).sum::<usize>(),
                stats.buffered_entries
            );
            let sum = work.iter().map(|w| w.elapsed).sum::<std::time::Duration>();
            assert_eq!(stats.profile.worker_sum - before.profile.worker_sum, sum);
            assert_eq!(
                stats.profile.worker_longest - before.profile.worker_longest,
                work.iter().map(|w| w.elapsed).max().unwrap()
            );
            for w in work {
                if cfg!(feature = "profile") {
                    assert!(w.batches > 0 && w.batches <= w.centers);
                    assert!(w.packet_width > 0);
                } else {
                    assert_eq!(w.batches + w.packet_width + w.packets, 0);
                    assert!(w.forward.is_zero() && w.backward.is_zero());
                }
                assert!(w.direct_centers + w.grouped_centers <= w.centers);
                assert!(
                    w.radial_lanes <= w.radial_slots
                        && w.radial_slots <= w.packets * w.packet_width
                );
                assert!(
                    w.angular_lanes <= w.angular_slots
                        && w.angular_slots <= w.angular_packets * w.packet_width
                );
                assert!(w.joined_packets <= w.angular_packets);
                if backend == rusty_md::Backend::Avx512 {
                    assert!(w.angular_packets + w.joined_packets <= w.packets);
                } else {
                    assert_eq!(w.joined_packets, 0);
                }
                assert!(w.radial_lanes <= w.edges);
                assert!(w.delay + w.elapsed <= stats.profile.compute - before.profile.compute);
            }
            before = stats;
        }
    }
}

/// With no edges every descriptor is zero, but network biases survive.
#[test]
fn isolated_sites_keep_their_network_energy() {
    let model: Nep4 = "nep4 1 C\ncutoff 2 1.5 0 0\nn_max 0 0\nbasis_size 0 0\nl_max 1 0 0\nANN 1 0\n1 1 0.25 2 -0.5 1 1 1 1"
        .parse().unwrap();
    let cell = rusty_md::Cell::orthorhombic([68., 12., 12.]).unwrap();
    let pos = (0..17).map(|i| [4. * i as f64, 0., 0.]).collect();
    let mut system = System::new(cell, ["C"; 17], pos).unwrap();
    system.velocities.fill([-0.07, 0., 0.]);
    let expected = 17. * (0.5 - 2. * 0.25_f64.tanh());
    for backend in backends() {
        for &workers in worker_counts(backend, &[1, 3]) {
            let settings = Settings {
                backend,
                workers,
                ..Settings::default()
            };
            let mut md = Simulation::new(system.clone(), model.clone(), settings).unwrap();
            for _ in 0..12 {
                md.advance(1).unwrap();
                assert_eq!(md.statistics().buffered_entries, 0);
                assert_eq!(md.forces(), &[[0.; 3]; 17]);
                let sample = md.sample().unwrap();
                assert_eq!(sample.virial, Some([[0.; 3]; 3]));
                close(sample.potential.unwrap(), expected, 1e-14, 1e-14);
            }
            assert_eq!(md.statistics().neighbor_builds, 3);
            assert_eq!(md.statistics().force_evaluations, 13);
        }
    }
}

// In the linear limit c tanh(q/c) agrees with q up to O(1/c²).
// The large readout exposes small-argument cancellation in the neuron.
// Nine isolated dimers cover both full eight-site batches and short tails.
#[test]
fn small_activations_preserve_the_radial_energy_and_force() {
    use std::f64::consts::FRAC_PI_4;
    let cell = rusty_md::Cell::orthorhombic([99., 12., 12.]).unwrap();
    for power in [40, 60, 300, 1023] {
        let c = 2.0_f64.powi(power);
        let model: Nep4 = format!(
            "nep4 1 C\ncutoff 4 1.5 0 0\nn_max 0 0\nbasis_size 0 0\nl_max 1 0 0\nANN 1 0\n{:e} 0 0 {c:e} 0 1 1 1 1",
            c.recip()
        ).parse().unwrap();
        for r in [1.75, 2., 2.25] {
            let positions = (0..9)
                .flat_map(|i| {
                    let x = f64::from(i) * 11.;
                    [[x, 0., 0.], [x + r, 0., 0.]]
                })
                .collect();
            let system = System::new(cell, ["C"; 18], positions).unwrap();
            let u = 1. + (FRAC_PI_4 * r).cos();
            let du = -FRAC_PI_4 * (FRAC_PI_4 * r).sin();
            for backend in backends() {
                for &workers in worker_counts(backend, &[1, 3]) {
                    let settings = Settings {
                        backend,
                        workers,
                        ..Settings::default()
                    };
                    let sim = Simulation::new(system.clone(), model.clone(), settings).unwrap();
                    let frame = sim.sample().unwrap();
                    close(frame.potential.unwrap(), 9. * u, 5e-14, 1e-14);
                    close(frame.virial.unwrap()[0][0], -9. * r * du, 5e-14, 1e-14);
                    for pair in sim.forces().as_chunks::<2>().0 {
                        close(pair[0][0], du, 1e-14, 1e-14);
                        close(pair[1][0], -du, 1e-14, 1e-14);
                    }
                }
            }
        }
    }
}

/// Mixed C and Si dimers approach through a tilted cell's x face,
/// traverse the buffer, interact, then separate. One hidden unit per
/// element sees only the zeroth radial basis. ZBL is out of range.
#[test]
fn isolated_sites_enter_and_leave_mixed_batches() {
    const N: usize = 63;
    let model: Nep4 = "nep4_zbl 2 C Si
zbl 0.25 0.75
cutoff 2 1.25 0 0
n_max 0 0
basis_size 0 0
l_max 1 0 0
ANN 1 0
1.25 0 -0.75 0.002
-2 0 0.5 -0.0015
-0.125
1 0.75 -1.25 0.625
1 1 1 1
1 1"
    .parse()
    .unwrap();
    let cell = rusty_md::Cell::new([[20., 0., 0.], [4., 80., 0.], [-7., 1., 64.]]).unwrap();
    let mut species = [0; 2 * N];
    let mut pos = vec![[0.; 3]; 2 * N];
    let partner = |i: usize| N + (17 * i) % N;
    for i in 0..N {
        let j = partner(i);
        let y = 4. + 8. * (i % 9) as f64;
        let z = 4. + 8. * (i / 9) as f64;
        let gap = if i % 3 == 2 { 3.5 } else { 1.6 };
        pos[i] = [16.5, y, z];
        pos[j] = [0.15, y + gap, z];
        species[i] = i % 2;
        species[j] = i / 2 % 2;
    }
    let mut initial = System::new(cell, species.map(|t| ["C", "Si"][t]), pos).unwrap();
    initial.velocities[..N].fill([0.025, 0., 0.]);
    for backend in backends() {
        for &workers in worker_counts(backend, &[1, 4]) {
            let options = Settings {
                backend,
                workers,
                skin: 1.25,
                ..Settings::default()
            };
            let mut md = Simulation::new(initial.clone(), model.clone(), options).unwrap();
            for step in [0, 36, 80, 120, 145, 171, 210, 270, 320] {
                md.advance(step - md.step()).unwrap();
                let p = &md.system().positions;
                let mut energy = 0.;
                let mut virial = [[0.; 3]; 3];
                for i in 0..N {
                    let j = partner(i);
                    let d: [f64; 3] =
                        std::array::from_fn(|k| p[j][k] - p[i][k] + if k == 0 { 20. } else { 0. });
                    let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
                    assert!(r > 1.25);
                    let angle = std::f64::consts::FRAC_PI_2;
                    let (s, c) = (angle * r.min(2.)).sin_cos();
                    let mut deriv = 0.;
                    for (a, b) in [(species[i], species[j]), (species[j], species[i])] {
                        let w = [1.25, -2.][a] * [[1., 0.75], [-1.25, 0.625]][a][b];
                        let act = (w * 0.5 * (1. + c) - [-0.75, 0.5][a]).tanh();
                        let v = [0.002, -0.0015][a];
                        energy += v * act + 0.125;
                        if r < 2. {
                            deriv -= v * (1. - act * act) * w * 0.5 * angle * s;
                        }
                    }
                    for k in 0..3 {
                        let f = deriv * d[k] / r;
                        close(md.forces()[i][k], f, 1e-14, 1e-12);
                        close(md.forces()[j][k], -f, 1e-14, 1e-12);
                        for a in 0..3 {
                            virial[a][k] -= f * d[a];
                        }
                    }
                }
                let frame = md.sample().unwrap();
                close(frame.potential.unwrap(), energy, 1e-13, 1e-13);
                for (got, want) in frame
                    .virial
                    .unwrap()
                    .into_iter()
                    .flatten()
                    .zip(virial.into_iter().flatten())
                {
                    close(got, want, 1e-13, 1e-12);
                }
                if step == 0 || step == 320 {
                    assert_eq!(md.statistics().buffered_entries, 0);
                }
                if step == 145 {
                    assert_eq!(md.statistics().buffered_entries, 84);
                }
            }
        }
    }
}

#[test]
fn mixed_angular_packets_follow_face_and_cutoff_crossings() {
    // The fixture uses ZBL, degree eight, all six optional invariants
    // and independent weights for the two directions of a pair.
    // Every center sees two short species groups in these triangles.
    const N: usize = 17;
    let (model, _) = config("angular");
    let cell =
        rusty_md::Cell::new([[24., 0., 0.], [0., 24., 0.], [0., 2., 18. * N as f64]]).unwrap();
    for outward in [true, false] {
        let mut positions = Vec::new();
        for i in 0..N {
            let z = 8. + 18. * i as f64;
            let y = 10. + 0.011 * i as f64;
            // Put some O-Y bonds inside the ZBL switch.
            let yttrium = if i % 3 == 0 {
                [21.73, y + 0.12, z + 0.07]
            } else {
                [22., y + 1.35, z + 0.4]
            };
            let x = if outward { -0.03 } else { 0.35 };
            positions.extend([[20.06, y, z], yttrium, [x, y + 0.01, z + 0.18]]);
        }
        let mut system = System::new(
            cell,
            ["O", "Y", "Si"].into_iter().cycle().take(3 * N),
            positions,
        )
        .unwrap();
        for v in system.velocities.iter_mut().skip(2).step_by(3) {
            v[0] = if outward { 0.036 } else { -0.036 };
        }
        for backend in backends() {
            if outward {
                check_derivatives(&system, model.clone().into(), backend, &[0, 2, 4, 50], 1e-8);
            }
            for &workers in worker_counts(backend, &[1, 3]) {
                let mut md = Simulation::new(
                    system.clone(),
                    model.clone(),
                    Settings {
                        workers,
                        backend,
                        skin: 1.2,
                        ..Settings::default()
                    },
                )
                .unwrap();
                // Only O-Si crosses its angular cutoff of 4.15. The
                // longer radial range stays active for all six directions.
                for step in 0..=12 {
                    if step != 0 {
                        md.run(1, |frame| assert_fresh(&model, frame)).unwrap();
                    }
                    if step == 0 || step == 12 {
                        let inside = outward == (step == 0);
                        for [oxygen, _, silicon] in md.system().positions.as_chunks::<3>().0 {
                            assert_eq!(silicon[0] < 0., inside);
                            let mut d: rusty_md::Vec3 =
                                std::array::from_fn(|k| silicon[k] - oxygen[k]);
                            d[0] += 24.;
                            assert_eq!(
                                d.map(|v| v * v).into_iter().sum::<f64>() < 4.15_f64.powi(2),
                                inside
                            );
                        }
                        #[cfg(feature = "profile")]
                        if backend == rusty_md::Backend::Avx512 {
                            let sum = |get: fn(&rusty_md::WorkerProfile) -> usize| {
                                md.worker_profiles().iter().map(get).sum::<usize>()
                            };
                            assert_eq!(sum(|w| w.radial_lanes), 6 * N);
                            // With both O-Si directions in range, all
                            // centers can join. Outside, only Y can.
                            // With one worker, two groups of eight
                            // triangles put centers in lanes. The last
                            // triangle still joins across its species.
                            // The smaller assignments have no such batch.
                            let groups = if workers == 1 { 2 } else { 0 };
                            assert_eq!(sum(|w| w.grouped_centers), 24 * groups);
                            let ordinary = N - 8 * groups;
                            let live = if inside { 6 } else { 4 };
                            assert_eq!(sum(|w| w.packets), 6 * (groups + ordinary));
                            assert_eq!(
                                sum(|w| w.joined_packets),
                                if inside { 3 * ordinary } else { ordinary }
                            );
                            assert_eq!(sum(|w| w.angular_packets), live * groups + 3 * ordinary);
                            assert_eq!(
                                sum(|w| w.angular_lanes),
                                if inside { 6 * N } else { 4 * N }
                            );
                        }
                    }
                }
                assert_eq!(md.statistics().neighbor_builds, 1);
                assert_eq!(md.statistics().force_evaluations, 13);
            }
        }
    }
}

#[test]
fn angular_masks_overlap_after_reusing_a_partial_packet() {
    // At the center, O has eight radial neighbors of its own species.
    // Two angular Si lanes initially fit in the five radial-only slots.
    // An intervening Y group has no angular contribution. It must leave
    // the stored Si derivative intact. Five O enter the angular range
    // during reuse, so the two angular masks eventually conflict.
    let (model, _) = config("angular");
    let cell = rusty_md::Cell::new([[20., 0., 0.], [2., 20., 0.], [-1., 0.2, 21.]]).unwrap();
    let directions = icosahedron();
    let positions = directions
        .iter()
        .enumerate()
        .map(|(i, u)| {
            let r = match i {
                0..=3 => 4.28,
                4..=8 => 4.46 + 0.01 * i as f64,
                9..=10 => 5.1,
                _ => 4.,
            };
            u.map(|x| r * x)
        })
        .collect();
    let mut system = System::new(
        cell,
        [
            "O", "O", "O", "O", "O", "O", "O", "O", "O", "Y", "Y", "Si", "Si",
        ],
        positions,
    )
    .unwrap();
    for (v, u) in system.velocities[4..=8].iter_mut().zip(&directions[4..=8]) {
        *v = u.map(|x| -0.02 * x);
    }
    for backend in backends() {
        check_derivatives(
            &system,
            model.clone().into(),
            backend,
            &[0, 2, 7, 9, 12],
            1e-8,
        );
        for &workers in worker_counts(backend, &[1, 3]) {
            let mut md = Simulation::new(
                system.clone(),
                model.clone(),
                Settings {
                    workers,
                    backend,
                    skin: 0.8,
                    ..Settings::default()
                },
            )
            .unwrap();
            for step in 0..=12 {
                if step != 0 {
                    md.run(1, |frame| assert_fresh(&model, frame)).unwrap();
                }
                #[cfg(feature = "profile")]
                if backend == rusty_md::Backend::Avx512 && (step == 0 || step == 12) {
                    let workers = md.worker_profiles();
                    let joined = workers.iter().map(|w| w.joined_packets).sum::<usize>();
                    let lanes = workers.iter().map(|w| w.angular_lanes).sum::<usize>();
                    // Only the center-to-vertex bonds have angular terms.
                    assert_eq!((joined, lanes), if step == 0 { (1, 10) } else { (0, 20) });
                }
            }
            assert_eq!(md.statistics().neighbor_builds, 1);
            assert_eq!(md.statistics().force_evaluations, 13);
        }
    }
}

#[test]
fn short_species_groups_grow_and_shrink_during_reuse() {
    // At O, Si crosses only the angular cutoff and Y only the radial
    // cutoff. Stagger the events to visit every occupancy from zero
    // through one full Portable packet and a second partial packet.
    // The fourth model element is absent throughout.
    let (model, _) = config("angular");
    let cell = rusty_md::Cell::new([[22., 1., 0.], [2., 22., 0.], [-1., 0.2, 20.]]).unwrap();
    let directions = icosahedron();
    for sign in [-1., 1.] {
        let positions = directions
            .iter()
            .enumerate()
            .map(|(i, u)| {
                let r = if i <= 6 { 4.15 } else { 5.65 };
                let gap = 0.012 * (1.5 + 3. * (i.saturating_sub(1) % 6) as f64);
                u.map(|x| (r + sign * gap) * x)
            })
            .collect();
        let mut start = System::new(
            cell,
            [
                "O", "Si", "Si", "Si", "Si", "Si", "Si", "Y", "Y", "Y", "Y", "Y", "Y",
            ],
            positions,
        )
        .unwrap();
        for (v, u) in start.velocities.iter_mut().zip(&directions) {
            *v = u.map(|x| -sign * 0.012 * x);
        }
        for backend in backends() {
            for &workers in worker_counts(backend, &[1, 3]) {
                let mut sim = Simulation::new(
                    start.clone(),
                    model.clone(),
                    Settings {
                        backend,
                        workers,
                        skin: 0.8,
                        ..Settings::default()
                    },
                )
                .unwrap();
                let mut seen = [0u32; 2];
                for step in 0..=20 {
                    let p = &sim.system().positions;
                    for (bits, (row, r)) in seen.iter_mut().zip([(&p[1..7], 4.15), (&p[7..], 5.65)])
                    {
                        let count = row
                            .iter()
                            .filter(|x| {
                                let norm2: f64 = (0..3).map(|a| (x[a] - p[0][a]).powi(2)).sum();
                                norm2 < r * r
                            })
                            .count();
                        *bits |= 1 << count;
                    }
                    if sign > 0. && workers == 1 && step % 3 == 0 {
                        check_derivatives(
                            sim.system(),
                            model.clone().into(),
                            backend,
                            &[0, 2, 8],
                            1e-8,
                        );
                    }
                    if step == 20 {
                        break;
                    }
                    sim.run(1, |frame| assert_fresh(&model, frame)).unwrap();
                }
                assert_eq!(seen, [(1 << 7) - 1; 2]);
                assert_eq!(sim.statistics().neighbor_builds, 1);
                assert_eq!(sim.statistics().force_evaluations, 21);
            }
        }
    }
}

#[test]
fn short_environments_and_self_images_keep_their_angular_derivatives() {
    // All six extra invariants. Each site has at most two neighbors.
    // Adding inactive periodic images makes the buffered rows longer
    // without changing the model or any of the physical contributions.
    let (model, _) = config("angular");
    let compare = |s: System| {
        let atoms: Vec<_> = (0..s.positions.len()).collect();
        for backend in backends() {
            for skin in [0., 12.] {
                let sim = Simulation::new(
                    s.clone(),
                    model.clone(),
                    Settings {
                        backend,
                        skin,
                        ..Settings::default()
                    },
                )
                .unwrap();
                let count = sim.statistics().buffered_entries;
                if skin == 0. {
                    assert!(count <= 2 * atoms.len());
                    #[cfg(feature = "profile")]
                    if backend == rusty_md::Backend::Portable {
                        let w = &sim.worker_profiles()[0];
                        assert_eq!(w.direct_centers, atoms.len());
                        assert_eq!(w.radial_slots, w.radial_lanes);
                        assert_eq!(w.angular_slots, w.angular_lanes);
                    }
                } else {
                    assert!(count > 2 * atoms.len());
                }
                assert_fresh(
                    &model,
                    rusty_md::Frame {
                        sample: sim.sample().unwrap(),
                        system: sim.system(),
                        forces: sim.forces(),
                    },
                );
            }
            check_derivatives(&s, model.clone().into(), backend, &atoms, 1e-8);
        }
    };
    let cell = rusty_md::Cell::new([[14., 1., 0.], [2., 15., 0.], [-1., 0.2, 14.]]).unwrap();
    // Parallel, bent, antiparallel, nearly straight, and an edge in
    // just the radial projection. The longer collinear bond keeps
    // the two neighbors distinct when pointing the same way.
    let u = [0.6, 1.8, -0.6];
    for (symbol, ratio, offset) in [
        ("Si", 2., 0.),
        ("C", 1., 2.2),
        ("Y", -1., 0.),
        ("Y", -1., 1e-9),
        ("Si", -1., -1e-6),
        ("Si", 2.5, 0.2),
    ] {
        let mut v = u.map(|x| ratio * x);
        v[0] += offset;
        for bonds in [[u, v], [v, u]] {
            let [a, b] = bonds;
            compare(System::new(cell, ["O", symbol, symbol], vec![[0.; 3], a, b]).unwrap());
        }
    }
    let wire = rusty_md::Cell::new([[3., 1., -1.], [2., 16., 0.], [-1., 0.2, 16.]]).unwrap();
    compare(System::new(wire, ["Y"], vec![[0.25, 0., 0.]]).unwrap());
}

#[test]
fn eight_equivalent_environments_share_one_force_owner() {
    let (model, _) = config("angular");
    let cell = rusty_md::Cell::new([[20., 0., 0.], [1., 19., 0.], [-1., 0.5, 17.]]).unwrap();
    // Each corner sees its three adjacent corners and the same Y.
    // Break the symmetry so no component of the net force cancels.
    let mut p = vec![[0.08, -0.047, 0.01]];
    p.extend((0..8).map(|i| std::array::from_fn(|j| if i & (1 << j) == 0 { -2.24 } else { 2.24 })));
    let mut system = System::new(cell, ["Y", "O", "O", "O", "O", "O", "O", "O", "O"], p).unwrap();
    system.thermalize(30., 773).unwrap();
    for backend in backends() {
        check_derivatives(&system, model.clone().into(), backend, &[0, 1, 4, 8], 1e-8);
        let mut sim = Simulation::new(
            system.clone(),
            model.clone(),
            Settings {
                backend,
                ..Settings::default()
            },
        )
        .unwrap();
        assert_eq!(sim.statistics().buffered_entries, 40);
        for &f in &sim.forces()[0] {
            assert_ne!(f, 0.);
        }
        sim.run(10, |frame| assert_fresh(&model, frame)).unwrap();
    }
}

#[test]
fn masked_batches_respect_species_and_do_not_repeat_zbl() {
    // All eight sites within each cube interact, including the switched
    // repulsion along its sides. The first cube has one nearly full packet
    // per site. In the second the same seven bonds can span two packets.
    let (model, _) = config("angular");
    let cell = rusty_md::Cell::new([[24., 0., 0.], [1., 15., 0.], [-1., 0.5, 14.]]).unwrap();
    let positions = (0..16)
        .map(|i| {
            let x = if i < 8 { 0. } else { 12. };
            [
                x + 1.49 * (i & 1) as f64,
                1.32 * ((i >> 1) & 1) as f64,
                1.62 * ((i >> 2) & 1) as f64,
            ]
        })
        .collect::<Vec<_>>();
    for oxygens in 0..=8 {
        let mut names = ["O"; 16];
        names[8 + oxygens..].fill("Y");
        let mut system = System::new(cell, names, positions.clone()).unwrap();
        system.thermalize(160., 73).unwrap();
        for backend in backends() {
            let mut md = Simulation::new(
                system.clone(),
                model.clone(),
                Settings {
                    backend,
                    dt: 0.01,
                    ..Settings::default()
                },
            )
            .unwrap();
            assert_eq!(md.statistics().buffered_entries, 16 * 7);
            #[cfg(feature = "profile")]
            if backend == rusty_md::Backend::Avx512 {
                let minority = oxygens.min(8 - oxygens);
                let grouped = if (1..=3).contains(&minority) {
                    8 - minority
                } else {
                    0
                };
                let w = &md.worker_profiles()[0];
                assert_eq!(w.grouped_centers, grouped);
                assert_eq!(w.radial_lanes, 16 * 7);
                assert_eq!(w.angular_lanes, 16 * 7);
            }
            md.run(6, |frame| assert_fresh(&model, frame)).unwrap();
            assert_eq!(md.statistics().neighbor_builds, 1);
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_thermostats_resume_inside_a_queued_nep_segment() -> rusty_md::Result<()> {
    use rusty_md::{Cell, Ensemble, KB, Sampling, SimulationSpec};
    let Some(backend) = required_cuda() else {
        return Ok(());
    };
    // At step five all 136 other atoms enter each row. This exceeds
    // both initial buffers in the middle of an eight-step graph. Keep
    // the bath weak enough for the compression to occur with either
    // thermostat. The transverse offsets rule out coincident atoms.
    const N: usize = 137;
    let cell = Cell::orthorhombic([65536., 16., 16.])?;
    let positions = (0..N)
        .map(|k| [4. * k as f64, (k % 13) as f64 / 16., (k / 13) as f64 / 16.])
        .collect();
    let mut system = System::new(cell, ["C"; N], positions)?;
    for (p, v) in system.positions.iter().zip(&mut system.velocities) {
        v[0] = (272. - p[0]) / 5.;
    }
    let temperature = system.kinetic_energy() / (1.5 * N as f64 * KB);
    let tau = 1e6;
    let mut spec = SimulationSpec::new(system, minimal(false));
    spec.skin = 0.;
    spec.dt = 1.;
    for bath in [
        Ensemble::Nve,
        Ensemble::NoseHoover { temperature, tau },
        Ensemble::Svr {
            temperature,
            tau,
            seed: 812,
        },
    ] {
        spec.ensemble = bath;
        let start = || spec.clone().start(backend, 1, Sampling::Full(67));
        let mut serial = start()?;
        assert_eq!(serial.try_statistics()?.buffered_entries, 0);
        let mut samples = Vec::new();
        for step in 1..=134 {
            serial.advance(1)?;
            if step == 5 {
                assert_eq!(serial.try_statistics()?.buffered_entries, N * (N - 1));
            }
            samples.extend(serial.try_sample()?);
        }
        assert_eq!(samples.len(), 2);
        let mut batch = start()?;
        batch.advance(134)?;
        let mut queued = start()?;
        let mut actual = Vec::new();
        queued.run_samples(134, |s| actual.push(s))?;
        assert_eq!(actual, samples);
        for md in [&batch, &queued] {
            assert_eq!(md.step(), 134);
            assert_eq!(md.try_system()?, serial.try_system()?);
            assert_eq!(md.try_sample()?, serial.try_sample()?);
            assert_eq!(md.try_forces()?, serial.try_forces()?);
            same_work(md.try_statistics()?, serial.try_statistics()?);
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_nep_collision_stops_after_the_last_completed_step() -> rusty_md::Result<()> {
    let Some(backend) = required_cuda() else {
        return Ok(());
    };
    // The overlap at step 72 interrupts a graph after the first callback.
    // Try periods on both sides of the graph reuse threshold.
    let mut system = System::new(
        rusty_md::Cell::orthorhombic([256.; 3])?,
        ["C"; 2],
        vec![[0.; 3], [72., 0., 0.]],
    )?;
    system.velocities[1][0] = -1.;
    let mut spec = rusty_md::SimulationSpec::new(system, minimal(false));
    spec.dt = 1.;
    for period in [37, 67] {
        let mut run = spec
            .clone()
            .start(backend, 1, rusty_md::Sampling::Full(period))?;
        let mut observed = Vec::new();
        let error = run
            .run_samples(134, |sample| observed.push(sample.step))
            .unwrap_err();
        assert!(error.to_string().contains("overlap"), "{error}");
        assert_eq!(observed, [period]);
        assert_eq!(run.step(), 71);
        assert_eq!(run.try_sample()?, None);
        assert!(run.advance(1).is_err());
    }
    Ok(())
}

#[test]
fn aggregate_workspace_grows_inside_a_replayed_run() -> rusty_md::Result<()> {
    // At setup the largest row has 70 edges, but 52 rows are empty.
    // At step 8 every row needs 122 edges. The largest row still fits
    // its original 128 slots while the total channel storage must grow.
    const N: usize = 123;
    let cell = rusty_md::Cell::orthorhombic([4096., 16., 16.])?;
    let xyz = (0..N)
        .map(|k| {
            let x = if k < 71 { 1024. } else { 16. * k as f64 };
            [x, (k % 13) as f64 / 16., (k / 13) as f64 / 16.]
        })
        .collect();
    let mut system = System::new(cell, ["C"; N], xyz)?;
    for (p, v) in system.positions.iter().zip(&mut system.velocities) {
        v[0] = (1024. - p[0]) / 8.;
    }
    let mut spec = rusty_md::SimulationSpec::new(system, minimal(false));
    spec.skin = 0.;
    spec.dt = 1.;
    for backend in backends() {
        let start = || spec.clone().start(backend, 1, rusty_md::Sampling::Full(4));
        let mut batch = start()?;
        let mut split = start()?;
        batch.advance(16)?;
        split.advance(8)?;
        let dense = split.try_statistics()?;
        assert_eq!(dense.buffered_entries, N * (N - 1));
        assert_eq!(split.try_sample()?.unwrap().potential, Some(0.));
        split.advance(8)?;
        assert_eq!(batch.try_system()?, split.try_system()?);
        assert_eq!(batch.try_sample()?, split.try_sample()?);
        assert!(batch.try_forces()?.iter().all(|&f| f == [0.; 3]));
        for (k, p) in batch.try_system()?.positions.iter().enumerate() {
            assert_eq!(
                p[0],
                if k < 71 {
                    1024.
                } else {
                    2048. - 16. * k as f64
                }
            );
        }
        let stats = batch.try_statistics()?;
        assert_eq!(stats.buffered_entries, 71 * 70);
        assert_eq!(stats.force_evaluations, 17);
        assert_eq!(stats.virial_evaluations, 5);
        assert_eq!(batch.step(), 16);
    }
    Ok(())
}

#[test]
fn short_and_dense_rows_alternate_in_the_same_trajectory() -> rusty_md::Result<()> {
    // Twenty-three dimers pass through a compact cluster at step four.
    // The short rows leave a partial group of eight and the cluster needs
    // two aligned spans per atom. Test both directions without restarting.
    const N: usize = 46;
    let positions = (0..N)
        .map(|k| {
            let pair = k / 2;
            [
                4. * pair as f64,
                (pair % 5) as f64 * 0.1,
                (pair / 5) as f64 * 0.1 + (k % 2) as f64,
            ]
        })
        .collect();
    let mut system = System::new(
        rusty_md::Cell::orthorhombic([128., 16., 16.])?,
        ["C"; N],
        positions,
    )?;
    system.masses.fill(1e8);
    for (p, v) in system.positions.iter().zip(&mut system.velocities) {
        v[0] = (48. - p[0]) / 4.;
    }
    let fit: Nep4 = concat!(
        "nep4 1 C\ncutoff 2 1.5 0 0\nn_max 0 0\nbasis_size 0 0\n",
        "l_max 1 0 0\nANN 1 0\n0.01 0.001 0 1 0 1 1 1 1"
    )
    .parse()?;
    for backend in backends() {
        let start = || {
            Simulation::new(
                system.clone(),
                fit.clone(),
                Settings {
                    backend,
                    dt: 1.,
                    skin: 0.,
                    sampling: rusty_md::Sampling::Full(1),
                    ..Settings::default()
                },
            )
        };
        let mut batch = start()?;
        let mut observed = start()?;
        assert_eq!(observed.statistics().buffered_entries, N);
        batch.advance(8)?;
        for phase in 0..2 {
            observed.run(4, |frame| assert_fresh(&fit, frame))?;
            let count = if phase == 0 { N * (N - 1) } else { N };
            assert_eq!(observed.statistics().buffered_entries, count);
            assert!(observed.forces().iter().flatten().any(|f| f.abs() > 1e-5));
        }
        assert_eq!(batch.try_system()?, observed.try_system()?);
        assert_eq!(batch.try_sample()?, observed.try_sample()?);
        assert_eq!(batch.try_forces()?, observed.try_forces()?);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn unbuffered_nep_edits_cross_the_slab_threshold() -> rusty_md::Result<()> {
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    // At 768 atoms the last word fills and the periodic mask is enabled.
    // Test separations one ulp below, at and one ulp above the cutoff
    // across a periodic face. The list includes the exact tie.
    let fit: Nep4 = "nep4 1 C\ncutoff 2.5 2 0 0\nn_max 0 0\nbasis_size 0 0\n\
                     l_max 1 0 0\nANN 1 0\n1 1 0 1 0 1 1 1 1"
        .parse()?;
    let cutoff = 2.5_f64;
    let gaps = [cutoff.next_down(), cutoff, cutoff.next_up(), 1.25];
    let mut xyz = Vec::new();
    for i in 0..384 {
        let y = 8. * i as f64;
        xyz.extend([[32., y, 0.], [gaps[i % 4], y, 0.]]);
    }
    let last = xyz.pop().unwrap();
    let mut sim = Simulation::new(
        System::new(
            rusty_md::Cell::orthorhombic([32., 3200., 32.])?,
            vec!["C"; xyz.len()],
            xyz,
        )?,
        fit.clone(),
        Settings {
            backend,
            skin: 0.,
            sampling: rusty_md::Sampling::Full(1),
            ..Settings::default()
        },
    )?;
    let entries = 96 * 3 * 2;
    assert_eq!(sim.try_statistics()?.buffered_entries, entries - 2);
    let id = sim.insert(rusty_md::Atom::new("C", last)?)?;
    assert_eq!(sim.try_statistics()?.buffered_entries, entries);
    let forces = sim.try_forces()?.to_vec();
    assert!(forces.last().unwrap()[0].abs() > 0.);
    sim.delete(id)?;
    assert_eq!(sim.try_statistics()?.buffered_entries, entries - 2);
    sim.insert(rusty_md::Atom::new("C", last)?)?;
    assert_eq!(sim.try_statistics()?.buffered_entries, entries);
    assert_eq!(sim.try_forces()?, forces);
    sim.run(1, |frame| assert_fresh(&fit, frame))?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn intermixed_nep_rows_survive_growth_and_edits() -> rusty_md::Result<()> {
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    // Interleave degrees 0..5 across the four-lane boundary. A large
    // cluster forces the initial 64-slot list to grow. Both tails are
    // partial, and removing one site changes which end owns its molecule.
    let fit: Nep4 = concat!(
        "nep4 1 C\ncutoff 2 0.9 0 0\nn_max 0 0\nbasis_size 0 0\n",
        "l_max 1 0 0\nANN 1 0\n0.01 0.001 0 1 0 1 1 1 1"
    )
    .parse()?;
    let mut xyz = Vec::new();
    for k in 0..85 {
        xyz.push([
            0.2 * (k % 4) as f64,
            0.2 * (k / 4 % 4) as f64,
            0.2 * (k / 16) as f64,
        ]);
    }
    for g in 0..270 {
        for i in 0..=g % 6 {
            xyz.push([4. * (g + 1) as f64, i as f64 * 0.25, 0.]);
        }
    }
    let mut system = System::new(
        rusty_md::Cell::orthorhombic([1100., 12., 12.])?,
        vec!["C"; xyz.len()],
        xyz,
    )?;
    system.masses.fill(1e8);
    let mut kinetic = Simulation::new(
        system.clone(),
        fit.clone(),
        Settings {
            backend,
            skin: 0.1,
            sampling: rusty_md::Sampling::Kinetic(2),
            ..Settings::default()
        },
    )?;
    let mut sim = Simulation::new(
        system,
        fit.clone(),
        Settings {
            backend,
            skin: 0.1,
            sampling: rusty_md::Sampling::Full(1),
            ..Settings::default()
        },
    )?;
    let degrees = 85 * 84 + 45 * 70;
    for entries in [degrees, degrees - 10] {
        if entries != degrees {
            let last = *sim.try_system()?.ids.last().unwrap();
            sim.delete(last)?;
            kinetic.delete(last)?;
        }
        assert_eq!(sim.statistics().buffered_entries, entries);
        assert_eq!(kinetic.statistics().buffered_entries, entries);
        sim.run(2, |f| assert_fresh(&fit, f))?;
        // The combined force gather and kick publishes both force-only
        // and kinetic steps. Full sampling uses the separate launches.
        kinetic.advance(2)?;
        assert_eq!(kinetic.try_system()?, sim.try_system()?);
        assert_eq!(kinetic.try_forces()?, sim.try_forces()?);
        assert_eq!(
            kinetic.try_sample()?.unwrap().kinetic,
            sim.try_sample()?.unwrap().kinetic
        );
    }
    Ok(())
}

#[test]
fn reverse_radial_slots_follow_local_rows_and_periodic_images() -> rusty_md::Result<()> {
    // At cutoff + skin = 7.63 the rows span both 128 and 160 packed
    // slots. Motion crosses the physical 4 and 7 Å cutoffs while the
    // buffered lists stay unchanged, even after removing a middle row.
    // Eight radial channels with nine coefficients each, two angular
    // channels with four, and two hidden neurons. The coefficients are
    // numerical controls so this test always runs without local fits.
    let mut source =
        String::from("nep4 1 C\ncutoff 7 4 0 0\nn_max 7 1\nbasis_size 8 3\nl_max 1 0 0\nANN 2 0\n");
    for k in 0..(2 * (10 + 2) + 1 + 8 * 9 + 2 * 4) {
        source.push_str(&format!("{}e-3 ", (k * 157 + 3) % 211 - 105));
    }
    source.push_str(&"1 ".repeat(10));
    let fit: Nep4 = source.parse()?;
    for (sign, tilt) in [(1., 0.), (-1., 1.25)] {
        let cell = rusty_md::Cell::new([[sign * 6., tilt, 0.], [0., 24., 0.], [0., 0., 24.]])?;
        let points = (0..49)
            .map(|i| [(i % 4) as f64, (i / 4 % 4) as f64, (i / 16) as f64])
            .collect();
        let mut system = System::new(cell, ["C"; 49], points)?;
        system.masses.fill(1e8);
        for (i, v) in system.velocities.iter_mut().enumerate() {
            v[0] = if i % 2 == 0 { 0.00001 } else { -0.00001 };
        }
        for backend in backends() {
            let options = Settings {
                backend,
                skin: 0.63,
                ..Settings::default()
            };
            let mut md = Simulation::new(system.clone(), fit.clone(), options)?;
            for remove in [false, true] {
                if remove {
                    md.delete(25)?;
                }
                let stats = md.try_statistics()?;
                assert!(stats.buffered_entries > 96 * md.try_system()?.ids.len());
                md.run(5, |frame| {
                    let rebuilt =
                        Simulation::new(frame.system.clone(), fit.clone(), options).unwrap();
                    assert_eq!(
                        rebuilt.statistics().buffered_entries,
                        stats.buffered_entries
                    );
                    if matches!(backend, rusty_md::Backend::Cuda(_)) {
                        let sample = rebuilt.sample().unwrap();
                        assert_eq!(frame.sample.potential, sample.potential);
                        assert_eq!(frame.sample.virial, sample.virial);
                        assert_eq!(frame.forces, rebuilt.forces());
                    }
                    assert_fresh(&fit, frame);
                })?;
                assert_eq!(stats.neighbor_builds, md.try_statistics()?.neighbor_builds);
            }
        }
    }
    Ok(())
}

#[test]
fn unequal_wide_bases_match_a_single_bond_in_closed_form() -> rusty_md::Result<()> {
    use std::{f64::consts::PI, fmt::Write};
    // Each channel sees only T_(width-1). Evaluate it and its derivative
    // using cos(k acos(x)), independently of the production recurrence.
    let d: [f64; 3] = [1.5, -1., 0.75];
    let r = d.into_iter().map(|x| x * x).sum::<f64>().sqrt();
    let basis = |width: usize, cutoff: f64| {
        let k = (width - 1) as f64;
        let t = r / cutoff;
        let theta = (2. * (t - 1.).powi(2) - 1.).acos();
        let a = 1. + (PI * t).cos();
        let b = 1. + (k * theta).cos();
        let da = -PI * (PI * t).sin() / cutoff;
        let db = k * (k * theta).sin() / theta.sin() * 4. * (t - 1.) / cutoff;
        (a * b / 4., (da * b + a * db) / 4.)
    };
    let coefficient = |channel: usize, pair: usize| ((1 + channel) * (1 + pair)) as f64 / 64.;
    let cell = rusty_md::Cell::orthorhombic([16.; 3])?;
    for (br, ba) in [
        (1, 32),
        (18, 1),
        (19, 32),
        (24, 25),
        (25, 24),
        (32, 19),
        (31, 30),
        (32, 32),
    ] {
        let (g, dg) = basis(br, 4.5);
        let (h, dh) = basis(ba, 3.5);
        for types in [1, 2] {
            let species = if types == 1 { "C" } else { "C Si" };
            let mut text = format!(
                "nep4 {types} {species}\ncutoff 4.5 3.5 0 0\n\
                 n_max 4 6\nbasis_size {} {}\nl_max 1 0 0\nANN 1 0\n",
                br - 1,
                ba - 1
            );
            // Five radial and seven angular inputs feed one tanh per site.
            for _ in 0..types {
                text.push_str(&"1 ".repeat(12));
                text.push_str("0 1 ");
            }
            text.push_str("0 ");
            for (channels, width) in [(5, br), (7, ba)] {
                for channel in 0..channels {
                    text.push_str(&"0 ".repeat((width - 1) * types * types));
                    for pair in 0..types * types {
                        write!(text, "{} ", coefficient(channel, pair)).unwrap();
                    }
                }
            }
            text.push_str(&"1 ".repeat(12));
            let model: Nep4 = text.parse()?;
            let mut u = 0.;
            let mut du = 0.;
            for pair in if types == 1 { [0, 0] } else { [1, 2] } {
                let radial = (0..5).map(|k| coefficient(k, pair)).sum::<f64>();
                // A single neighbor has sum_m |Y_1m|² = 3/(4π).
                let angular =
                    3. / (4. * PI) * (0..7).map(|k| coefficient(k, pair).powi(2)).sum::<f64>();
                let site = (radial * g + angular * h * h).tanh();
                u += site;
                du += (1. - site * site) * (radial * dg + 2. * angular * h * dh);
            }
            let atoms = if types == 1 { ["C", "C"] } else { ["C", "Si"] };
            let pos = vec![[4.; 3], d.map(|x| 4. + x)];
            let system = System::new(cell, atoms, pos.clone())?;
            for backend in backends() {
                // Buffer many inactive images. On the second evaluation
                // the one-species path can share a pair's radial values.
                let mut md = Simulation::new(
                    system.clone(),
                    model.clone(),
                    Settings {
                        backend,
                        dt: 1e-10,
                        skin: 32.,
                        ..Settings::default()
                    },
                )?;
                for steps in [0, 1] {
                    md.advance(steps)?;
                    assert_eq!(md.try_system()?.positions, pos);
                    assert_eq!(md.try_statistics()?.neighbor_builds, 1);
                    assert!(md.try_statistics()?.buffered_entries > 128);
                    let frame = md.try_sample()?.unwrap();
                    close(frame.potential.unwrap(), u, 1e-8, 1e-10);
                    let forces = md.try_forces()?;
                    for (a, row) in frame.virial.unwrap().iter().enumerate() {
                        let f = du * d[a] / r;
                        close(forces[0][a], f, 1e-9, 1e-10);
                        close(forces[1][a], -f, 1e-9, 1e-10);
                        for (x, y) in row.iter().zip(d) {
                            close(*x, -f * y, 1e-8, 1e-10);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
