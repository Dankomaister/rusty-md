mod common;
use common::*;
use rusty_md::{Cell, Ensemble, KB, Potential, Sampling, Settings, Simulation, System};

#[test]
fn unchanged_segments_are_bitwise_continuous() {
    for law in laws() {
        for ensemble in ensembles() {
            for backend in backends() {
                let setup = |sampling| {
                    Simulation::new(
                        argon(),
                        law.clone(),
                        Settings {
                            backend,
                            ensemble,
                            skin: 0.15,
                            workers: common::workers_for(backend, 3),
                            sampling,
                            ..Settings::default()
                        },
                    )
                    .unwrap()
                };
                let mut whole = setup(Sampling::Full(7));
                let mut split = setup(Sampling::Full(7));
                let mut all = Vec::new();
                let mut parts = Vec::new();
                whole
                    .run(98, |frame| {
                        let s = frame.sample;
                        close(s.kinetic, frame.system.kinetic_energy(), 1e-14, 1e-13);
                        close(s.temperature, s.kinetic / (72. * KB), 1e-12, 1e-14);
                        all.push(s);
                    })
                    .unwrap();
                for n in [0, 1, 6, 0, 9, 47, 18, 17] {
                    split.run(n, |f| parts.push(f.sample)).unwrap();
                }
                assert_eq!(all, parts);
                assert_eq!(all.len(), 14);
                assert_eq!(whole.system(), split.system());
                assert_eq!(whole.forces(), split.forces());
                let stats = whole.statistics();
                same_work(stats, split.statistics());
                assert_eq!(stats.force_evaluations, 99);
                assert_eq!(stats.energy_evaluations, 15);
                assert_eq!(stats.virial_evaluations, 15);
                assert!(stats.neighbor_builds > 1);
                for sampling in [Sampling::None, Sampling::Kinetic(2), Sampling::Energy(11)] {
                    let mut sim = setup(sampling);
                    sim.advance(98).unwrap();
                    assert_eq!(sim.system(), whole.system());
                    assert_eq!(
                        sim.statistics().energy_evaluations,
                        if sampling == Sampling::Energy(11) {
                            9
                        } else {
                            0
                        }
                    );
                    assert_eq!(sim.statistics().virial_evaluations, 0);
                    assert_eq!(sim.sample().is_some(), sampling == Sampling::Kinetic(2));
                }
            }
        }
    }
}

#[test]
fn worker_and_backend_equivalence() {
    for law in laws() {
        for ensemble in ensembles() {
            let simulate = |settings| {
                let mut sim = Simulation::new(argon(), law.clone(), settings).unwrap();
                sim.advance(68).unwrap();
                sim
            };
            let baseline = simulate(Settings {
                ensemble,
                ..Settings::default()
            });
            for backend in backends() {
                for &workers in common::worker_counts(backend, &[1, 2, 5]) {
                    let sim = simulate(Settings {
                        ensemble,
                        backend,
                        workers,
                        ..Settings::default()
                    });
                    for (&x, &y) in sim
                        .system()
                        .positions
                        .iter()
                        .chain(&sim.system().velocities)
                        .flatten()
                        .zip(
                            baseline
                                .system()
                                .positions
                                .iter()
                                .chain(&baseline.system().velocities)
                                .flatten(),
                        )
                    {
                        close(x, y, 1e-12, 1e-12);
                    }
                }
            }
        }
    }
}

#[test]
fn half_skin_threshold_and_unwrapped_motion() {
    let mut system = System::new(
        Cell::orthorhombic([40.; 3]).unwrap(),
        ["Ar"],
        vec![[39.875, 0., 0.]],
    )
    .unwrap();
    system.velocities[0][0] = 0.125;
    let mut sim = Simulation::new(
        system,
        laws()[0].clone(),
        Settings {
            skin: 0.5,
            backend: common::required_cuda().unwrap_or(rusty_md::Backend::Portable),
            ..Settings::default()
        },
    )
    .unwrap();
    sim.advance(1).unwrap();
    sim.advance(1).unwrap();
    assert_eq!(sim.statistics().neighbor_builds, 1);
    sim.advance(1).unwrap();
    assert_eq!(sim.statistics().neighbor_builds, 2);
    assert_eq!(sim.system().positions[0][0], 40.25);
}

#[test]
fn every_step_rebuild_and_buffered_trajectory_match() {
    for backend in backends() {
        let run = |skin| {
            let mut s = argon();
            for v in &mut s.velocities {
                v[0] += 0.009;
            }
            let mut sim = Simulation::new(
                s,
                laws()[1].clone(),
                Settings {
                    backend,
                    skin,
                    ..Settings::default()
                },
            )
            .unwrap();
            sim.advance(160).unwrap();
            sim
        };
        let brute = run(0.);
        let buffered = run(1.);
        assert_eq!(brute.statistics().neighbor_builds, 161);
        assert!(buffered.statistics().neighbor_builds < 8);
        for (&p, &q) in brute
            .system()
            .positions
            .iter()
            .flatten()
            .zip(buffered.system().positions.iter().flatten())
        {
            close(p, q, 2e-12, 1e-13);
        }
    }
}

#[test]
fn bounded_energy_without_cutoff_crossings() {
    for law in laws() {
        for backend in backends() {
            for ensemble in [
                Ensemble::Nve,
                Ensemble::NoseHoover {
                    temperature: 9.,
                    tau: 50.,
                },
            ] {
                let mut s = System::new(
                    Cell::orthorhombic([40.; 3]).unwrap(),
                    ["Ar"; 2],
                    vec![[0.; 3], [3.6, 0., 0.]],
                )
                .unwrap();
                s.thermalize(10., 85).unwrap();
                let mut sim = Simulation::new(
                    s,
                    law.clone(),
                    Settings {
                        backend,
                        dt: 0.5,
                        ensemble,
                        ..Settings::default()
                    },
                )
                .unwrap();
                let extended =
                    |s: rusty_md::Sample| s.total_energy().unwrap() + s.bath_energy.unwrap_or(0.);
                let e0 = extended(sim.sample().unwrap());
                let mut max_error = 0f64;
                sim.run(20000, |frame| {
                    max_error = max_error.max((extended(frame.sample) - e0).abs())
                })
                .unwrap();
                assert!(max_error < 2e-7, "{law:?}, {ensemble:?} error {max_error}");
            }
        }
    }
}

#[test]
fn canonical_kinetic_statistics() {
    // Bulk Ar. Test the first two moments of the 3N-dimensional canonical
    // kinetic energy distribution using a fixed burn-in and sampling stride.
    let mut s = argon();
    s.thermalize(60., 159).unwrap();
    let dof = 3. * s.masses.len() as f64;
    let target = 35.;
    let expected_sd = target * (2. / dof).sqrt();
    for ensemble in [
        Ensemble::NoseHoover {
            temperature: target,
            tau: 10.,
        },
        Ensemble::NoseHoover {
            temperature: target,
            tau: 40.,
        },
        Ensemble::NoseHoover {
            temperature: target,
            tau: 100.,
        },
        Ensemble::Svr {
            temperature: target,
            tau: 40.,
            seed: 812,
        },
    ] {
        for backend in backends() {
            for &workers in common::worker_counts(backend, &[1, 3]) {
                let mut sim = Simulation::new(
                    s.clone(),
                    laws()[0].clone(),
                    Settings {
                        dt: 2.,
                        backend,
                        workers,
                        ensemble,
                        sampling: Sampling::Kinetic(20),
                        ..Settings::default()
                    },
                )
                .unwrap();
                sim.advance(10_000).unwrap();
                let mut sum = 0.;
                let mut sum2 = 0.;
                let mut n = 0.;
                sim.run(100_000, |f| {
                    let t = f.sample.temperature;
                    sum += t;
                    sum2 += t * t;
                    n += 1.;
                })
                .unwrap();
                let mean = sum / n;
                let sd = (sum2 / n - mean.powi(2)).sqrt();
                eprintln!(
                    "{backend:?} {workers} {ensemble:?}, <T>={mean}, sd(T)={sd}, expected {target} ± {expected_sd}"
                );
                assert!((mean - target).abs() < 0.5);
                assert!((sd / expected_sd - 1.).abs() < 0.15);
            }
        }
    }
}

#[test]
fn reject_invalid_setups_and_overlaps() {
    let defaults = Settings {
        backend: common::required_cuda().unwrap_or(rusty_md::Backend::Portable),
        ..Default::default()
    };
    for settings in [
        Settings { dt: 0., ..defaults },
        Settings {
            skin: f64::NAN,
            ..defaults
        },
        Settings {
            workers: 0,
            ..defaults
        },
        Settings {
            sampling: Sampling::Full(0),
            ..defaults
        },
        Settings {
            ensemble: Ensemble::NoseHoover {
                temperature: 300.,
                tau: 1e-8,
            },
            ..defaults
        },
        Settings {
            ensemble: Ensemble::Svr {
                temperature: 0.,
                tau: 1.,
                seed: 0,
            },
            ..defaults
        },
    ] {
        assert!(Simulation::new(argon(), laws()[0].clone(), settings).is_err());
    }
    for law in [
        Potential::LennardJones {
            epsilon: 1e307,
            sigma: 3.4,
            cutoff: 2.,
        },
        Potential::Morse {
            depth: 1e307,
            alpha: 12.,
            equilibrium: 1.,
            cutoff: 2.,
        },
        // The intermediate 2 D α rounds to zero although the final
        // derivative at 1 Å would have magnitude about 0.00545 eV/Å.
        Potential::Morse {
            depth: 1e-200,
            alpha: 1e-150,
            equilibrium: 4e152,
            cutoff: 2.,
        },
    ] {
        assert!(Simulation::new(argon(), law, defaults).is_err());
    }
    let mut s = argon();
    s.positions[0] = s.positions[1];
    for law in laws() {
        assert!(Simulation::new(s.clone(), law, defaults).is_err());
    }
    assert!(
        Simulation::new(
            argon(),
            Potential::LennardJones {
                epsilon: 1.,
                sigma: -1.,
                cutoff: 5.
            },
            defaults
        )
        .is_err()
    );
}

#[test]
fn chain_follows_independent_ideal_gas_ode() {
    // Independent RK4 reference in dimensionless time t/tau. Isolate the
    // thermostat by placing separated atoms outside each other's cutoff.
    // State is T/T0 followed by the four scaled friction rates tau*zeta.
    const N: usize = 6;
    const DF: f64 = (3 * N) as f64;
    let derivative = |[t, a, b, c, d]: [f64; 5]| {
        [
            -2. * a * t,
            t - 1. - a * b,
            DF * a * a - 1. - b * c,
            b * b - 1. - c * d,
            c * c - 1.,
        ]
    };
    let add =
        |y: [f64; 5], k: [f64; 5], h: f64| -> [f64; 5] { std::array::from_fn(|i| y[i] + k[i] * h) };
    let mut system = System::new(
        Cell::orthorhombic([150.; 3]).unwrap(),
        ["Ar"; N],
        (0..N).map(|i| [20. * i as f64, 0., 0.]).collect(),
    )
    .unwrap();
    system.thermalize(65., 411).unwrap();
    let target = 100.;
    let tau = 80.;
    let mut reference = [0.; 5];
    reference[0] = 2. * system.kinetic_energy() / (DF * rusty_md::KB * target);
    let mut temperatures = Vec::new();
    let h = 1. / (32. * tau);
    for _ in 0..160 {
        for _ in 0..32 {
            let k1 = derivative(reference);
            let k2 = derivative(add(reference, k1, h / 2.));
            let k3 = derivative(add(reference, k2, h / 2.));
            let k4 = derivative(add(reference, k3, h));
            reference = add(
                reference,
                std::array::from_fn(|i| k1[i] + 2. * (k2[i] + k3[i]) + k4[i]),
                h / 6.,
            );
        }
        temperatures.push(target * reference[0]);
    }
    for backend in backends() {
        let mut sim = Simulation::new(
            system.clone(),
            laws()[1].clone(),
            Settings {
                ensemble: Ensemble::NoseHoover {
                    temperature: target,
                    tau,
                },
                backend,
                workers: common::workers_for(backend, 3),
                sampling: Sampling::Kinetic(1),
                ..Settings::default()
            },
        )
        .unwrap();
        let mut max_error = 0f64;
        sim.run(160, |f| {
            let t = temperatures[(f.sample.step - 1) as usize];
            max_error = max_error.max((f.sample.temperature - t).abs());
        })
        .unwrap();
        eprintln!("ideal gas {backend:?} maximum temperature error {max_error:.6e} K");
        assert!(max_error < 2e-5);
    }
}

#[test]
fn numerical_failures_and_counter_overflow_are_reported() {
    let mut system = System::new(
        Cell::orthorhombic([40.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[0.; 3], [10., 0., 0.]],
    )
    .unwrap();
    // SVR cannot choose a direction from an all-zero initial velocity.
    for backend in backends() {
        let options = Settings {
            backend,
            ensemble: ensembles()[2],
            ..Settings::default()
        };
        assert!(Simulation::new(system.clone(), laws()[0].clone(), options).is_err());
    }
    system.velocities[1][0] = -10.;
    for backend in backends() {
        for sampling in [Sampling::None, Sampling::Full(1)] {
            let mut sim = Simulation::new(
                system.clone(),
                laws()[0].clone(),
                Settings {
                    backend,
                    sampling,
                    ..Settings::default()
                },
            )
            .unwrap();
            assert!(sim.advance(u64::MAX).is_err());
            assert_eq!(sim.step(), 0);
            sim.advance(0).unwrap();
            // The initially noninteracting pair now overlaps exactly.
            assert!(sim.advance(1).is_err());
            assert!(sim.sample().is_none());
            assert!(sim.advance(0).is_err());
        }
    }
    let small = f64::from_bits(1);
    assert!(system.thermalize(small, 88).is_err());
    for backend in backends() {
        let spec = rusty_md::SimulationSpec::new(system.clone(), laws()[0].clone());
        let initial = rusty_md::Initialization {
            repeats: None,
            thermal: Some((small, 88)),
        };
        assert!(
            spec.start_with(backend, 1, Sampling::None, initial)
                .is_err()
        );
        let options = Settings {
            backend,
            ensemble: Ensemble::NoseHoover {
                temperature: 1e90,
                tau: 1e115,
            },
            ..Settings::default()
        };
        assert!(Simulation::new(system.clone(), laws()[0].clone(), options).is_err());
    }
}

#[test]
fn nonfinite_drift_is_detected_before_rebuild_in_every_lane() {
    // All atoms are outside one another's cutoff. A single squared
    // displacement overflows in one vector lane or in the scalar tail.
    let gas = System::new(
        Cell::orthorhombic([160., 16., 16.]).unwrap(),
        ["Ar"; 15],
        (0..15).map(|k| [10. * k as f64, 0., 0.]).collect(),
    )
    .unwrap();
    for backend in backends() {
        for moving in 0..15 {
            let mut s = gas.clone();
            s.velocities[moving][moving % 3] = 1.;
            let mut sim = Simulation::new(
                s,
                laws()[0].clone(),
                Settings {
                    backend,
                    dt: 1e200,
                    ..Settings::default()
                },
            )
            .unwrap();
            let error = sim.advance(1).unwrap_err();
            assert!(error.to_string().contains("non-finite displacement"));
            assert_eq!(sim.statistics().neighbor_builds, 1);
            assert_eq!(sim.statistics().force_evaluations, 1);
            assert_eq!(sim.step(), 0);
        }
    }
}

#[test]
fn verlet_lane_order_and_partial_blocks() {
    // Every possible end of an eight-atom block. Distinct masses and
    // nonsymmetric velocities expose shuffles between atoms or axes.
    for backend in backends() {
        for n in 8..=15 {
            let positions = (0..n)
                .map(|i| [4.1 * i as f64, (i % 2) as f64, (i % 3) as f64])
                .collect();
            let mut s = System::new(
                Cell::orthorhombic([128., 30., 30.]).unwrap(),
                vec!["Ar"; n],
                positions,
            )
            .unwrap();
            for (i, m) in s.masses.iter_mut().enumerate() {
                *m = 5. + i as f64;
            }
            s.thermalize(310., 823429).unwrap();
            let dt = 1.125;
            let mut md = Simulation::new(
                s.clone(),
                laws()[0].clone(),
                Settings {
                    dt,
                    backend,
                    ..Settings::default()
                },
            )
            .unwrap();
            let f = md.forces().to_vec();
            md.advance(1).unwrap();
            for (i, old) in f.iter().enumerate() {
                let h = dt / (2. * s.masses[i] * rusty_md::MASS_VELOCITY_TO_EV);
                for (j, &force) in old.iter().enumerate() {
                    let v = s.velocities[i][j] + h * force;
                    close(
                        md.system().positions[i][j],
                        s.positions[i][j] + dt * v,
                        1e-14,
                        1e-15,
                    );
                    close(
                        md.system().velocities[i][j],
                        v + h * md.forces()[i][j],
                        1e-16,
                        1e-14,
                    );
                }
            }
            close(
                md.sample().unwrap().kinetic,
                md.system().kinetic_energy(),
                1e-14,
                1e-14,
            );
        }
        // Exactly 5/8 Å after four steps. At step five the length exceeds
        // the bound while neither component does on its own.
        for i in 0..15 {
            for axis in 0..3 {
                let mut s = System::new(
                    Cell::orthorhombic([256., 30., 30.]).unwrap(),
                    ["Ar"; 15],
                    (0..15).map(|i| [16. * i as f64, 0., 0.]).collect(),
                )
                .unwrap();
                s.velocities[i][axis] = 0.09375;
                s.velocities[i][(axis + 1) % 3] = 0.125;
                let mut md = Simulation::new(
                    s,
                    laws()[0].clone(),
                    Settings {
                        skin: 1.25,
                        backend,
                        ..Settings::default()
                    },
                )
                .unwrap();
                md.advance(4).unwrap();
                assert_eq!(md.statistics().neighbor_builds, 1);
                md.advance(1).unwrap();
                assert_eq!(md.statistics().neighbor_builds, 2);
            }
        }
    }
}

#[test]
fn compression_and_expansion_change_force_participation() {
    // At first the atoms have no neighbors. They move into a thin layer
    // and back out again. Workers returning after being idle must not
    // reuse any obsolete row ranges, forces or packed image IDs.
    let cell = Cell::orthorhombic([300., 6., 6.]).unwrap();
    let positions = (0..48)
        .map(|k| {
            [
                30. + 5. * f64::from(k),
                0.75 * f64::from(k % 8),
                f64::from(k / 8),
            ]
        })
        .collect();
    let mut system = System::new(cell, ["Ar"; 48], positions).unwrap();
    for (p, v) in system.positions.iter().zip(&mut system.velocities) {
        v[0] = (149. - p[0]) / 12_000.;
    }
    let law = Potential::LennardJones {
        epsilon: 1e-5,
        sigma: 0.4,
        cutoff: 3.4,
    };
    for backend in backends() {
        let options = Settings {
            backend,
            workers: common::workers_for(backend, 8),
            sampling: Sampling::Full(100),
            ..Settings::default()
        };
        let mut sim = Simulation::new(system.clone(), law.clone(), options).unwrap();
        let initial = sim.statistics();
        assert_eq!(initial.buffered_entries, 0);
        let mut max_workers = 0;
        for _ in 0..240 {
            sim.advance(100).unwrap();
            max_workers = max_workers.max(sim.statistics().active_workers);
            let fresh = Simulation::new(
                sim.system().clone(),
                law.clone(),
                Settings {
                    skin: 0.,
                    ..Settings::default()
                },
            )
            .unwrap();
            close(
                sim.sample().unwrap().potential.unwrap(),
                fresh.sample().unwrap().potential.unwrap(),
                2e-13,
                1e-10,
            );
            for (&a, &b) in sim
                .forces()
                .iter()
                .flatten()
                .zip(fresh.forces().iter().flatten())
            {
                close(a, b, 2e-13, 1e-10);
            }
        }
        let end = sim.statistics();
        if matches!(backend, rusty_md::Backend::Cuda(_)) {
            for active in [initial.active_workers, max_workers, end.active_workers] {
                common::assert_active(backend, active);
            }
        } else {
            assert!(max_workers > initial.active_workers && max_workers > end.active_workers);
        }
        let mut whole = Simulation::new(system.clone(), law.clone(), options).unwrap();
        whole.advance(24_000).unwrap();
        assert_eq!(whole.system(), sim.system());
        assert_eq!(whole.sample(), sim.sample());
        same_work(whole.statistics(), sim.statistics());
    }
}

#[test]
fn svr_ideal_gas_kinetic_distribution_and_relaxation() {
    // At equilibrium with 3N = 6, K/(kT) is Gamma(3, 1), with an
    // elementary CDF. For a force-free system the centered conditional
    // mean is multiplied by exp(-dt/tau) at each step.
    const SAMPLES: usize = 131_072;
    const TARGET: f64 = 100.;
    let mut gas = System::new(
        Cell::orthorhombic([40_000.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[5000.; 3], [25_000.; 3]],
    )
    .unwrap();
    gas.thermalize(TARGET, 441).unwrap();
    let thresholds = [0.6_f64, 1.5, 3., 4.5, 6.];
    for backend in backends() {
        let mut sim = Simulation::new(
            gas.clone(),
            laws()[0].clone(),
            Settings {
                dt: 2.5,
                skin: 500.,
                backend,
                workers: common::workers_for(backend, 2),
                sampling: Sampling::Kinetic(1),
                ensemble: Ensemble::Svr {
                    temperature: TARGET,
                    tau: 2.5,
                    seed: 9087,
                },
            },
        )
        .unwrap();
        sim.advance(100).unwrap();
        let mut below = [0usize; 5];
        let mut last = [0.; 4];
        let mut count = 0;
        let mut corr = [0.; 2];
        sim.run(SAMPLES as u64, |f| {
            let x = f.sample.kinetic / (KB * TARGET);
            for (p, t) in below.iter_mut().zip(thresholds) {
                *p += usize::from(x <= t);
            }
            let y = x - 3.;
            if count >= 4 {
                corr[0] += last[(count - 1) % 4] * y;
                corr[1] += last[count % 4] * y;
            }
            last[count % 4] = y;
            count += 1;
        })
        .unwrap();
        assert_eq!(sim.statistics().buffered_entries, 0);
        let mut maximum = 0f64;
        for (c, x) in below.into_iter().zip(thresholds) {
            let expected = 1. - (-x).exp() * (1. + x + 0.5 * x * x);
            maximum = maximum.max((c as f64 / SAMPLES as f64 - expected).abs());
        }
        let rho = corr.map(|c| c / (3. * (SAMPLES - 4) as f64));
        eprintln!("SVR {backend:?} maximum CDF error {maximum:.6}, lag 1/4 {rho:.6?}");
        assert!(maximum < 0.01);
        for (observed, lag) in rho.into_iter().zip([1f64, 4.]) {
            assert!((observed - (-lag).exp()).abs() < 0.025);
        }
    }
}

/// One dimer remains active while others pass through the x face.
/// Long list lifetimes exercise sparse and dense refresh in the same run.
/// Compare at the exact same positions to a newly built, unbuffered list.
#[test]
fn dimers_cross_between_sparse_and_dense_lists() {
    const N: usize = 24;
    let cell = Cell::new([[40., 0., 0.], [-1., 208., 0.], [-2., 2., 124.]]).unwrap();
    let mut p = vec![[0.; 3]; 2 * N];
    for i in 0..N {
        let y = 16. + 30. * (i % 6) as f64;
        let z = 16. + 24. * (i / 6) as f64;
        let gap = if i % 4 == 0 { 14.75 } else { 3.625 };
        p[i] = [if i == 11 { 38.25 } else { 27.25 }, y, z];
        p[2 * N - 1 - i] = [0.25, y + gap, z];
    }
    let mut system = System::new(cell, ["C"; 2 * N], p).unwrap();
    // Keep motion nearly ballistic, with a nonzero force on both endpoints.
    system.masses.fill(1e8);
    system.velocities[..N].fill([0.05, 0., 0.]);
    system.velocities[11][0] = 0.008;
    let [lj, morse] = laws();
    let models = [
        lj,
        morse,
        rusty_md::Nep4::read(common::model("C")).unwrap().into(),
        rusty_md::Nep4::read(common::model("YC")).unwrap().into(),
    ];
    for model in models {
        for backend in backends() {
            let options = Settings {
                backend,
                workers: common::workers_for(backend, 4),
                skin: 3.,
                sampling: Sampling::Full(20),
                ..Settings::default()
            };
            let setup = || Simulation::new(system.clone(), model.clone(), options).unwrap();
            let mut sim = setup();
            let one = sim.statistics().buffered_entries;
            assert!(matches!(one, 1 | 2));
            for step in (20..=520).step_by(20) {
                sim.advance(20).unwrap();
                if step == 260 {
                    assert_eq!(sim.statistics().buffered_entries, 18 * one);
                }
                let fresh = Simulation::new(
                    sim.system().clone(),
                    model.clone(),
                    Settings {
                        skin: 0.,
                        ..Settings::default()
                    },
                )
                .unwrap();
                let a = sim.sample().unwrap();
                let b = fresh.sample().unwrap();
                close(a.potential.unwrap(), b.potential.unwrap(), 2e-11, 1e-12);
                for (u, v) in sim.forces().iter().zip(fresh.forces()) {
                    for k in 0..3 {
                        close(u[k], v[k], 2e-12, 1e-11);
                    }
                }
                for (u, v) in a.virial.unwrap().iter().zip(b.virial.unwrap()) {
                    for k in 0..3 {
                        close(u[k], v[k], 2e-11, 1e-11);
                    }
                }
            }
            assert_eq!(sim.statistics().buffered_entries, one);
            assert!((17..=18).contains(&sim.statistics().neighbor_builds));
            let mut whole = setup();
            whole.advance(520).unwrap();
            assert_eq!(whole.system(), sim.system());
            assert_eq!(whole.forces(), sim.forces());
            assert_eq!(whole.sample(), sim.sample());
            same_work(whole.statistics(), sim.statistics());
        }
    }
}

/// Two skins on the same initial conditions. In one list the sites
/// have no neighbors. In the other, both x images are buffered but
/// always beyond the physical cutoff. This exercises the ordinary
/// kicks and the zero-force case with identical dynamics.
#[test]
fn empty_list_matches_inactive_periodic_neighbors() {
    let [lj, morse] = laws();
    let c = rusty_md::Nep4::read(common::model("C")).unwrap().into();
    let zbl = rusty_md::Nep4::read(common::model("YC")).unwrap().into();
    for n in [7, 8, 11, 25] {
        let cell = Cell::new([[9., 0., 0.], [1., 18. * n as f64, 0.], [2., -3., 32.]]).unwrap();
        let pos = (0..n).map(|i| [8.99, 18. * i as f64, 7.]).collect();
        let mut initial = System::new(cell, vec!["C"; n], pos).unwrap();
        initial.velocities.fill([0.002, 0.001, -0.0003]);
        for law in [&lj, &morse, &c, &zbl] {
            for backend in backends() {
                for ensemble in ensembles() {
                    let create = |skin, sampling| {
                        Simulation::new(
                            initial.clone(),
                            law.clone(),
                            Settings {
                                ensemble,
                                backend,
                                workers: common::workers_for(backend, 3),
                                skin,
                                sampling,
                                ..Settings::default()
                            },
                        )
                        .unwrap()
                    };
                    let mut empty = create(0.0625, Sampling::Full(5));
                    let mut other = create(3.25, Sampling::Full(5));
                    let mut quiet = create(0.0625, Sampling::None);
                    for block in [0, 1, 4, 8, 7, 15, 20, 1, 4] {
                        empty.advance(block).unwrap();
                        other.advance(block).unwrap();
                        assert_eq!(empty.statistics().buffered_entries, 0);
                        assert!(other.statistics().buffered_entries >= n);
                        assert_eq!(empty.system().velocities, other.system().velocities);
                        assert_eq!(empty.system().positions, other.system().positions);
                        assert_eq!(empty.forces(), other.forces());
                        assert!(empty.forces().iter().all(|&f| f == [0.; 3]));
                        if let Some(a) = empty.sample() {
                            let b = other.sample().unwrap();
                            assert_eq!(a.kinetic, b.kinetic);
                            assert_eq!(a.bath_energy, b.bath_energy);
                            assert_eq!(a.virial, Some([[0.; 3]; 3]));
                            assert_eq!(a.virial, b.virial);
                            close(a.potential.unwrap(), b.potential.unwrap(), 5e-13, 5e-14);
                            close(a.kinetic, empty.system().kinetic_energy(), 1e-14, 1e-13);
                        }
                    }
                    quiet.advance(empty.step()).unwrap();
                    assert_eq!(empty.system().velocities, quiet.system().velocities);
                    assert_eq!(empty.system().positions, quiet.system().positions);
                    assert!(empty.statistics().neighbor_builds > 1);
                    assert_eq!(
                        quiet.statistics().neighbor_builds,
                        empty.statistics().neighbor_builds
                    );
                    for sim in [&quiet, &empty, &other] {
                        assert_eq!(sim.statistics().force_evaluations, 61);
                    }
                    assert_eq!(quiet.statistics().energy_evaluations, 0);
                    assert_eq!(empty.statistics().virial_evaluations, 13);
                }
            }
        }
    }
}
