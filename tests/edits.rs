mod common;
use common::{backends, close, ensembles, laws};
use rusty_md::{
    Atom, Cell, Edit, Ensemble, KB, Nep4, Potential, Sampling, Settings, Simulation, System,
};

fn cases() -> [(Potential, [&'static str; 3], f64); 4] {
    let [lj, morse] = laws();
    [
        (lj, ["Ar", "Kr", "Ne"], 3.9),
        (morse, ["Ar", "Kr", "Ne"], 3.9),
        (
            Nep4::read(common::model("FeCH")).unwrap().into(),
            ["C", "Fe", "H"],
            2.4,
        ),
        (
            Nep4::read("tests/fixtures/angular/nep.txt").unwrap().into(),
            ["C", "Y", "Si"],
            2.1,
        ),
    ]
}

fn initial(symbol: &str) -> System {
    let mut system = System::new(
        Cell::new([[24., 0., 0.], [1., 25., 0.], [-1., 0., 27.]]).unwrap(),
        [symbol],
        vec![[24., 0., 0.]],
    )
    .unwrap();
    system.ids[0] = 900;
    system.velocities[0] = [0.002, 0.001, -0.003];
    system
}

fn fresh(md: &Simulation, law: &Potential) -> Simulation {
    let clean = Simulation::new(
        md.system().clone(),
        law.clone(),
        Settings {
            ensemble: Ensemble::Nve,
            sampling: Sampling::Full(1),
            ..md.settings()
        },
    )
    .unwrap();
    let a = md.sample().unwrap();
    let b = clean.sample().unwrap();
    assert_eq!(a.step, md.step());
    assert_eq!(a.time, md.time());
    assert_eq!(a.kinetic, b.kinetic);
    assert_eq!(a.temperature, b.temperature);
    close(a.potential.unwrap(), b.potential.unwrap(), 2e-10, 2e-11);
    for (x, y) in a
        .virial
        .unwrap()
        .into_iter()
        .flatten()
        .zip(b.virial.unwrap().into_iter().flatten())
    {
        close(x, y, 2e-10, 2e-11);
    }
    assert_eq!(md.forces().len(), clean.forces().len());
    for (&x, &y) in md
        .forces()
        .iter()
        .flatten()
        .zip(clean.forces().iter().flatten())
    {
        close(x, y, 2e-10, 2e-11);
    }
    clean
}

#[test]
fn grow_shrink_and_reintroduce_species_across_simd_and_worker_boundaries() {
    for backend in backends() {
        for (law, symbols, spacing) in cases() {
            for ensemble in ensembles() {
                let mut md = Simulation::new(
                    initial(symbols[0]),
                    law.clone(),
                    Settings {
                        backend,
                        workers: common::workers_for(backend, 4),
                        ensemble,
                        dt: 0.01,
                        ..Settings::default()
                    },
                )
                .unwrap();
                let mut high = 900;
                let mut edits = 0;
                for round in 0..2 {
                    for i in 1..=19 {
                        let p = [i % 5, (i / 5) % 2, i / 10].map(|x| x as f64 * spacing);
                        let mut atom = Atom::new(symbols[(i + round) % 3], p).unwrap();
                        atom.velocity = [0.0007, -0.0013, 0.0001];
                        atom.mass += 0.04;
                        let before = md.system().clone();
                        assert_eq!(md.insert(atom).unwrap(), high + 1);
                        high += 1;
                        edits += 1;
                        assert_eq!(md.system().positions[..i], before.positions);
                        assert_eq!(md.system().velocities[..i], before.velocities);
                        assert_eq!(md.system().ids[..i], before.ids);
                        let mut clean = fresh(&md, &law);
                        md.advance(1).unwrap();
                        if ensemble == Ensemble::Nve {
                            clean.advance(1).unwrap();
                            for (&x, &y) in md
                                .system()
                                .positions
                                .iter()
                                .chain(&md.system().velocities)
                                .flatten()
                                .zip(
                                    clean
                                        .system()
                                        .positions
                                        .iter()
                                        .chain(&clean.system().velocities)
                                        .flatten(),
                                )
                            {
                                close(x, y, 1e-12, 1e-12);
                            }
                        }
                    }
                    common::assert_active(backend, md.statistics().active_workers);
                    while md.system().ids.len() > 1 {
                        let mut ids = md.system().ids.clone();
                        let id = ids.remove(ids.len() / 2);
                        md.delete(id).unwrap();
                        assert_eq!(md.system().ids, ids);
                        edits += 1;
                        fresh(&md, &law);
                        md.advance(1).unwrap();
                    }
                    assert_eq!(md.system().ids, [900]);
                    if matches!(backend, rusty_md::Backend::Cuda(_)) {
                        common::assert_active(backend, md.statistics().active_workers);
                    } else {
                        assert_eq!(md.statistics().active_workers, 1);
                    }
                }
                assert_eq!(md.statistics().force_evaluations, 1 + md.step() + edits);
            }
        }
    }
}

#[test]
fn new_species_can_need_more_counters_without_more_neighbor_packets() {
    // Nine Fe neighbors take two eight-lane packets. Replacing one Fe
    // with C leaves the same packet count but now two groups per Fe.
    // The second edit reuses scratch from the original one-species list.
    let positions: Vec<_> = (0..10)
        .map(|i| [i % 3, i / 3 % 2, i / 6].map(|j| 1.4 * j as f64))
        .collect();
    let carbon = Atom::new("C", positions[9]).unwrap();
    let system = System::new(Cell::orthorhombic([24.; 3]).unwrap(), ["Fe"; 10], positions).unwrap();
    let law = Potential::from(Nep4::read(common::model("FeC_set_5")).unwrap());
    for backend in backends() {
        for workers in [1, 4] {
            let mut md = Simulation::new(
                system.clone(),
                law.clone(),
                Settings {
                    backend,
                    workers: common::workers_for(backend, workers),
                    dt: 0.001,
                    ..Settings::default()
                },
            )
            .unwrap();
            md.delete(10).unwrap();
            let before = md.system().clone();
            let forces = md.forces().to_vec();
            let rejected = md.trial(Edit::Insert(carbon.clone()), |_| false).unwrap();
            assert_eq!(rejected, None);
            assert_eq!(md.system(), &before);
            assert_eq!(md.forces(), forces);
            assert_eq!(md.insert(carbon.clone()).unwrap(), 11);
            let mut clean = fresh(&md, &law);
            md.advance(1).unwrap();
            clean.advance(1).unwrap();
            assert_eq!(md.system(), clean.system());
            assert_eq!(md.forces(), clean.forces());
        }
    }
}

#[test]
fn grow_the_entire_zbl_model_then_reintroduce_elements_in_reverse() {
    let model = Nep4::read(common::model("YC")).unwrap();
    cycle_elements(model);
}

#[test]
fn unequal_ranges_follow_trial_rollback_and_changes_in_packed_width() {
    // Cross the eight-species boundary in both the trial and committed
    // evaluator. A short descriptor range leaves ZBL as the outer limit.
    let text = include_str!("fixtures/synthetic/nep/YC/nep.txt").replace(
        "cutoff 7 4",
        "cutoff 1.5 1 4 5 5 2 7 3 6 3.5 4 3 6 5 5 4 6 2 5 3",
    );
    cycle_elements(text.parse().unwrap());
}

fn cycle_elements(model: Nep4) {
    let elements = model.species();
    let count = elements.len();
    let law = Potential::Nep4(model.clone());
    let atom = |i: usize| {
        let p = [i % 5, (i / 5) % 5, i / 25].map(|n| 2.4 * n as f64);
        Atom::new(&elements[i], p).unwrap()
    };
    for backend in backends() {
        let system = System::new(
            Cell::orthorhombic([40.; 3]).unwrap(),
            [&elements[0]],
            vec![[0.; 3]],
        )
        .unwrap();
        let mut md = Simulation::new(
            system,
            law.clone(),
            Settings {
                backend,
                workers: common::workers_for(backend, 5),
                dt: 0.0001,
                ..Settings::default()
            },
        )
        .unwrap();
        let mut next_id = 2;
        for reverse in [false, true] {
            for index in 1..count {
                let i = if reverse { count - index } else { index };
                if !reverse && (matches!(i, 1 | 8) || i.is_multiple_of(10)) {
                    let before = md.forces().to_vec();
                    assert_eq!(md.trial(Edit::Insert(atom(i)), |_| false).unwrap(), None);
                    assert_eq!(before, md.forces());
                }
                assert_eq!(md.insert(atom(i)).unwrap(), next_id);
                next_id += 1;
                if index.is_multiple_of(15) || index == count - 1 {
                    fresh(&md, &law);
                }
                md.advance(1).unwrap();
            }
            while md.system().ids.len() > 1 {
                md.delete(md.system().ids[1]).unwrap();
                let n = md.system().ids.len();
                if n.is_multiple_of(14) || n == 1 {
                    fresh(&md, &law);
                }
                md.advance(1).unwrap();
            }
        }
        let edits = 4 * (count - 1) as u64;
        assert_eq!(md.system().ids, [1]);
        assert_eq!(md.step(), edits);
        assert_eq!(md.statistics().particle_edits, edits);
        assert_eq!(md.statistics().force_evaluations, 1 + 2 * edits);
    }
}

#[test]
fn invalid_and_rejected_trials_leave_the_next_segment_unchanged() {
    for backend in backends() {
        for (law, names, r) in cases() {
            for ensemble in ensembles() {
                let mut system = initial(names[0]);
                system = system.replicate([2, 1, 1]).unwrap();
                system.positions[1] = [24. + r, 0., 0.];
                let build = || {
                    Simulation::new(
                        system.clone(),
                        law.clone(),
                        Settings {
                            backend,
                            workers: common::workers_for(backend, 3),
                            dt: 0.1,
                            skin: 0.01,
                            ensemble,
                            ..Settings::default()
                        },
                    )
                    .unwrap()
                };
                let (mut reference, mut md) = (build(), build());
                reference.advance(7).unwrap();
                md.advance(7).unwrap();
                let stats = md.statistics();
                #[cfg(feature = "profile-workers")]
                let wrapping = md.last_wrapping_time();
                let atom = Atom::new(names[1], [24., r, 0.]).unwrap();
                let mut calls = 0;
                assert_eq!(
                    md.trial(Edit::Insert(atom.clone()), |trial| {
                        calls += 1;
                        assert_eq!(trial.sample.step, 7);
                        assert!(trial.sample.virial.is_some());
                        assert_eq!(trial.system.ids, [900, 901, 902]);
                        assert_eq!(trial.forces.len(), 3);
                        false
                    })
                    .unwrap(),
                    None
                );
                assert_eq!(calls, 1);
                assert_eq!(md.trial(Edit::Delete(901), |_| false).unwrap(), None);
                let mut bad = atom.clone();
                bad.mass = 0.;
                assert!(md.insert(bad).is_err());
                assert!(md.delete(903).is_err());
                let overlap = Atom::new(names[1], md.system().positions[0]).unwrap();
                assert!(md.insert(overlap).is_err());
                let huge = Atom::new(names[2], [1e120, 0., 1.]).unwrap();
                assert!(md.insert(huge).is_err());
                if matches!(law, Potential::Nep4(_)) {
                    assert!(md.insert(Atom::new("Au", [0., r, 0.]).unwrap()).is_err());
                }
                assert_eq!(md.statistics(), stats);
                #[cfg(feature = "profile-workers")]
                {
                    assert_eq!(md.last_wrapping_time(), wrapping);
                    assert!(wrapping <= stats.profile.binning);
                }
                for steps in [0, 1, 2, 17] {
                    md.advance(steps).unwrap();
                    reference.advance(steps).unwrap();
                    assert_eq!(md.system(), reference.system());
                    assert_eq!(md.forces(), reference.forces());
                    assert_eq!(md.sample(), reference.sample());
                    assert_eq!(
                        md.statistics().neighbor_builds,
                        reference.statistics().neighbor_builds
                    );
                }
                assert_eq!(md.trial(Edit::Insert(atom), |_| true).unwrap(), Some(902));
                fresh(&md, &law);
            }
        }
    }
}

#[test]
fn schedules_and_draws_survive_edits_without_extra_observations() {
    let law = laws()[0].clone();
    for backend in backends() {
        for ensemble in ensembles() {
            let build = |sampling| {
                Simulation::new(
                    initial("Ar"),
                    law.clone(),
                    Settings {
                        backend,
                        sampling,
                        dt: 0.25,
                        ensemble,
                        ..Settings::default()
                    },
                )
                .unwrap()
            };
            let mut observed = build(Sampling::Energy(4));
            let mut quiet = build(Sampling::None);
            let mut seen = Vec::new();
            for steps in [3, 1, 3, 2, 6, 1] {
                observed.run(steps, |f| seen.push(f.sample.step)).unwrap();
                quiet.advance(steps).unwrap();
                for md in [&mut observed, &mut quiet] {
                    if md.system().ids.len() == 1 {
                        md.insert(Atom::new("Ar", [3.7, 0., 0.]).unwrap()).unwrap();
                    } else {
                        md.delete(md.system().ids[1]).unwrap();
                    }
                }
                assert_eq!(observed.system(), quiet.system());
                assert_eq!(observed.forces(), quiet.forces());
                assert_eq!(
                    observed.sample().is_some(),
                    observed.step().is_multiple_of(4)
                );
                if let Some(s) = observed.sample() {
                    assert_eq!(
                        s.temperature,
                        s.kinetic / (1.5 * KB * observed.system().ids.len() as f64)
                    );
                    assert_eq!(s.time, 0.25 * s.step as f64);
                    assert!(s.virial.is_none());
                }
            }
            assert_eq!(seen, [4, 8, 12, 16]);
            assert_eq!(quiet.statistics().energy_evaluations, 0);
            assert_eq!(observed.statistics().virial_evaluations, 0);
            assert_eq!(observed.statistics().force_evaluations, 23);
        }
    }
}

#[test]
fn deletion_guards_and_large_id_history() {
    for backend in backends() {
        let mut s = initial("Ar");
        s.ids[0] = i64::MAX - 1;
        let mut md = Simulation::new(
            s,
            laws()[0].clone(),
            Settings {
                backend,
                ensemble: ensembles()[2],
                ..Settings::default()
            },
        )
        .unwrap();
        assert!(md.delete(i64::MAX - 1).is_err());
        let atom = Atom::new("Ar", [4., 0., 0.]).unwrap();
        assert_eq!(md.insert(atom.clone()).unwrap(), i64::MAX);
        assert!(md.delete(i64::MAX - 1).is_err()); // would leave zero kinetic energy for SVR
        md.delete(i64::MAX).unwrap();
        assert_eq!(md.insert(atom).unwrap(), 1);
        let mut xyz = vec![];
        md.system().write_xyz(&mut xyz).unwrap();
        assert_eq!(
            System::parse_xyz(std::str::from_utf8(&xyz).unwrap()).unwrap(),
            *md.system()
        );
    }
}

// Integrate the four chain rates and coordinates independently of the
// engine's split propagator. Preserve them across a change of first inertia.
#[test]
fn chain_follows_edited_ideal_gas_through_first_kick() {
    let (target, tau, dt) = (100., 40., 0.125);
    let advance = |y: &mut [f64; 9], g: f64| {
        let rhs = |[u, a, b, c, d, ..]: [f64; 9]| {
            [
                -2. * a,
                u.exp_m1() - a * b,
                g * a * a - 1. - b * c,
                b * b - 1. - c * d,
                c * c - 1.,
                a,
                b,
                c,
                d,
            ]
        };
        let shift = |x: [f64; 9], k: [f64; 9], h: f64| std::array::from_fn(|i| x[i] + h * k[i]);
        let h = dt / tau / 16.;
        for _ in 0..16 {
            let a = rhs(*y);
            let b = rhs(shift(*y, a, h / 2.));
            let c = rhs(shift(*y, b, h / 2.));
            let d = rhs(shift(*y, c, h));
            *y = shift(
                *y,
                std::array::from_fn(|i| a[i] + 2. * (b[i] + c[i]) + d[i]),
                h / 6.,
            );
        }
    };
    for backend in backends() {
        let mut md = Simulation::new(
            initial("Ar"),
            laws()[0].clone(),
            Settings {
                dt,
                backend,
                ensemble: Ensemble::NoseHoover {
                    temperature: target,
                    tau,
                },
                ..Settings::default()
            },
        )
        .unwrap();
        let mut y = [0.; 9];
        y[0] = (md.sample().unwrap().temperature / target).ln();
        for step in 0..200 {
            match step {
                80 => {
                    md.insert(Atom::new("Ne", [10., 10., 0.]).unwrap()).unwrap();
                    y[0] -= 2f64.ln();
                }
                157 => {
                    md.delete(901).unwrap();
                    y[0] += 2f64.ln();
                }
                _ => {}
            }
            let df = 3. * md.system().ids.len() as f64;
            let bath = (0..4)
                .map(|i| {
                    let weight = if i == 0 { df } else { 1. };
                    weight * (y[5 + i] + 0.5 * y[1 + i] * y[1 + i])
                })
                .sum::<f64>()
                * target
                * KB;
            close(
                md.sample().unwrap().bath_energy.unwrap(),
                bath,
                1e-11,
                1e-10,
            );
            advance(&mut y, df);
            md.advance(1).unwrap();
            close(
                md.sample().unwrap().temperature,
                target * y[0].exp(),
                2e-8,
                1e-11,
            );
        }
    }
}

#[test]
fn unused_cutoff_does_not_enlarge_the_cell_search_until_species_arrives() {
    // At 3 Å a single image suffices. The incoming species can either
    // require multiple images or exceed the bounded search entirely.
    let system = System::new(
        Cell::orthorhombic([8.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[0., 1., 1.], [2., 1., 1.]],
    )
    .unwrap();
    let carbon = Atom::new("C", [4., 1., 1.]).unwrap();
    for radius in [1e6, 10.] {
        let fit:Nep4=format!("nep4 2 Ar C\ncutoff 3 2 {radius} 2 0 0\nn_max 0 0\nbasis_size 0 0\nl_max 1 0 0\nANN 1 0\n1 1 0 1 1 1 0 1 0 1 1 1 1 1 1 1 1 1 1").parse().unwrap();
        for backend in backends() {
            let options = Settings {
                backend,
                skin: 0.,
                ..Settings::default()
            };
            let mut md = Simulation::new(system.clone(), fit.clone(), options).unwrap();
            assert_eq!(md.statistics().buffered_entries, 2);
            let before = md.forces().to_vec();
            if radius > 100. {
                let err = md.insert(carbon.clone()).unwrap_err();
                assert!(err.to_string().contains("range"), "{err}");
                assert_eq!(md.system(), &system);
                assert_eq!(md.forces(), before);
                assert_eq!(md.statistics().particle_edits, 0);
                assert_eq!(
                    md.insert(Atom::new("Ar", [4., 1., 1.]).unwrap()).unwrap(),
                    3
                );
            } else {
                assert_eq!(
                    md.trial(Edit::Insert(carbon.clone()), |_| false).unwrap(),
                    None
                );
                assert_eq!(md.forces(), before);
                assert_eq!(md.insert(carbon.clone()).unwrap(), 3);
                // Ar-Ar gives two entries. Each of the two Ar-C
                // pairs has two images in each direction. The new
                // C center sees six of its own nearest replicas.
                assert_eq!(md.statistics().buffered_entries, 16);
                let mut reference =
                    Simulation::new(md.system().clone(), fit.clone(), options).unwrap();
                assert_eq!(md.forces(), reference.forces());
                reference.advance(1).unwrap();
                md.advance(1).unwrap();
                assert_eq!(md.system(), reference.system());
            }
        }
    }
}

#[test]
fn trial_expressions_observe_one_full_candidate_and_preserve_rollback() -> rusty_md::Result<()> {
    for backend in backends() {
        for law in laws() {
            for ensemble in ensembles() {
                let setup = || {
                    Simulation::new(
                        initial("Ar"),
                        law.clone(),
                        Settings {
                            backend,
                            workers: common::workers_for(backend, 3),
                            sampling: Sampling::None,
                            dt: 0.1,
                            ensemble,
                            ..Settings::default()
                        },
                    )
                };
                let mut md = setup()?;
                let mut control = setup()?;
                let kr = md.group_expression("element Kr", &[], &[])?;
                let groups = [("gas", kr.clone())];
                let atom = |symbol, x| Atom::new(symbol, [x, 0., 0.]).map(Edit::Insert);
                if matches!(backend, rusty_md::Backend::Cuda(_)) {
                    let host = rusty_md::spatial::Group::live(|_| panic!("host rule executed"));
                    let error = md
                        .trial_expression("bad.count", &[("bad", host)])
                        .err()
                        .expect("host closure must be rejected");
                    assert!(error.to_string().contains("host group closure"), "{error}");
                    let mut cpu = Simulation::new(initial("Ar"), law.clone(), Settings::default())?;
                    let mut on_cpu = cpu.trial_expression("1", &[])?;
                    let mut on_gpu = md.trial_expression("1", &[])?;
                    for (system, wrong, name) in [
                        (&mut md, &mut on_cpu, "CUDA"),
                        (&mut cpu, &mut on_gpu, "CPU"),
                    ] {
                        let error = system.trial_if(atom("Kr", 3.9)?, wrong).unwrap_err();
                        assert!(error.to_string().contains(name), "{error}");
                        assert_eq!(system.system().ids, [900]);
                    }
                }
                let rejected = atom("Kr", 6.)?;
                let accepted = atom("Kr", 3.9)?;
                let stats = md.statistics();
                let rule = "gas.count == 1 and gas.com_x < 5 and has_virial and potential < 0 and virial_xx < 0 and fx(901) < 0";
                let when = format!(
                    "({rule}) and particle_edits == 1 and id(1) == 901 and (atoms == 2 or x(-27))"
                );
                let mut keep = md.trial_expression(&when, &groups)?;
                assert_eq!(md.trial_if(rejected.clone(), &mut keep)?, None);
                // These proposals reuse step, ID and edit number.
                // Neither the selected rows nor the center can be reused.
                assert_eq!(md.trial_if(atom("Ne", 3.9)?, &mut keep)?, None);
                let mut fail = md.trial_expression("gas.count == 1 and x(-27)", &groups)?;
                let error = md.trial_if(accepted.clone(), &mut fail).unwrap_err();
                assert!(error.to_string().contains("-27"), "{error}");
                // A failed operation must not poison the reusable program.
                assert_eq!(md.trial_if(atom("Ne", 3.9)?, &mut fail)?, None);
                assert_eq!(md.trial_if(rejected, &mut keep)?, None);
                assert_eq!(md.statistics(), stats);
                assert_eq!(kr.count(md.spatial()?)?, 0);
                assert_eq!(md.system(), control.system());
                assert_eq!(md.forces(), control.forces());
                assert_eq!(md.trial_if(accepted.clone(), &mut keep)?, Some(901));
                assert_eq!(control.trial(accepted, |_| true)?, Some(901));
                assert!(md.sample().is_none());
                assert_eq!(kr.count(md.spatial()?)?, 1);
                md.advance(5)?;
                control.advance(5)?;
                assert_eq!(md.system(), control.system());
                assert_eq!(md.forces(), control.forces());
                common::same_work(md.statistics(), control.statistics());
                let delete = Edit::Delete(901);
                let when = "step == 5 and atoms == 1 and gas.count == 0 and (gas.count == 0 or gas.rg > 0) and potential == 0";
                assert_eq!(
                    md.trial_if(delete.clone(), &mut md.trial_expression(when, &groups)?)?,
                    Some(901)
                );
                assert_eq!(control.trial(delete, |_| true)?, Some(901));
                md.advance(2)?;
                control.advance(2)?;
                assert_eq!(md.system(), control.system());
                common::same_work(md.statistics(), control.statistics());
                assert_eq!(
                    md.trial_if(atom("Ne", 4.)?, &mut md.trial_expression("-0.5", &[])?)?,
                    Some(902)
                );
            }
        }
    }
    Ok(())
}
