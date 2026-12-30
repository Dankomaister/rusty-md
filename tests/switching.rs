mod common;
use common::{argon, backends, ensembles, laws, same_work};
use rusty_md::{Atom, Cell, Ensemble, Nep4, Sampling, Settings, Simulation, System};

#[test]
fn switches_preserve_forces_list_displacements_ids_and_absolute_samples() {
    let [nve, nhc, svr] = ensembles();
    let [lj, morse] = laws();
    for (mut system, potential) in [
        (argon(), lj),
        (argon(), morse),
        (
            System::read_xyz(common::xyz("FeC_set_5")).unwrap(),
            Nep4::read(common::model("FeC_set_5")).unwrap().into(),
        ),
        (
            System::read_xyz("tests/fixtures/angular/model.xyz").unwrap(),
            Nep4::read("tests/fixtures/angular/nep.txt").unwrap().into(),
        ),
    ] {
        system.thermalize(44., 5).unwrap();
        for backend in backends() {
            let start = |sampling| {
                Simulation::new(
                    system.clone(),
                    potential.clone(),
                    Settings {
                        backend,
                        workers: common::workers_for(backend, 3),
                        sampling,
                        skin: 0.02,
                        dt: 0.1,
                        ..Settings::default()
                    },
                )
                .unwrap()
            };
            let mut md = start(Sampling::Energy(7));
            let mut reference = start(Sampling::Full(1));
            let mut samples = Vec::new();
            for bath in [nve, nhc, svr, nve, svr, nhc, nve] {
                let (s, f, step, time, stats) = (
                    md.system().clone(),
                    md.forces().to_vec(),
                    md.step(),
                    md.time(),
                    md.statistics(),
                );
                md.set_ensemble(bath).unwrap();
                assert_eq!(md.step(), step);
                assert_eq!(md.time(), time);
                assert_eq!(md.system(), &s);
                assert_eq!(md.forces(), f);
                assert_eq!(md.statistics(), stats);
                reference.set_ensemble(bath).unwrap();
                reference.advance(11).unwrap();
                for n in [2, 0, 3, 6] {
                    md.set_ensemble(bath).unwrap();
                    md.run(n, |f| samples.push(f.sample.step)).unwrap();
                }
                assert_eq!(md.system(), reference.system());
                assert_eq!(md.forces(), reference.forces());
                assert_eq!(
                    md.statistics().neighbor_builds,
                    reference.statistics().neighbor_builds
                );
            }
            assert_eq!(samples, (1..=11).map(|i| 7 * i).collect::<Vec<_>>());
            assert_eq!(md.statistics().force_evaluations, 78);
            assert_eq!(md.statistics().energy_evaluations, 12);
            assert_eq!(md.statistics().virial_evaluations, 0);
        }
    }
}

#[test]
fn inactive_thermostats_do_not_affect_nve_and_chain_reentry_starts_at_rest() {
    let [nve, nhc, svr] = ensembles();
    for backend in backends() {
        let options = Settings {
            backend,
            workers: common::workers_for(backend, 3),
            dt: 1.,
            skin: 0.1,
            ..Settings::default()
        };
        let build = |system| Simulation::new(system, laws()[0].clone(), options).unwrap();
        let mut a = build(argon());
        let mut b = build(argon());
        for _ in 0..10 {
            a.advance(4).unwrap();
            b.advance(4).unwrap();
            for control in [svr, nhc, nve] {
                a.set_ensemble(control).unwrap();
                assert_eq!(
                    a.sample().unwrap().bath_energy,
                    (control == nhc).then_some(0.)
                );
            }
            assert_eq!(a.sample(), b.sample());
            assert_eq!(a.system(), b.system());
            same_work(a.statistics(), b.statistics());
        }
        assert!(a.statistics().neighbor_builds > 1);
        a.set_ensemble(nhc).unwrap();
        a.advance(50).unwrap();
        let bath = a.sample().unwrap().bath_energy.unwrap();
        assert_ne!(bath, 0.);
        a.set_ensemble(nhc).unwrap();
        assert_eq!(a.sample().unwrap().bath_energy, Some(bath));
        a.set_ensemble(Ensemble::NoseHoover {
            temperature: 88.,
            tau: 50.,
        })
        .unwrap();
        assert_eq!(a.sample().unwrap().bath_energy, Some(2. * bath));
        a.set_ensemble(nve).unwrap();
        a.advance(2).unwrap();
        a.set_ensemble(nhc).unwrap();
        assert_eq!(a.sample().unwrap().bath_energy, Some(0.));
    }
}

#[test]
fn edits_consult_current_bath_and_failed_switch_is_atomic() {
    let [nve, nhc, svr] = ensembles();
    for backend in backends() {
        let s = System::new(Cell::orthorhombic([40.; 3]).unwrap(), ["Ar"], vec![[0.; 3]]).unwrap();
        let mut md = Simulation::new(
            s,
            laws()[1].clone(),
            Settings {
                backend,
                ..Settings::default()
            },
        )
        .unwrap();
        md.advance(3).unwrap();
        let initial = md.sample();
        assert!(md.set_ensemble(svr).is_err());
        assert_eq!(md.settings().ensemble, nve);
        assert_eq!(md.sample(), initial);
        let mut atom = Atom::new("Ar", [12.; 3]).unwrap();
        atom.velocity[0] = 0.001;
        let id = md.insert(atom.clone()).unwrap();
        md.set_ensemble(svr).unwrap();
        md.advance(1).unwrap();
        let stats = md.statistics();
        let frame = md.sample();
        assert!(md.delete(id).is_err());
        assert!(
            md.set_ensemble(Ensemble::NoseHoover {
                temperature: -1.,
                tau: 100.
            })
            .is_err()
        );
        assert_eq!(md.statistics(), stats);
        assert_eq!(md.sample(), frame);
        assert_eq!(md.settings().ensemble, svr);
        md.set_ensemble(nhc).unwrap();
        md.delete(id).unwrap();
        assert_eq!(md.sample().unwrap().bath_energy, Some(0.));
        md.set_ensemble(nve).unwrap();
        assert!(md.insert(atom).unwrap() > id);
        assert_eq!(md.sample().unwrap().bath_energy, None);
        md.advance(1).unwrap();
        assert_eq!(md.statistics().force_evaluations, 9);
        assert_eq!(md.statistics().particle_edits, 3);
    }
}

#[test]
fn nve_conserves_physical_energy_after_equilibration() {
    // Bound dimer. No unshifted cutoff crossings or periodic contacts.
    let mut system = System::new(
        Cell::orthorhombic([40.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[0.; 3], [3.9, 0., 0.]],
    )
    .unwrap();
    system.thermalize(4., 738).unwrap();
    for backend in backends() {
        for bath in [
            Ensemble::NoseHoover {
                temperature: 5.,
                tau: 50.,
            },
            Ensemble::Svr {
                temperature: 5.,
                tau: 50.,
                seed: 15,
            },
        ] {
            let mut md = Simulation::new(
                system.clone(),
                laws()[1].clone(),
                Settings {
                    backend,
                    ensemble: bath,
                    dt: 0.5,
                    sampling: Sampling::Energy(1),
                    ..Settings::default()
                },
            )
            .unwrap();
            md.advance(2_000).unwrap();
            let origin = md.sample().unwrap().total_energy().unwrap();
            md.set_ensemble(Ensemble::Nve).unwrap();
            let mut peak = 0_f64;
            md.run(10_000, |frame| {
                peak = peak.max((frame.sample.total_energy().unwrap() - origin).abs());
                assert_eq!(frame.sample.bath_energy, None);
            })
            .unwrap();
            assert!(peak < 1e-8, "{backend:?} {bath:?} peak drift {peak:e} eV");
            assert_eq!(md.statistics().force_evaluations, 12_001);
        }
    }
}

#[test]
fn scheduled_boundary_precedes_production_origin_and_survives_control_flow() {
    use rusty_md::{Analysis, Measurement, Protocol, SimulationSpec};
    let [nve, nhc, svr] = ensembles();
    let mut system = System::new(
        Cell::orthorhombic([40.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[0.; 3], [3.9, 0., 0.]],
    )
    .unwrap();
    system.thermalize(40., 7).unwrap();
    let mut spec = SimulationSpec::new(system, laws()[1].clone());
    spec.ensemble = nhc;
    let script = r#"
compute msd as whole every 4 steps
modify insert Ar at (10 + step / 2) 12 12 A every 4 steps
output print step atoms whole.samples every 4 steps
run 4 steps
ensemble nve
compute msd as production every 2 steps
compute viscosity temperature 44 K as shear every 2 steps
run 2 steps
modify delete id last_id
for stage in 0..3 {
    if stage == 0 { ensemble nvt svr seed 177 tau 50 fs temperature 44 K }
    else if stage == 1 { ensemble nvt nhc temperature 44 K tau 50 fs }
    else { ensemble nve }
    run 2 steps
}
output print total
"#;
    let protocol = Protocol::from_spec(spec.clone(), script, "transitions.rmd").unwrap();
    for backend in backends() {
        let mut output = Vec::new();
        let run = protocol
            .execute(backend, common::workers_for(backend, 3), &mut output)
            .unwrap();
        let mut md = spec
            .clone()
            .start(backend, common::workers_for(backend, 3), Sampling::Full(1))
            .unwrap();
        let mut whole = Measurement::new(Analysis::Msd, &md).unwrap();
        let event = |md: &mut Simulation, whole: &mut Measurement| {
            whole.sample(md).unwrap();
            let x = 10. + md.step() as f64 / 2.;
            md.insert(Atom::new("Ar", [x, 12., 12.]).unwrap()).unwrap();
        };
        md.advance(4).unwrap();
        event(&mut md, &mut whole);
        md.set_ensemble(nve).unwrap();
        let mut prod = Measurement::new(Analysis::Msd, &md).unwrap();
        let mut shear = Measurement::new(Analysis::Viscosity { temperature: 44. }, &md).unwrap();
        for control in [nve, svr, nhc, nve] {
            md.set_ensemble(control).unwrap();
            md.advance(2).unwrap();
            if md.step().is_multiple_of(4) {
                event(&mut md, &mut whole);
            }
            prod.sample(&md).unwrap();
            shear.sample(&md).unwrap();
            if md.step() == 6 {
                md.delete(3).unwrap();
            }
        }
        let text = String::from_utf8(output).unwrap();
        assert_eq!(
            text,
            format!(
                "4 3 1\n8 3 2\n12 4 3\n{}\n",
                md.sample().unwrap().total_energy().unwrap()
            )
        );
        assert_eq!(run.simulation.system(), md.system());
        assert_eq!(run.simulation.forces(), md.forces());
        assert_eq!(run.simulation.statistics().force_evaluations, 17);
        assert_eq!(run.simulation.statistics().virial_evaluations, 5);
        assert_eq!(&run.readings["whole"], whole.reading().unwrap());
        assert_eq!(&run.readings["production"], prod.reading().unwrap());
        assert_eq!(run.readings["production"].lag, 8.);
        assert_eq!(run.readings["production"].atoms, 2);
        assert_eq!(&run.readings["shear"], shear.reading().unwrap());
    }
}

#[test]
fn switch_parameters_are_checked_even_in_inactive_blocks() {
    use rusty_md::{Protocol, SimulationSpec};
    let spec = SimulationSpec::new(argon(), laws()[0].clone());
    for bad in [
        "nhc temperature 0 K tau 50 fs",
        "nvt svr temperature 10 K tau -1 fs seed 3",
        "svr temperature 10 K tau 1 fs seed -1",
        "nvt nve",
    ] {
        let source = format!("run 10 steps\nif 0 {{ ensemble {bad} }}");
        let err = Protocol::from_spec(spec.clone(), &source, "bad.rmd")
            .err()
            .unwrap()
            .to_string();
        assert!(err.starts_with("bad.rmd:2:8:"), "{err}");
    }
}

#[test]
fn unsampled_nve_materializes_kinetic_only_when_needed() {
    // A read and a direct switch must both obtain the final velocities
    // after a force-only step. Neither may change the next thermostat draw.
    for backend in backends() {
        for bath in &ensembles()[1..] {
            let start = |sampling| {
                Simulation::new(
                    argon(),
                    laws()[1].clone(),
                    Settings {
                        backend,
                        workers: common::workers_for(backend, 3),
                        sampling,
                        skin: 0.13,
                        ..Settings::default()
                    },
                )
                .unwrap()
            };
            let mut reference = start(Sampling::Kinetic(1));
            let mut read = start(Sampling::None);
            let mut direct = start(Sampling::None);
            for steps in [1, 17, 127] {
                for md in [&mut reference, &mut read, &mut direct] {
                    md.set_ensemble(Ensemble::Nve).unwrap();
                    md.advance(steps).unwrap();
                }
                let stats = read.statistics();
                let expected = reference.try_sample().unwrap().unwrap().kinetic;
                for _ in 0..2 {
                    let actual = read.kinetic_energy().unwrap();
                    common::close(actual, expected, 1e-14, 1e-13);
                    if matches!(backend, rusty_md::Backend::Cuda(_)) {
                        assert_eq!(actual, expected);
                    }
                }
                assert_eq!(stats, read.statistics());
                assert!(read.try_sample().unwrap().is_none());
                for md in [&mut reference, &mut read, &mut direct] {
                    md.set_ensemble(*bath).unwrap();
                    md.advance(23).unwrap();
                }
                for md in [&read, &direct] {
                    assert_eq!(md.try_system().unwrap(), reference.try_system().unwrap());
                    assert_eq!(md.try_forces().unwrap(), reference.try_forces().unwrap());
                    same_work(md.statistics(), reference.statistics());
                }
            }
        }
    }
}
