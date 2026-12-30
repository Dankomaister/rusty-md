mod common;
use common::{backends, close};
use rusty_md::spatial::{AtomProperty, Comparison, Geometry, Group, Region, Selection};
use rusty_md::{Atom, Backend, Cell, Potential, Result, Settings, Simulation, System};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn gas(s: System, backend: Backend) -> Result<Simulation> {
    Simulation::new(
        s,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 0.1,
        },
        Settings {
            backend,
            workers: common::workers_for(backend, 3),
            ..Settings::default()
        },
    )
}
fn iron() -> Group {
    Group::dynamic(Selection::Element("Fe".into()))
}

#[test]
fn compact_image_uses_lowest_id_unequal_masses_and_unwrapped_motion() -> Result<()> {
    for cell in [
        Cell::orthorhombic([10.; 3])?,
        Cell::new([[10., 0., 0.], [3., 10., 0.], [-1., 2., -10.]])?,
    ] {
        let fe = iron();
        for backend in backends() {
            for swapped in [false, true] {
                let mut s = System::new(
                    cell,
                    ["Fe", "Fe", "C"],
                    vec![[9., 0., 0.], [1., 0., 0.], [4., 5., 6.]],
                )?;
                s.ids = vec![3, 4, -9];
                s.masses = vec![1., 3., 100.];
                s.velocities = vec![[2., 0., 0.], [2., 0., 0.], [-1., 0., 0.]];
                if swapped {
                    s.swap_atoms(0, 1);
                }
                let mut md = gas(s, backend)?;
                for step in 0..3 {
                    let state = md.spatial()?;
                    let m = fe.moments(state)?;
                    assert_eq!(m.center, [10.5 + 2. * step as f64, 0., 0.]);
                    assert_eq!(m.mass, 4.);
                    close(m.radius, 0.75f64.sqrt(), 1e-14, 0.);
                    md.advance(1)?;
                }
                md.delete(4)?;
                assert_eq!(fe.moments(md.spatial()?)?.radius, 0.);
                md.delete(3)?;
                assert!(fe.moments(md.spatial()?).is_err());
                assert!(fe.temperature(md.spatial()?).is_err());
            }
        }
    }
    Ok(())
}

#[test]
fn noncompact_or_tied_image_is_an_error() -> Result<()> {
    for backend in backends() {
        for x in [vec![0., 5.], vec![0., 3.5, 6.5]] {
            let s = System::new(
                Cell::orthorhombic([10.; 3])?,
                vec!["Fe"; x.len()],
                x.into_iter().map(|x| [x, 0., 0.]).collect(),
            )?;
            let md = gas(s, backend)?;
            assert!(
                iron()
                    .moments(md.spatial()?)
                    .unwrap_err()
                    .to_string()
                    .contains("ambiguous")
            );
        }
    }
    Ok(())
}

#[test]
fn live_and_captured_groups_track_edits_and_reuse_geometry() -> Result<()> {
    for backend in backends() {
        let mut s = System::new(
            Cell::orthorhombic([20.; 3])?,
            ["Fe", "Fe", "C"],
            vec![[0.; 3], [2., 0., 0.], [19., 0., 0.]],
        )?;
        s.ids = vec![99, -202, 7];
        s.velocities[0][0] = 0.15;
        let mut md = gas(s, backend)?;
        let fe = iron();
        let fixed = fe.capture(md.spatial()?)?;
        let near = Group::dynamic(Selection::Within(1., fe.clone()));
        let calls = Arc::new(AtomicUsize::new(0));
        let geometry = Geometry::live({
            let calls = calls.clone();
            let fe = fe.clone();
            move |state| {
                calls.fetch_add(1, Ordering::Relaxed);
                Region::sphere(fe.moments(state)?.center, 1.)
            }
        });
        let cuda = matches!(backend, Backend::Cuda(_));
        let geometry = if cuda {
            md.geometry_expression(
                "sphere center fe.com_x fe.com_y fe.com_z A radius 1 A",
                &[("fe", fe.clone())],
            )?
        } else {
            geometry
        };
        let inside = Group::dynamic(Selection::Inside(geometry.clone()));
        let state = md.spatial()?;
        assert_eq!(near.ids(state)?, [7]);
        let at_start = inside.capture(state)?;
        assert_eq!(at_start.ids(state)?, [99, -202]);
        assert_eq!(inside.count(state)?, 2);
        geometry.resolve(state)?;
        assert_eq!(calls.load(Ordering::Relaxed), if cuda { 0 } else { 1 });
        let id = md.insert(Atom::new("Fe", [0.9, 0., 0.])?)?;
        assert_eq!(id, 100);
        assert_eq!(fixed.ids(md.spatial()?)?, [99, -202]);
        assert_eq!(fe.count(md.spatial()?)?, 3);
        assert_eq!(inside.ids(md.spatial()?)?, [99, 100]);
        md.delete(99)?;
        assert_eq!(fixed.ids(md.spatial()?)?, [-202]);
        assert_eq!(inside.ids(md.spatial()?)?, [-202, 100]);
        assert_eq!(calls.load(Ordering::Relaxed), if cuda { 0 } else { 3 });
        md.advance(400)?;
        assert_eq!(calls.load(Ordering::Relaxed), if cuda { 0 } else { 3 });
        let heavy = Group::dynamic(Selection::Property(AtomProperty::Mass, Comparison::Gt, 30.));
        let low_id = Group::dynamic(Selection::Id(Comparison::Lt, 0));
        let extra = Group::dynamic(Selection::And(
            heavy,
            Group::dynamic(Selection::Not(low_id)),
        ));
        assert_eq!(extra.ids(md.spatial()?)?, [100]);
    }
    Ok(())
}

#[test]
fn live_geometry_sees_a_bath_change_at_unchanged_target_and_step() -> Result<()> {
    use rusty_md::Ensemble;

    for backend in backends() {
        let mut s = System::new(
            Cell::orthorhombic([20.; 3])?,
            ["Fe", "Fe"],
            vec![[0.; 3], [2., 0., 0.]],
        )?;
        s.velocities[0][0] = 0.01;
        let mut md = gas(s, backend)?;
        let region = Geometry::live(|state| {
            let chain = state.sample().unwrap().bath_energy.is_some();
            Region::sphere([0.; 3], if chain { 3. } else { 1. })
        });
        let region = if matches!(backend, Backend::Cuda(_)) {
            md.geometry_expression("sphere center 0 0 0 A radius (1 + 2 * has_chain) A", &[])?
        } else {
            region
        };
        let inside = Group::dynamic(Selection::Inside(region));
        let nhc = Ensemble::NoseHoover {
            temperature: 35.,
            tau: 100.,
        };
        let svr = Ensemble::Svr {
            temperature: 35.,
            tau: 100.,
            seed: 4815,
        };
        for (bath, n) in [(nhc, 2), (svr, 1), (nhc, 2)] {
            md.set_ensemble(bath)?;
            assert_eq!(md.step(), 0);
            assert_eq!(md.target_temperature(), Some(35.));
            assert_eq!(inside.count(md.spatial()?)?, n);
        }
    }
    Ok(())
}

#[test]
fn direct_draws_reuse_only_the_current_geometry_and_recover_after_exhaustion() -> Result<()> {
    use rusty_md::Ensemble;

    let cell = Cell::orthorhombic([20.; 3])?;
    for backend in backends() {
        let mut s = System::new(cell, ["Fe", "Fe"], vec![[0.; 3], [2., 0., 0.]])?;
        s.velocities[0][0] = 0.01;
        let mut md = gas(s, backend)?;
        let source = md.geometry_expression(
            "block lo (fe.count + 3 * has_chain) step 0 A \
             hi (fe.count + 3 * has_chain + 1) (step + 1) 1 A",
            &[("fe", iron())],
        )?;
        let check = |md: &mut Simulation, x: f64, y: f64| -> Result<()> {
            let fixed = Region::block([x, y, 0.], [x + 1., y + 1., 1.])?;
            let expected = fixed.sample(&cell, 113, 42, 1)?;
            let before = md.try_statistics()?;
            for attempts in [1, 1, 0, 1] {
                let result = md.sample_region(&source, 113, 42, attempts);
                if attempts == 0 {
                    let error = result.unwrap_err();
                    assert!(error.to_string().contains("no point"), "{error}");
                } else {
                    assert_eq!(result?, expected);
                }
            }
            assert_eq!(md.try_statistics()?, before);
            Ok(())
        };
        check(&mut md, 2., 0.)?;
        md.set_ensemble(Ensemble::NoseHoover {
            temperature: 35.,
            tau: 100.,
        })?;
        check(&mut md, 5., 0.)?;
        md.set_ensemble(Ensemble::Nve)?;
        let id = md.insert(Atom::new("Fe", [3., 2., 1.])?)?;
        check(&mut md, 3., 0.)?;
        md.delete(id)?;
        check(&mut md, 2., 0.)?;
        md.advance(1)?;
        check(&mut md, 2., 1.)?;
    }
    Ok(())
}

#[test]
fn shared_geometry_keeps_external_snapshots_and_resolves_once_per_state() -> Result<()> {
    let cell = Cell::orthorhombic([40.; 3])?;
    for backend in backends() {
        let mut md = gas(System::new(cell, ["Fe"], vec![[0.; 3]])?, backend)?;
        let calls = Arc::new(AtomicUsize::new(0));
        let moving = Geometry::live({
            let calls = calls.clone();
            move |state| {
                calls.fetch_add(1, Ordering::Relaxed);
                Region::sphere([state.step() as f64, 0., 0.], 0.5)
            }
        });
        let cuda = matches!(backend, Backend::Cuda(_));
        let moving = if cuda {
            md.geometry_expression("sphere center step 0 0 A radius 0.5 A", &[])?
        } else {
            moving
        };
        let fixed: Geometry = Region::block([-1.; 3], [12.; 3])?.into();
        let clipped = moving.intersect(fixed.clone());
        let inverse = clipped.clone().complement();
        let left = fixed.difference(inverse.clone());
        let right = clipped.intersect(inverse);
        let region = left.union(right).periodic()?;
        let mut snapshots = Vec::new();
        for _ in 0..10 {
            snapshots.push(region.resolve(md.spatial()?)?);
            region.resolve(md.spatial()?)?;
            md.advance(1)?;
        }
        assert_eq!(
            calls.load(Ordering::Relaxed),
            if cuda { 0 } else { snapshots.len() }
        );
        for (i, snapshot) in snapshots.iter().enumerate() {
            for j in 0..snapshots.len() {
                assert_eq!(snapshot.contains([40. + j as f64, 0., 0.], &cell)?, i == j);
            }
        }
    }
    Ok(())
}

#[test]
fn distance_is_not_componentwise_fractional_rounding() -> Result<()> {
    let c = Cell::new([[5., 0., 0.], [19., 2., 0.], [0., 0., 6.]])?;
    for p in [[2., 1.1, 0.], [10., 4.8, 0.], [0.2, 0.5, 0.5]] {
        let d = c.nearest_displacement([0.; 3], p)?;
        let mut expected = f64::INFINITY;
        for i in -28..=28 {
            for j in -5..=5 {
                let t = c.cartesian([i as f64, j as f64, 0.]);
                expected = expected.min((0..3).map(|k| (p[k] - t[k]).powi(2)).sum());
            }
        }
        close(d.iter().map(|v| v * v).sum(), expected, 1e-14, 0.);
    }
    Ok(())
}

#[test]
fn recursive_live_callbacks_fail_without_locking_themselves() -> Result<()> {
    for backend in backends() {
        let md = gas(
            System::new(Cell::orthorhombic([10.; 3])?, ["Fe"], vec![[0.; 3]])?,
            backend,
        )?;
        let link = Arc::new(std::sync::OnceLock::<Group>::new());
        let target = Arc::downgrade(&link);
        let geometry = Geometry::live(move |view| {
            let group = target.upgrade().unwrap();
            let m = group.get().unwrap().moments(view)?;
            Region::sphere(m.center, 1.)
        });
        link.set(Group::dynamic(Selection::Inside(geometry)))
            .unwrap();
        assert!(
            link.get()
                .unwrap()
                .count(md.spatial()?)
                .unwrap_err()
                .to_string()
                .contains(if matches!(backend, Backend::Cuda(_)) {
                    "host geometry closure"
                } else {
                    "cyclic"
                })
        );
    }
    Ok(())
}

#[test]
fn placement_retries_freeze_geometry_and_preserve_unrelated_state() -> Result<()> {
    use rusty_md::Ensemble;
    use rusty_md::spatial::Insertion;
    for backend in backends() {
        for ensemble in [
            Ensemble::Svr {
                temperature: 1500.,
                tau: 100.,
                seed: 171,
            },
            Ensemble::NoseHoover {
                temperature: 1500.,
                tau: 100.,
            },
        ] {
            let mut s = System::new(
                Cell::orthorhombic([40.; 3])?,
                ["Fe", "Fe", "Fe"],
                vec![[39., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            )?;
            s.thermalize(1500., 818)?;
            let mut a = gas(s.clone(), backend)?;
            let mut b = gas(s, backend)?;
            for md in [&mut a, &mut b] {
                md.set_ensemble(ensemble)?;
                md.advance(7)?;
            }
            let calls = Arc::new(AtomicUsize::new(0));
            let fe = iron();
            let tube = Geometry::live({
                let calls = calls.clone();
                let fe = fe.clone();
                move |view| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    let m = fe.moments(view)?;
                    Region::sphere(m.center, 0.5 * (5f64 / 3.).sqrt() * m.radius)
                }
            });
            let cuda = matches!(backend, Backend::Cuda(_));
            let tube = if cuda {
                a.geometry_expression("sphere center fe.com_x fe.com_y fe.com_z A radius (0.5 * sqrt(5 / 3) * fe.rg) A",&[("fe",fe.clone())])?
            } else {
                tube
            };
            let mut ins = Insertion::new("C", tube, 189)?;
            ins.temperature = Some(1500.);
            ins.attempts = 128;
            ins.avoid.push((fe.clone(), 10.));
            ins.avoid
                .push((Group::dynamic(Selection::Element("C".into())), 1.));
            let stats = a.statistics();
            let e = a.insert_in(&ins, 1).unwrap_err();
            assert!(e.to_string().contains("128 attempts"), "{e}");
            assert_eq!(calls.load(Ordering::Relaxed), if cuda { 0 } else { 1 });
            assert_eq!(stats, a.statistics());
            assert_eq!(a.system(), b.system());
            assert_eq!(a.forces(), b.forces());
            assert_eq!(a.sample(), b.sample());
            ins.avoid[0].1 = 0.75;
            let placed = a.insert_in(&ins, 1)?;
            assert_eq!(placed.id, 4);
            assert_eq!(placed.closest[1], None);
            assert!(placed.closest[0].unwrap() >= 0.75);
            assert_eq!(b.insert_in(&ins, 1)?, placed);
            for md in [&mut a, &mut b] {
                md.advance(20)?;
            }
            assert_eq!(a.system(), b.system());
            assert_eq!(a.sample(), b.sample());
            assert_eq!(a.forces(), b.forces());
            assert!(a.delete_group(&Group::dynamic(Selection::All)).is_err());
            assert_eq!(a.system(), b.system());
            assert_eq!(a.delete_group(&fe)?, 3);
            assert_eq!(a.delete_group(&fe)?, 0);
            assert_eq!(a.system().ids, [4]);
            assert_eq!(a.statistics().particle_edits, 2);
        }
    }
    Ok(())
}

#[test]
fn rejected_maxwell_parameters_preserve_the_next_id_and_draws() -> Result<()> {
    use rusty_md::spatial::Insertion;
    for backend in backends() {
        let mut s = System::new(Cell::orthorhombic([40.; 3])?, ["Fe"], vec![[20.; 3]])?;
        s.ids[0] = 37;
        let mut trial = gas(s.clone(), backend)?;
        let mut clean = gas(s, backend)?;
        let mut ins = Insertion::new("C", Region::sphere([1.; 3], 2.)?, 0x51_451)?;
        let stats = trial.try_statistics()?;
        for t in [-10., 0., f64::from_bits(1), f64::INFINITY, f64::NAN] {
            ins.temperature = Some(t);
            let e = trial.insert_in(&ins, 11).unwrap_err();
            assert!(e.to_string().contains("representable temperature"), "{e}");
            assert_eq!(trial.try_statistics()?, stats);
            assert_eq!(trial.try_system()?, clean.try_system()?);
            assert_eq!(trial.try_forces()?, clean.try_forces()?);
        }
        ins.temperature = Some(1500.);
        let ok = trial.insert_in(&ins, 11)?;
        assert_eq!(ok.id, 38);
        assert_eq!(ok, clean.insert_in(&ins, 11)?);
        trial.advance(10)?;
        clean.advance(10)?;
        assert_eq!(trial.try_system()?, clean.try_system()?);
        assert_eq!(trial.try_sample()?, clean.try_sample()?);
    }
    Ok(())
}

#[test]
fn independent_maxwell_draws_and_conditioned_volume() -> Result<()> {
    use rusty_md::{KB, MASS_VELOCITY_TO_EV, spatial::Insertion};
    for backend in backends() {
        let s = System::new(Cell::orthorhombic([40.; 3])?, ["Fe"], vec![[40., 0., 0.]])?;
        let mut md = gas(s, backend)?;
        let mut ins = Insertion::new("C", Region::sphere([0.; 3], 2.)?, 6)?;
        ins.temperature = Some(1500.);
        let variance = KB * 1500. / (MASS_VELOCITY_TO_EV * ins.mass);
        ins.avoid.push((iron(), 1.5));
        let mut squares = 0.;
        let mut v = 0.;
        let mut r3 = 0.;
        let n = 2048;
        let mut attempts = 0;
        for i in 0..n {
            let p = md.insert_in(&ins, i)?;
            for x in p.velocity {
                squares += x * x;
                v += x;
            }
            let d = p.closest[0].unwrap();
            assert!((1.5..=2.).contains(&d));
            r3 += d.powi(3);
            attempts += p.attempts;
            md.delete(p.id)?;
        }
        let count = n as f64;
        close(squares / (3. * count), variance, 0., 0.06);
        close(v / (3. * count), 0., 0.05 * variance.sqrt(), 0.);
        close(r3 / count, (1.5f64.powi(3) + 8.) / 2., 0.12, 0.);
        close(
            attempts as f64 / count,
            1. / (1. - 0.75f64.powi(3)),
            0.09,
            0.,
        );
    }
    Ok(())
}

#[test]
fn isolated_group_virial_matches_a_fresh_calculation_without_perturbing_md() -> Result<()> {
    use rusty_md::{Analysis, Measurement, Nep4};
    let [lj, morse] = common::laws();
    for backend in backends() {
        for (law, symbols, dist) in [
            (lj.clone(), ["Ar", "Ne", "Ar"], 3.8),
            (morse.clone(), ["Ar", "Ne", "Ar"], 3.8),
            (
                Nep4::read(common::model("FeCH"))?.into(),
                ["Fe", "C", "H"],
                2.45,
            ),
            (
                Nep4::read("tests/fixtures/angular/nep.txt")?.into(),
                ["Y", "Si", "C"],
                2.1,
            ),
        ] {
            let cell = Cell::orthorhombic([40.; 3])?;
            let mut s = System::new(
                cell,
                symbols,
                vec![[0.; 3], [0., dist, 0.], [dist, 0.25, 0.]],
            )?;
            s.thermalize(30., 517)?;
            let settings = Settings {
                backend,
                workers: common::workers_for(backend, 3),
                dt: 0.1,
                ..Settings::default()
            };
            let mut a = Simulation::new(s.clone(), law.clone(), settings)?;
            let mut b = Simulation::new(s.clone(), law.clone(), settings)?;
            s.ids.remove(1);
            s.masses.remove(1);
            s.species.remove(1);
            s.positions.remove(1);
            s.velocities.remove(1);
            let fresh = Simulation::new(s, law, settings)?;
            let expected = fresh.sample().unwrap();
            let sel = Group::dynamic(Selection::Ids(vec![3, 1]));
            let actual = a.group_sample(&sel)?;
            close(
                actual.potential.unwrap(),
                expected.potential.unwrap(),
                1e-10,
                1e-11,
            );
            for (p, q) in actual
                .virial
                .unwrap()
                .into_iter()
                .flatten()
                .zip(expected.virial.unwrap().into_iter().flatten())
            {
                close(p, q, 1e-10, 1e-11);
            }
            let mut eta =
                Measurement::for_group(Analysis::Viscosity { temperature: 30. }, &a, sel)?;
            for _ in 0..5 {
                a.advance(2)?;
                b.advance(2)?;
                assert_eq!(eta.sample(&a)?.atoms, 2);
                assert_eq!(a.system(), b.system());
                assert_eq!(a.forces(), b.forces());
                assert_eq!(a.sample(), b.sample());
                assert_eq!(
                    a.statistics().neighbor_builds,
                    b.statistics().neighbor_builds
                );
            }
        }
    }
    Ok(())
}

#[test]
fn changing_population_normalization_and_origin_rules() -> Result<()> {
    use rusty_md::{Analysis, Measurement};
    for backend in backends() {
        let mut s = System::new(
            Cell::orthorhombic([50.; 3])?,
            ["Fe", "Fe", "Fe", "C"],
            vec![[0.; 3], [3., 1., 0.], [6., 0., 0.], [7., 1.5, 0.]],
        )?;
        s.velocities[0] = [1., 0., 0.];
        s.velocities[1] = [2., 0., 0.];
        s.velocities[2] = [-2., 0., 0.];
        let mut md = gas(s, backend)?;
        let moving = Group::dynamic(Selection::Property(
            AtomProperty::Position(0),
            Comparison::Lt,
            4.5,
        ));
        let mut msd = Measurement::for_group(Analysis::Msd, &md, moving.clone())?;
        let mut diff = Measurement::for_group(Analysis::Diffusion, &md, moving.clone())?;
        let mut eta =
            Measurement::for_group(Analysis::Viscosity { temperature: 200. }, &md, moving)?;
        md.advance(1)?;
        assert_eq!(msd.sample(&md)?.atoms, 1);
        assert_eq!(msd.reading().unwrap().values, [1.]);
        assert_eq!(diff.sample(&md)?.values, [1. / 6.]);
        assert_eq!(eta.sample(&md)?.lag, 0.);
        md.delete(1)?;
        assert_eq!(msd.sample(&md)?.lag, 0.);
        assert_eq!(diff.sample(&md)?.values, [0.]);
        md.advance(1)?;
        assert_eq!(msd.sample(&md)?.values, [4.]);
        let mut rdf = Measurement::for_group(
            Analysis::Rdf {
                bins: 1,
                cutoff: 5.,
            },
            &md,
            iron(),
        )?;
        let factor = md.system().cell.volume() / (4. * std::f64::consts::PI / 3. * 125.);
        // At x=7 and x=2, with a separation in y. C must not contribute.
        assert_eq!(rdf.sample(&md)?.values, [0.]);
        md.insert(Atom::new("Fe", [3., 2., 0.])?)?;
        // Now there are three Fe pairs, two with distances below 5 Å.
        let second = rdf.sample(&md)?;
        assert_eq!(second.atoms, 3);
        close(second.values[0], factor / 3., 1e-10, 1e-13);
    }
    Ok(())
}

#[test]
fn periodic_mass_moments_reject_translated_ties_without_rejecting_neighbors() -> Result<()> {
    for cell in [
        Cell::orthorhombic([21.; 3])?,
        Cell::new([[21., 0., 0.], [5., 21., 0.], [-3., 2., -21.]])?,
    ] {
        for cpu in backends() {
            for row in [1, 8, 16] {
                for n in [42., -43., 0.] {
                    let shift = if cell.vectors()[1][0] != 0. {
                        cell.cartesian([n, -3., 7.])
                    } else {
                        cell.cartesian([n, 0., 0.])
                    };
                    let tie = shift[0] + 10.5;
                    // At 42 periods the adjacent representable points are
                    // already outside the documented 16-epsilon guard.
                    let gap = if n == 0. {
                        2f64.powi(-40)
                    } else {
                        tie.next_up() - tie
                    };
                    for side in [0., 1., -1.] {
                        let mut p: Vec<_> = (0..17).map(|k| [k as f64, 3., 5.]).collect();
                        p[0] = [0.; 3];
                        p[row] = [tie + side * gap, shift[1], shift[2]];
                        let mut s = System::new(
                            cell,
                            (0..17).map(|j| if j == 0 || j == row { "Fe" } else { "C" }),
                            p,
                        )?;
                        s.masses[0] = 1.;
                        s.masses[row] = 3.;
                        if row == 8 {
                            s.swap_atoms(0, 8);
                        }
                        let md = gas(s, cpu)?;
                        let result = iron().moments(md.spatial()?);
                        if side == 0. {
                            assert!(result.unwrap_err().to_string().contains("ambiguous"));
                        } else {
                            let m = result?;
                            let x = -side * (10.5 - gap);
                            close(m.center[0], x * 0.75, 1e-14, 0.);
                            close(m.radius, x.abs() * 3f64.sqrt() / 4., 1e-14, 0.);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn skew_fractional_spans_use_the_lattice_even_when_the_inverse_loses_bits() -> Result<()> {
    // The first inverse row times the first edge rounds below 1 - 32 eps.
    let cell = Cell::new([[69., 52., 49.], [65., 48., 43.], [-23., -39., -64.]])?;
    for cpu in backends() {
        for t in [0., 42., -42.] {
            for side in [0., 2f64.powi(-35), -2f64.powi(-35)] {
                let p = cell.cartesian([t + 0.5 + side, 0., 0.]);
                let s = System::new(cell, ["Fe"; 2], vec![[0.; 3], p])?;
                let md = gas(s, cpu)?;
                let result = iron().moments(md.spatial()?);
                if side == 0. {
                    assert!(result.unwrap_err().to_string().contains("ambiguous"));
                } else {
                    let center = result?.center;
                    for (v, w) in center.into_iter().zip(cell.cartesian([
                        (side - 0.5 * side.signum()) * 0.5,
                        0.,
                        0.,
                    ])) {
                        close(v, w, 1e-12, 0.);
                    }
                }
            }
        }
        let s = System::new(
            cell,
            ["Fe"; 3],
            vec![
                [0.; 3],
                cell.cartesian([0.25, 0., 0.]),
                cell.cartesian([-0.25, 0., 0.]),
            ],
        )?;
        assert!(iron().moments(gas(s, cpu)?.spatial()?).is_err());
    }
    Ok(())
}

#[test]
fn isolated_rows_preserve_multiple_images_and_sparse_ids_across_rebuilds() -> Result<()> {
    // Uneven row lengths and a negatively oriented cell. At the single
    // selected atom only its periodic copies can contribute to the force law.
    let cell = Cell::new([[5., 0., 0.], [1., 5.5, 0.], [-0.5, 0.25, -5.75]])?;
    let symbols = ["Y", "Si", "C", "O"];
    const N: usize = 39;
    let mut system = System::new(
        cell,
        (0..N).map(|i| symbols[i % 4]),
        (0..N)
            .map(|i| {
                [
                    1.25 * (i % 4) as f64 + (i % 2) as f64 * 10.,
                    1.25 * ((i / 4) % 4) as f64,
                    1.5 * (i / 16) as f64,
                ]
            })
            .collect(),
    )?;
    for (i, id) in system.ids.iter_mut().enumerate() {
        *id = 17 * i as i64 - 333;
        system.velocities[i] = [if i % 3 == 1 { -0.25 } else { 0.25 }, 0., 0.];
    }
    for backend in backends() {
        for law in [
            Potential::LennardJones {
                epsilon: 0.021,
                sigma: 1.,
                cutoff: 6.25,
            },
            Potential::Morse {
                depth: 0.13,
                alpha: 1.,
                equilibrium: 1.75,
                cutoff: 6.25,
            },
            rusty_md::Nep4::read("tests/fixtures/angular/nep.txt")?.into(),
        ] {
            let settings = Settings {
                backend,
                workers: common::workers_for(backend, 3),
                dt: 0.01,
                skin: 0.1,
                ..Settings::default()
            };
            let mut md = Simulation::new(system.clone(), law.clone(), settings)?;
            let (abs, rel) = if matches!(law, Potential::Nep4(_)) {
                (1e-8, 1e-10)
            } else {
                (5e-13, 5e-13)
            };
            for (steps, every) in [(0, N), (2, 3), (7, 1), (14, 2), (4, 5)] {
                md.advance(steps)?;
                let stats = md.try_statistics()?;
                let mut selected = md.try_system()?.clone();
                for i in (0..N).rev().filter(|i| i % every != 0) {
                    selected.ids.remove(i);
                    selected.species.remove(i);
                    selected.positions.remove(i);
                    selected.velocities.remove(i);
                    selected.masses.remove(i);
                }
                let ids = selected.ids.iter().rev().copied().collect();
                let group = Group::dynamic(Selection::Ids(ids));
                let fresh = Simulation::new(selected, law.clone(), settings)?
                    .try_sample()?
                    .unwrap();
                let actual = md.group_sample(&group)?;
                close(actual.kinetic, fresh.kinetic, 1e-12, 1e-12);
                close(
                    actual.potential.unwrap(),
                    fresh.potential.unwrap(),
                    abs,
                    rel,
                );
                for (x, y) in actual
                    .virial
                    .unwrap()
                    .into_iter()
                    .flatten()
                    .zip(fresh.virial.unwrap().into_iter().flatten())
                {
                    close(x, y, abs, rel);
                }
                assert_eq!(md.try_statistics()?.neighbor_builds, stats.neighbor_builds);
                assert_eq!(
                    md.try_statistics()?.force_evaluations,
                    stats.force_evaluations
                );
            }
        }
    }
    Ok(())
}

#[test]
fn explicit_group_reads_interleave_with_isolation_capture_and_edits() -> Result<()> {
    for backend in backends() {
        for n in [1, 33, 513] {
            let mut s = System::new(
                Cell::orthorhombic([4096.; 3])?,
                vec!["Fe"; n],
                (0..n).map(|i| [3. * i as f64, 0., 0.]).collect(),
            )?;
            for i in 0..n {
                s.ids[i] = if i % 2 == 0 {
                    i64::MIN + i as i64
                } else {
                    i64::MAX - i as i64
                };
                s.velocities[i] = [0.125, 0., 0.];
            }
            let initial = s.ids.clone();
            let mut md = gas(s, backend)?;
            let current = iron();
            let all = Group::dynamic(Selection::All);
            let fixed = current.capture(md.spatial()?)?;
            let first = current.moments(md.spatial()?)?;
            for group in [&all, &current, &fixed] {
                assert_eq!(group.ids(md.spatial()?)?, initial);
                let sample = md.group_sample(group)?;
                let state = md.spatial()?;
                close(group.temperature(state)?, sample.temperature, 1e-10, 1e-12);
                close(group.kinetic(state)?, sample.kinetic, 1e-12, 1e-12);
                assert_eq!(group.count(state)?, n);
                assert_eq!(group.ids(state)?, initial);
            }
            md.advance(1)?;
            close(
                current.moments(md.spatial()?)?.center[0],
                first.center[0] + 0.125,
                1e-11,
                0.,
            );
            let fresh = md.insert(Atom::new("Fe", [0., 6., 0.])?)?;
            let state = md.spatial()?;
            assert_eq!(current.count(state)?, n + 1);
            assert_eq!(fixed.ids(state)?, initial);
            assert_eq!(all.ids(state)?.last(), Some(&fresh));
            assert_eq!(md.delete_group(&fixed)?, n);
            let state = md.spatial()?;
            assert!(fixed.ids(state)?.is_empty());
            assert!(fixed.temperature(state).is_err());
            assert_eq!(current.ids(state)?, [fresh]);
            assert_eq!(current.kinetic(state)?, 0.);
            assert_eq!(current.temperature(state)?, 0.);
            assert_eq!(current.moments(state)?.center, [0., 6., 0.]);
        }
    }
    Ok(())
}

#[test]
fn masked_anchor_preserves_signed_extrema_in_packets_and_tails() -> Result<()> {
    for backend in backends() {
        for swap in [false, true] {
            // Different lattice sheets make the choice of anchor observable.
            let points = (0..17).map(|i| [16.125 * i as f64, 0., 0.]).collect();
            let mut s = System::new(Cell::orthorhombic([16.; 3])?, ["Ar"; 17], points)?;
            s.masses.fill(1.);
            s.ids[7] = i64::MAX;
            s.ids[8] = -8;
            s.ids[16] = i64::MIN;
            if swap {
                s.swap_atoms(7, 16);
            }
            let md = gas(s, backend)?;
            let moments = |ids| Group::dynamic(Selection::Ids(ids)).moments(md.spatial()?);
            assert!(moments(vec![]).is_err());
            assert_eq!(moments(vec![i64::MAX])?.center[0], 112.875);
            assert_eq!(moments(vec![i64::MAX, 13])?.center[0], 193.1875);
            assert_eq!(moments(vec![i64::MAX, -8])?.center[0], 128.9375);
            let tail = moments(vec![i64::MIN, -8])?;
            assert_eq!(tail.center[0], 257.5);
            assert_eq!(tail.radius, 0.5);
        }
    }
    Ok(())
}
