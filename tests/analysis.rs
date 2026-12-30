mod common;
use common::{backends, close};
use rusty_md::{
    Analysis, Atom, Backend, Cell, KB, MASS_VELOCITY_TO_EV, Measurement, Potential, Settings,
    Simulation, System,
};

fn gas(s: System, backend: Backend) -> Simulation {
    Simulation::new(
        s,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 0.1,
        },
        Settings {
            backend,
            dt: 0.5,
            ..Settings::default()
        },
    )
    .unwrap()
}

// Count directed pairs in an independent fixed cube of image indices.
// More than one replica of a real pair falls inside this radius.
fn rdf_reference(s: &System, width: f64, bins: usize) -> Vec<f64> {
    let mut g = vec![0.; bins];
    let lattice = s.cell.vectors();
    for (i, p) in s.positions.iter().enumerate() {
        for (j, q) in s.positions.iter().enumerate() {
            if i == j {
                continue;
            }
            for a in -5..=5 {
                for b in -5..=5 {
                    for c in -5..=5 {
                        let r2 = (0..3)
                            .map(|k| {
                                (p[k] - q[k]
                                    + a as f64 * lattice[0][k]
                                    + b as f64 * lattice[1][k]
                                    + c as f64 * lattice[2][k])
                                    .powi(2)
                            })
                            .sum::<f64>();
                        if let Some(x) = g.get_mut((r2.sqrt() / width) as usize) {
                            *x += 1.;
                        }
                    }
                }
            }
        }
    }
    let n = s.positions.len() as f64;
    for (i, x) in g.iter_mut().enumerate() {
        let volume = |j| 4. * std::f64::consts::PI * (j as f64 * width).powi(3) / 3.;
        *x /= n * (n - 1.) * (volume(i + 1) - volume(i)) / s.cell.volume();
    }
    g
}

#[test]
fn rdf_matches_explicit_images_and_averages_per_frame() {
    let s = System::new(
        Cell::new([[3., 0., 0.], [1.4, 3.8, 0.], [-0.8, 0.3, 4.]]).unwrap(),
        ["Ar"; 3],
        vec![[0.25, 0.75, 0.5], [2.91, 0.9, 0.2], [6.8, -2.35, 3.2]],
    )
    .unwrap();
    let mut md = gas(s, common::required_cuda().unwrap_or(Backend::Portable));
    let mut rdf = Measurement::new(
        Analysis::Rdf {
            bins: 12,
            cutoff: 6.,
        },
        &md,
    )
    .unwrap();
    let a = rdf_reference(md.system(), 0.5, 12);
    assert!(rdf.reading().is_none());
    for (&x, &y) in rdf.sample(&md).unwrap().values.iter().zip(&a) {
        close(x, y, 1e-13, 1e-13);
    }
    md.advance(2).unwrap();
    md.insert(Atom::new("C", [1.9, 1.3, 1.2]).unwrap()).unwrap();
    let b = rdf_reference(md.system(), 0.5, 12);
    let result = rdf.sample(&md).unwrap();
    assert_eq!(result.samples, 2);
    for (i, &x) in result.values.iter().enumerate() {
        close(x, (a[i] + b[i]) / 2., 1e-13, 1e-13);
    }
}

#[test]
fn ballistic_msd_and_einstein_coefficient_follow_ids_across_faces() {
    let mut s = System::new(
        Cell::orthorhombic([10.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[0.; 3], [9., 2., 0.]],
    )
    .unwrap();
    s.ids = vec![55, -34];
    s.velocities[1] = [3., 4., 0.];
    let mut md = gas(s, common::required_cuda().unwrap_or(Backend::Portable));
    let mut msd = Measurement::new(Analysis::Msd, &md).unwrap();
    let mut diffusion = Measurement::new(Analysis::Diffusion, &md).unwrap();
    md.advance(2).unwrap();
    assert_eq!(msd.sample(&md).unwrap().values, [12.5]);
    close(
        diffusion.sample(&md).unwrap().values[0],
        12.5 / 6.,
        1e-14,
        0.,
    );
    let id = md.insert(Atom::new("Ar", [1., 7., 6.]).unwrap()).unwrap();
    md.delete(55).unwrap();
    md.advance(4).unwrap();
    assert_eq!(md.system().ids, [-34, id]);
    assert_eq!(msd.sample(&md).unwrap().values, [225.]);
    assert_eq!(msd.reading().unwrap().atoms, 1);
    assert_eq!(diffusion.sample(&md).unwrap().values, [12.5]);
    md.delete(-34).unwrap();
    assert_eq!(msd.sample(&md).unwrap().lag, 0.);
    assert_eq!(diffusion.sample(&md).unwrap().values, [0.]);
}

#[test]
fn constant_shear_integrates_exactly_and_membership_breaks_correlation() {
    // A force-free gas with a known kinetic tensor. In SI units Pxy = m vx vy / V.
    for backend in backends() {
        let mut s =
            System::new(Cell::orthorhombic([20.; 3]).unwrap(), ["Ar"], vec![[0.; 3]]).unwrap();
        s.velocities[0] = [0.02, 0.03, 0.];
        let volume = 8e-27;
        let stress = (s.masses[0] * 1.660_539_068_92e-27) * 2000. * 3000. / volume;
        let slope = volume * stress * stress / (3. * 1.380_649e-23 * 200.);
        let mut md = gas(s, backend);
        let mut eta = Measurement::new(Analysis::Viscosity { temperature: 200. }, &md).unwrap();
        for n in [2, 3, 7, 1] {
            md.advance(n).unwrap();
            let x = eta.sample(&md).unwrap();
            close(x.values[0], slope * md.time() * 1e-15, 1e-21, 1e-12);
        }
        let id = md.insert(Atom::new("Ne", [10.; 3]).unwrap()).unwrap();
        md.delete(id).unwrap();
        md.advance(1).unwrap();
        let x = eta.sample(&md).unwrap();
        assert_eq!((x.lag, x.values[0]), (0., 0.));
        md.advance(4).unwrap();
        close(
            eta.sample(&md).unwrap().values[0],
            slope * 2e-15,
            1e-21,
            1e-12,
        );
    }
}

#[test]
fn oblique_dimer_shear_includes_configurational_stress() {
    let s = System::new(
        Cell::orthorhombic([20.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[0.; 3], [3., 2., 0.]],
    )
    .unwrap();
    let [lj, _] = common::laws();
    let mut md = Simulation::new(
        s,
        lj,
        Settings {
            backend: common::required_cuda().unwrap_or_default(),
            ..Settings::default()
        },
    )
    .unwrap();
    let stress = |md: &Simulation| {
        let s = md.system();
        let kinetic = s
            .velocities
            .iter()
            .zip(&s.masses)
            .map(|(v, m)| v[0] * v[1] * m * MASS_VELOCITY_TO_EV)
            .sum::<f64>();
        kinetic + (s.positions[1][0] - s.positions[0][0]) * md.forces()[1][1]
    };
    let first = stress(&md);
    let mut eta = Measurement::new(Analysis::Viscosity { temperature: 25. }, &md).unwrap();
    md.advance(1).unwrap();
    let expected = 0.5 * first * (first + stress(&md)) / (3. * 8000. * KB * 25.) * 1.602_176_634e-4;
    close(eta.sample(&md).unwrap().values[0], expected, 1e-22, 1e-12);
}

#[test]
fn no_measurement_can_observe_a_failed_verlet_step() {
    for backend in backends() {
        let mut s = System::new(
            Cell::orthorhombic([40.; 3]).unwrap(),
            ["Ar"; 2],
            vec![[0.; 3], [10., 0., 0.]],
        )
        .unwrap();
        s.velocities[1][0] = -10.;
        let mut md = Simulation::new(
            s,
            Potential::LennardJones {
                epsilon: 0.01032,
                sigma: 3.405,
                cutoff: 8.5,
            },
            Settings {
                backend,
                ..Settings::default()
            },
        )
        .unwrap();
        let types = [
            Analysis::Msd,
            Analysis::Rdf {
                bins: 64,
                cutoff: 8.5,
            },
            Analysis::Diffusion,
            Analysis::Viscosity { temperature: 35. },
        ];
        let mut measurements = types.map(|a| Measurement::new(a, &md).unwrap());
        for measurement in &mut measurements {
            measurement.sample(&md).unwrap();
        }

        // Rejected trials and errors before the step starts are recoverable.
        assert!(md.advance(u64::MAX).is_err());
        assert!(md.delete(42).is_err());
        assert!(md.set_temperature_ramp(100., 1.).is_err());
        assert!(md.insert(Atom::new("Ar", [0.; 3]).unwrap()).is_err());
        assert_eq!(
            md.trial(rusty_md::Edit::Delete(1), |_| false).unwrap(),
            None
        );
        for measurement in &mut measurements {
            assert_eq!(measurement.sample(&md).unwrap().samples, 2);
            Measurement::new(measurement.analysis(), &md).unwrap();
        }

        let mut unsampled = types.map(|a| Measurement::new(a, &md).unwrap());
        assert!(md.advance(1).is_err());
        assert_eq!(md.step(), 0);
        assert!(md.sample().is_none());
        for measurement in measurements.iter_mut().chain(&mut unsampled) {
            let previous = measurement.reading().cloned();
            let kind = measurement.analysis();
            assert!(measurement.sample(&md).is_err(), "{backend:?} {kind:?}");
            assert_eq!(measurement.reading(), previous.as_ref());
            assert!(Measurement::new(kind, &md).is_err());
        }
    }
}

#[test]
fn masked_rdf_packets_match_direct_images_on_reused_independent_and_dense_lists() {
    use rusty_md::spatial::{Group, Selection};
    // A dense cluster forces repeated shell hits, an incomplete packet and
    // selected/unselected owners in the same vector, even in the large cell.
    let points: Vec<_> = (0..35)
        .map(|i| {
            [
                0.75 * (i % 5) as f64,
                0.5 * (i / 5 % 4) as f64,
                0.25 * (i / 20) as f64,
            ]
        })
        .collect();
    let selected = |i: usize| i % 4 != 1;
    for side in [6., 48.] {
        let cell = Cell::new([[side, 0., 0.], [1.5, side, 0.], [-0.75, 1., -side]]).unwrap();
        let subsystem: Vec<_> = points
            .iter()
            .enumerate()
            .filter(|(i, _)| selected(*i))
            .map(|(_, p)| *p)
            .collect();
        let expected = rdf_reference(
            &System::new(cell, vec!["Ar"; subsystem.len()], subsystem).unwrap(),
            0.25,
            28,
        );
        for backend in backends() {
            for cutoff in [1., 7.] {
                let species = (0..points.len()).map(|i| if selected(i) { "Ar" } else { "C" });
                let md = Simulation::new(
                    System::new(cell, species, points.clone()).unwrap(),
                    Potential::LennardJones {
                        epsilon: 0.,
                        sigma: 1.,
                        cutoff,
                    },
                    Settings {
                        backend,
                        workers: common::workers_for(backend, 4),
                        ..Settings::default()
                    },
                )
                .unwrap();
                let mut rdf = Measurement::for_group(
                    Analysis::Rdf {
                        bins: 28,
                        cutoff: 7.,
                    },
                    &md,
                    Group::dynamic(Selection::Element("Ar".into())),
                )
                .unwrap();
                for (&a, &b) in rdf.sample(&md).unwrap().values.iter().zip(&expected) {
                    close(a, b, 1e-13, 1e-12);
                }
            }
        }
    }
}

#[test]
fn masked_reductions_follow_reordered_signed_ids_and_reentering_members() {
    use rusty_md::spatial::{Group, Selection};
    for backend in backends() {
        let n = 39;
        let mut s = System::new(
            Cell::orthorhombic([200.; 3]).unwrap(),
            vec!["Ar"; n],
            (0..n).map(|i| [3. * i as f64, 0., 0.]).collect(),
        )
        .unwrap();
        for i in 0..n {
            s.ids[i] = (i * 13 % 41) as i64 - 28;
            s.masses[i] = 4. + i as f64;
            s.velocities[i] = [(i as f64 - 7.) * 0.001, 0.007, -0.003];
        }
        let origin = s.clone();
        let mut md = gas(s, backend);
        let selected = Group::live(|state| {
            Ok(Selection::Ids(
                state
                    .system()
                    .ids
                    .iter()
                    .copied()
                    .filter(|id| {
                        id.rem_euclid(5) != 0 && (state.step().is_multiple_of(2) || id % 2 == 0)
                    })
                    .collect(),
            ))
        });
        let selected = if matches!(backend, Backend::Cuda(_)) {
            assert!(selected.ids(md.spatial().unwrap()).is_err());
            // Use the fixture's entire signed ID range, including the next
            // insertion. The live part changes the cohort every other step.
            let ids = |even: bool| {
                Group::dynamic(Selection::Ids(
                    (-28..=13)
                        .filter(|id| id % 5 != 0 && (!even || id % 2 == 0))
                        .collect(),
                ))
            };
            md.group_expression(
                "group pairs or (group rest and mass > (1000 * (step % 2)) amu)",
                &[("pairs", ids(true)), ("rest", ids(false))],
                &[],
            )
            .unwrap()
        } else {
            selected
        };
        let mut msd = Measurement::for_group(Analysis::Msd, &md, selected.clone()).unwrap();
        let mut diffusion =
            Measurement::for_group(Analysis::Diffusion, &md, selected.clone()).unwrap();
        let mut viscosity =
            Measurement::new(Analysis::Viscosity { temperature: 75. }, &md).unwrap();
        for step in 1..=6 {
            md.advance(1).unwrap();
            if step == 3 {
                md.delete(-15).unwrap();
                md.delete(-2).unwrap();
                md.insert(Atom::new("Ar", [150., 1., 0.]).unwrap()).unwrap();
            }
            let ids = selected.ids(md.spatial().unwrap()).unwrap();
            let speed2 = |v: &[f64; 3]| v.iter().map(|u| u * u).sum::<f64>();
            let members: Vec<_> = origin
                .ids
                .iter()
                .enumerate()
                .filter(|(_, id)| ids.contains(id))
                .collect();
            let expected = members
                .iter()
                .map(|&(i, _)| speed2(&origin.velocities[i]))
                .sum::<f64>()
                / members.len() as f64
                * md.time().powi(2);
            let value = msd.sample(&md).unwrap();
            assert_eq!(value.atoms, members.len());
            close(value.values[0], expected, 1e-14, 1e-12);
            close(
                diffusion.sample(&md).unwrap().values[0],
                expected / (6. * md.time()),
                1e-14,
                1e-12,
            );
            let kinetic = members
                .iter()
                .map(|&(i, _)| origin.masses[i] * speed2(&origin.velocities[i]))
                .sum::<f64>()
                * 0.5
                * MASS_VELOCITY_TO_EV;
            close(
                selected.kinetic(md.spatial().unwrap()).unwrap(),
                kinetic,
                1e-14,
                1e-12,
            );

            let s = md.system();
            let stress2 = [(0, 1), (0, 2), (1, 2)]
                .into_iter()
                .map(|(i, j)| {
                    (s.masses
                        .iter()
                        .zip(&s.velocities)
                        .map(|(&m, v)| m * v[i] * v[j])
                        .sum::<f64>()
                        * MASS_VELOCITY_TO_EV)
                        .powi(2)
                })
                .sum::<f64>();
            let r = viscosity.sample(&md).unwrap();
            close(
                r.values[0],
                r.lag * 1.602_176_634e-4 * stress2 / (3. * s.cell.volume() * KB * 75.),
                1e-20,
                1e-12,
            );
        }
    }
}

#[test]
fn failed_selected_sample_keeps_last_reading_and_history() -> rusty_md::Result<()> {
    let mut system = System::new(
        Cell::orthorhombic([160.; 3])?,
        ["Ar"; 41],
        (0..41).map(|i| [3. * i as f64, 0., 0.]).collect(),
    )?;
    system.ids.reverse();
    for (i, velocity) in system.velocities.iter_mut().enumerate() {
        *velocity = [(i as f64 + 1.) / 4096., 0.005, -0.003];
    }
    for backend in backends() {
        for kind in [
            Analysis::Msd,
            Analysis::Diffusion,
            Analysis::Viscosity { temperature: 75. },
            Analysis::Rdf {
                bins: 1,
                cutoff: 5.,
            },
        ] {
            let mut md = gas(system.clone(), backend);
            let selected = md.group_expression("mass > (1000 * (step == 2)) amu", &[], &[])?;
            let mut sample = Measurement::for_group(kind, &md, selected.clone())?;
            let mut reference = Measurement::for_group(kind, &md, selected)?;
            md.advance(1)?;
            let first = sample.sample(&md)?.clone();
            assert_ne!(first.values, [0.]);
            assert_eq!(reference.sample(&md)?, &first);
            md.advance(1)?;
            let error = sample.sample(&md).unwrap_err();
            assert!(error.to_string().contains("empty group"), "{error}");
            assert_eq!(sample.reading(), Some(&first));
            md.advance(1)?;
            let current = sample.sample(&md)?;
            assert_eq!(current, reference.sample(&md)?);
            assert_eq!((current.samples, current.atoms, current.time), (2, 41, 1.5));
            assert_eq!(current.integer, None);
        }
    }
    Ok(())
}

#[test]
fn rdf_rejects_nonfinite_normalization_even_with_no_contacts() {
    for backend in backends() {
        let s = System::new(
            Cell::orthorhombic([40.; 3]).unwrap(),
            ["Ar"; 2],
            vec![[0.; 3], [3.; 3]],
        )
        .unwrap();
        let md = gas(s, backend);
        let mut rdf = Measurement::new(
            Analysis::Rdf {
                bins: 1,
                cutoff: 1e-105,
            },
            &md,
        )
        .unwrap();
        let error = rdf.sample(&md).unwrap_err();
        assert!(error.to_string().contains("non-finite analysis"), "{error}");
        assert!(rdf.reading().is_none());
    }
}
