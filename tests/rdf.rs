//! Exercise list reuse, independent linked cells and the periodic slab
//! search against a direct sum over a deliberately oversized image box.
mod common;
use common::{backends, close};
use rusty_md::{
    Analysis, Atom, Backend, Cell, Measurement, Nep4, Potential, Sampling, Settings, Simulation,
    System,
};

fn pairs(radius: f64) -> Potential {
    Potential::Morse {
        depth: 0.,
        alpha: 1.,
        equilibrium: 1.,
        cutoff: radius,
    }
}

fn simulation(
    system: System,
    potential: Potential,
    backend: Backend,
    workers: usize,
) -> Simulation {
    Simulation::new(
        system,
        potential,
        Settings {
            backend,
            workers: common::workers_for(backend, workers),
            dt: 0.1,
            skin: 0.5,
            sampling: Sampling::None,
            ..Settings::default()
        },
    )
    .unwrap()
}

// Test systems below stay within 0.1 cell of the primary cell. The
// height of every cell exceeds half its largest RDF cutoff.
fn exhaustive(s: &System, bins: usize, cutoff: f64) -> Vec<f64> {
    let h = s.cell.vectors();
    let mut counts = vec![0_u64; bins];
    let mut images = Vec::new();
    for a in -3..=3 {
        for b in -3..=3 {
            for c in -3..=3 {
                images.push(std::array::from_fn::<_, 3, _>(|k| {
                    a as f64 * h[0][k] + b as f64 * h[1][k] + c as f64 * h[2][k]
                }));
            }
        }
    }
    for (i, p) in s.positions.iter().enumerate() {
        for q in &s.positions[..i] {
            for image in &images {
                let d2 = (0..3)
                    .map(|k| (p[k] - q[k] + image[k]).powi(2))
                    .sum::<f64>();
                if d2 < cutoff * cutoff {
                    let k = (d2.sqrt() * bins as f64 / cutoff) as usize;
                    counts[k] += 1;
                }
            }
        }
    }
    let sphere = |k| (4. / 3.) * std::f64::consts::PI * (k as f64 * cutoff / bins as f64).powi(3);
    let n = s.positions.len() as f64;
    let density = n * (n - 1.) / (2. * s.cell.volume());
    counts
        .iter()
        .enumerate()
        .map(|(i, &count)| count as f64 / ((sphere(i + 1) - sphere(i)) * density))
        .collect()
}

fn cloud(side: f64, tilted: bool) -> System {
    let cell = if tilted {
        Cell::new([
            [side, 0., 0.],
            [0.2 * side, side, 0.],
            [-0.3 * side, 0.12 * side, side],
        ])
        .unwrap()
    } else {
        Cell::orthorhombic([side; 3]).unwrap()
    };
    let mut seed = 739u64;
    let positions = (0..132)
        .map(|_| {
            cell.cartesian(std::array::from_fn(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 11) as f64 / (1_u64 << 53) as f64) - 0.01
            }))
        })
        .collect();
    let mut s = System::new(cell, ["Ar"; 132], positions).unwrap();
    s.thermalize(100., 15).unwrap();
    // Cross a cell face while retaining the list.
    s.positions[0] = [0.001, 1.1, 0.];
    s.velocities[0] = [-0.03, 0., 0.];
    s
}

#[test]
fn periodic_histograms_with_growth_drift_and_list_reuse_match_exhaustive_frames() {
    for (side, tilt, force, cutoff, bins) in [
        (10., false, 7., 7., 100),
        (10., true, 7., 5.2, 90),
        (28., true, 2., 5., 37),
        (10., true, 3., 11., 137),
        (20., false, 2., 9.1, 1),
    ] {
        let s = cloud(side, tilt);
        let mut frames = Vec::new();
        for backend in backends() {
            for workers in [1, 2, 4] {
                let mut md = simulation(s.clone(), pairs(force), backend, workers);
                let mut m = Measurement::new(Analysis::Rdf { bins, cutoff }, &md).unwrap();
                let mut sum = vec![0.; bins];
                for frame in 0..5 {
                    match frame {
                        1 => md.advance(4).unwrap(),
                        2 => {
                            md.delete(2).unwrap();
                        }
                        3 => {
                            md.insert(Atom::new("C", [0.01, 0.02, 0.03]).unwrap())
                                .unwrap();
                        }
                        4 => md.advance(120).unwrap(),
                        _ => (),
                    }
                    if frame == frames.len() {
                        frames.push(exhaustive(md.system(), bins, cutoff));
                    }
                    let before = md.statistics();
                    let f = md.forces().to_vec();
                    let r = m.sample(&md).unwrap();
                    assert_eq!(r.atoms, md.system().ids.len());
                    assert_eq!(r.samples, frame as u64 + 1);
                    for i in 0..bins {
                        sum[i] += frames[frame][i];
                        close(r.values[i], sum[i] / r.samples as f64, 1e-13, 1e-12);
                    }
                    assert_eq!(before, md.statistics());
                    assert_eq!(f, md.forces());
                }
            }
        }
    }
}

#[test]
fn a_large_species_cutoff_and_the_skin_do_not_guarantee_coverage() {
    let model = Nep4::read("tests/fixtures/angular/nep.txt").unwrap();
    let system = System::new(
        Cell::orthorhombic([24.; 3]).unwrap(),
        ["C", "Y", "C"],
        vec![[0.; 3], [0., 12., 0.], [5., 0., 0.]],
    )
    .unwrap();
    let expected = exhaustive(&system, 64, 5.5);
    assert_eq!(expected.iter().filter(|&&v| v > 0.).count(), 1);
    for backend in backends() {
        let md = simulation(system.clone(), model.clone().into(), backend, 3);
        assert_eq!(md.statistics().buffered_entries, 0);
        let mut m = Measurement::new(
            Analysis::Rdf {
                bins: 64,
                cutoff: 5.5,
            },
            &md,
        )
        .unwrap();
        for (&v, &x) in m.sample(&md).unwrap().values.iter().zip(&expected) {
            close(v, x, 1e-13, 1e-13);
        }
    }
}

#[test]
fn grouped_and_worker_local_nep_lists_contribute_one_image_per_unordered_pair() {
    // Exercise uniform-radius tags independently of the variable-range tests.
    let model: Nep4 = include_str!("fixtures/angular/nep.txt")
        .replacen("cutoff 5.3 4.4 6 4.9 5.6 3.9 4.1 3.1", "cutoff 5.3 4.4", 1)
        .parse()
        .unwrap();
    let system = System::read_xyz("tests/fixtures/angular/model.xyz")
        .unwrap()
        .replicate([3, 3, 2])
        .unwrap();
    for backend in backends() {
        let mut s = system.clone();
        s.thermalize(80., 315).unwrap();
        let mut md = simulation(s, model.clone().into(), backend, 4);
        md.advance(2).unwrap();
        let mut m = Measurement::new(
            Analysis::Rdf {
                bins: 38,
                cutoff: 4.,
            },
            &md,
        )
        .unwrap();
        let expected = exhaustive(md.system(), 38, 4.);
        for (&v, &x) in m.sample(&md).unwrap().values.iter().zip(&expected) {
            close(v, x, 1e-13, 1e-13);
        }
    }
}

#[test]
fn all_images_of_distinct_atoms_but_no_self_images_in_small_cells() {
    for backend in backends() {
        let s = System::new(
            Cell::orthorhombic([4.; 3]).unwrap(),
            ["Ar"; 2],
            vec![[0.; 3], [1.23, 1.11, 1.75]],
        )
        .unwrap();
        let expected = exhaustive(&s, 70, 7.);
        for force in [3., 7., 8.] {
            let md = simulation(s.clone(), pairs(force), backend, 3);
            let mut m = Measurement::new(
                Analysis::Rdf {
                    bins: 70,
                    cutoff: 7.,
                },
                &md,
            )
            .unwrap();
            for (&v, &x) in m.sample(&md).unwrap().values.iter().zip(&expected) {
                close(v, x, 1e-13, 1e-13);
            }
        }
    }
}

#[test]
fn diagonal_image_corners_keep_ties_and_replay_only_ambiguous_bins() {
    let Some(backend) = common::required_cuda() else {
        return;
    };
    for sign in [1., -1.] {
        let cell = Cell::new([[8. * sign, 0., 0.], [0., 8., 0.], [0., 0., 8.]]).unwrap();
        let sample = |x, y, bins| {
            let state = System::new(cell, ["Ar"; 2], vec![x, y]).unwrap();
            let md = simulation(state, pairs(1.), backend, 1);
            let mut rdf = Measurement::new(
                Analysis::Rdf {
                    bins,
                    cutoff: bins as f64,
                },
                &md,
            )
            .unwrap();
            rdf.sample(&md).unwrap().values.clone()
        };
        // All eight closest images sit strictly inside the same shell.
        let all = sample([0.; 3], [4.; 3], 7);
        assert_eq!(all[..6], [0.; 6]);
        let factor = 512. / (4. * std::f64::consts::PI / 3.);
        close(all[6], 8. * factor / 127., 1e-13, 1e-13);
        // At d=2 the near image enters bin two while the opposite
        // image leaves the histogram. Translation can round away one
        // ULP of d. Cross the bound on the short enumeration as well.
        for shift in [-8., -7., 0., 6., 7.] {
            for d in [2_f64.next_down(), 2., 2_f64.next_up()] {
                let values = sample([-d, 0., 0.], [8. * shift, 0., 0.], 6);
                for (i, &v) in values.iter().enumerate() {
                    let hit = i == d as usize || (i == 5 && d > 2.);
                    let norm = (3 * i * (i + 1) + 1) as f64;
                    close(v, if hit { factor / norm } else { 0. }, 1e-13, 1e-13);
                }
            }
        }
    }
}

#[test]
fn indexed_rdf_preserves_shells_after_reordering_and_edits() -> rusty_md::Result<()> {
    use rusty_md::spatial::{Group, Selection};
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    // Each dimer lies in its own column. Separate partners in the
    // input so a warp packs sparse words, including the final word.
    const PAIRS: usize = 24 * 24;
    let distances = [
        2_f64.next_down(),
        2.,
        2_f64.next_up(),
        8_f64.next_down(),
        8.,
        8_f64.next_up(),
        3.75,
        4.,
    ];
    let periods = [0., 1., -1., 7., -7., 8., -8., 4095., -4096., 4097., -4097.];
    let selected = |j: usize| j == 0 || !j.is_multiple_of(5);
    for sign in [1., -1.] {
        let cell = Cell::new([[sign * 64., 0., 0.], [0., 768., 0.], [0., 0., 768.]])?;
        let species = (0..2 * PAIRS).map(|i| if selected(i % PAIRS) { "C" } else { "Ar" });
        let positions = (0..2 * PAIRS)
            .map(|i| {
                let j = i % PAIRS;
                let x = if i < PAIRS {
                    -distances[j % distances.len()]
                } else {
                    64. * periods[j % periods.len()]
                };
                [x, 32. * (j % 24) as f64, 32. * (j / 24) as f64]
            })
            .collect();
        let mut state = System::new(cell, species, positions)?;
        let first = state.ids[0];
        let mut atom = Atom::new("C", state.positions[0])?;
        atom.velocity = [0., 1., 0.];
        state.velocities.fill(atom.velocity);
        let mut md = simulation(state, pairs(1.), backend, 1);
        let group = Group::dynamic(Selection::Element("C".into()));
        let mut sample = Measurement::for_group(
            Analysis::Rdf {
                bins: 8,
                cutoff: 8.,
            },
            &md,
            group,
        )?;
        let mut listed = Measurement::new(
            Analysis::Rdf {
                bins: 2,
                cutoff: 1.,
            },
            &md,
        )?;
        let mut totals = [0.; 8];
        for event in 0..4 {
            match event {
                1 => md.delete(first)?,
                2 => {
                    md.insert(atom.clone())?;
                }
                3 => md.advance(6)?,
                _ => {}
            }
            let mut counts = [0; 8];
            for j in 0..PAIRS {
                let d = distances[j % distances.len()];
                if selected(j) && !(event == 1 && j == 0) && d < 8. {
                    counts[d as usize] += 1;
                }
            }
            let n = 2 * (0..PAIRS).filter(|&j| selected(j)).count() - usize::from(event == 1);
            let norm =
                2. * cell.volume() / ((n * (n - 1)) as f64 * (4. * std::f64::consts::PI / 3.));
            let r = sample.sample(&md)?;
            assert_eq!(r.atoms, n);
            assert_eq!(r.samples, event + 1);
            for i in 0..8 {
                totals[i] += counts[i] as f64 * norm / (3 * i * (i + 1) + 1) as f64;
                close(r.values[i], totals[i] / r.samples as f64, 1e-13, 1e-13);
            }
            assert_eq!(listed.sample(&md)?.values, [0.; 2]);
            assert_eq!(md.try_statistics()?.buffered_entries, 0);
        }
    }
    Ok(())
}

#[test]
fn half_open_shells_at_and_one_ulp_around_exact_edges() {
    // At 5.25 A the old floor(sqrt(r2) * (68 / 7)) produced 50.
    for backend in backends() {
        for (side, force) in [(20., 7.), (20., 1.), (40., 1.)] {
            for (edge, k) in [(1.75_f64, 17_usize), (3.5, 34), (5.25, 51), (7., 68)] {
                for (d, bin) in [(edge.next_down(), k - 1), (edge, k), (edge.next_up(), k)] {
                    let s = System::new(
                        Cell::orthorhombic([side; 3]).unwrap(),
                        ["Ar"; 2],
                        vec![[0.; 3], [d, 0., 0.]],
                    )
                    .unwrap();
                    let md = simulation(s, pairs(force), backend, 1);
                    let mut m = Measurement::new(
                        Analysis::Rdf {
                            bins: 68,
                            cutoff: 7.,
                        },
                        &md,
                    )
                    .unwrap();
                    for (i, &v) in m.sample(&md).unwrap().values.iter().enumerate() {
                        assert_eq!(
                            v > 0.,
                            i == bin,
                            "{backend:?}, side {side}, cutoff {force}, d={d:?}, bin {i}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn shell_predicate_resolves_rounded_norms_and_image_cancellation() {
    // A component too small to affect the rounded sum of squares still
    // puts the distance strictly beyond 5. The other cases use a periodic
    // image to put the distance just below, on, or above an internal edge.
    for backend in backends() {
        for force in [1., 9.] {
            for (p, q, bin) in [
                ([0.; 3], [3., 4., 0.], 5),
                ([0.; 3], [3., 4_f64.next_down(), 0.], 4),
                ([0.; 3], [3., 4., 1e-50], 5),
                ([0.; 3], [15., 0., 0.], 5),
                ([0.; 3], [15_f64.next_up(), 0., 0.], 4),
                ([0.; 3], [15_f64.next_down(), 0., 0.], 5),
                (
                    [20. * 2_f64.powi(36), 0., 0.],
                    [15_f64.next_up(), 0., 0.],
                    4,
                ),
                ([20. * 2_f64.powi(36), 0., 0.], [15., 0., 0.], 5),
            ] {
                let s = System::new(Cell::orthorhombic([20.; 3]).unwrap(), ["Ar"; 2], vec![p, q])
                    .unwrap();
                let md = simulation(s, pairs(force), backend, 1);
                let mut m = Measurement::new(
                    Analysis::Rdf {
                        bins: 9,
                        cutoff: 9.,
                    },
                    &md,
                )
                .unwrap();
                let occupied: Vec<_> = m
                    .sample(&md)
                    .unwrap()
                    .values
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v > 0.)
                    .map(|(i, _)| i)
                    .collect();
                assert_eq!(occupied, [bin], "{backend:?} force={force} {p:?}, {q:?}");
            }
        }
    }
}

#[test]
fn selected_histograms_preserve_thermostats_placement_and_neighbor_history() -> rusty_md::Result<()>
{
    use rusty_md::spatial::{Comparison, Group, Insertion, Region, Selection};

    let mut system = System::read_xyz("tests/fixtures/synthetic/models/triclinic/Ar_108.xyz")?;
    system.thermalize(35., 4815)?;
    let mut insert = Insertion::new("Ar", Region::block([2.; 3], [12.; 3])?, 124)?;
    insert.temperature = Some(35.);
    insert.avoid.push((Group::dynamic(Selection::All), 2.1));
    for backend in backends() {
        for ensemble in common::ensembles().into_iter().skip(1) {
            let start = || {
                Simulation::new(
                    system.clone(),
                    Potential::Morse {
                        depth: 0.0108,
                        alpha: 1.55,
                        equilibrium: 3.8,
                        cutoff: 4.25,
                    },
                    Settings {
                        backend,
                        workers: common::workers_for(backend, 4),
                        ensemble,
                        skin: 0.25,
                        sampling: Sampling::Full(1),
                        ..Settings::default()
                    },
                )
            };
            let (mut measured, mut control) = (start()?, start()?);
            // Reuse, independent linked cells and image slabs. More than
            // one batch of colliding lanes, odd and even row counts.
            let group = Group::dynamic(Selection::Id(Comparison::Gt, 19));
            let mut rdfs = [(1, 4.2), (23, 5.), (95, 10.1)].map(|(bins, cutoff)| {
                let m = Measurement::for_group(
                    Analysis::Rdf { bins, cutoff },
                    &measured,
                    group.clone(),
                )
                .unwrap();
                (m, cutoff, vec![0.; bins])
            });
            for (event, steps) in [0, 3, 0, 0, 70, 0, 37].into_iter().enumerate() {
                for md in [&mut measured, &mut control] {
                    md.advance(steps)?;
                    if event == 3 {
                        md.delete(25)?;
                    }
                }
                if event == 2 || event == 5 {
                    assert_eq!(
                        measured.insert_in(&insert, event as u64)?,
                        control.insert_in(&insert, event as u64)?
                    );
                }
                let s = measured.system();
                let positions: Vec<_> = s
                    .ids
                    .iter()
                    .zip(&s.positions)
                    .filter_map(|(&id, &p)| (id > 19).then_some(p))
                    .collect();
                let selected = System::new(s.cell, vec!["Ar"; positions.len()], positions)?;
                let before = measured.statistics();
                for (rdf, cutoff, sum) in &mut rdfs {
                    let reference = exhaustive(&selected, sum.len(), *cutoff);
                    let reading = rdf.sample(&measured)?;
                    assert_eq!(reading.atoms, selected.ids.len());
                    assert_eq!(reading.samples, event as u64 + 1);
                    for ((total, v), &value) in sum.iter_mut().zip(reference).zip(&reading.values) {
                        *total += v;
                        close(value, *total / reading.samples as f64, 1e-12, 1e-12);
                    }
                }
                assert_eq!(before, measured.statistics());
                assert_eq!(measured.system(), control.system());
                assert_eq!(measured.sample(), control.sample());
                assert_eq!(measured.forces(), control.forces());
                let other = control.statistics();
                assert_eq!(before.neighbor_builds, other.neighbor_builds);
                assert_eq!(before.buffered_entries, other.buffered_entries);
                assert_eq!(before.active_workers, other.active_workers);
                assert_eq!(before.force_evaluations, other.force_evaluations);
            }
        }
    }
    Ok(())
}

#[test]
fn failed_rdf_normalization_preserves_the_published_sample_and_history() {
    for backend in backends() {
        // For three atoms the shell factor fits in f64. For two it
        // overflows, even though no pair lies inside this tiny radius.
        let s = System::new(
            Cell::orthorhombic([100.; 3]).unwrap(),
            ["Ar"; 3],
            vec![[0.; 3], [5.; 3], [10.; 3]],
        )
        .unwrap();
        let mut md = simulation(
            s,
            Potential::LennardJones {
                epsilon: 0.,
                sigma: 1.,
                cutoff: 2.,
            },
            backend,
            2,
        );
        let kind = Analysis::Rdf {
            bins: 1,
            cutoff: 1e-101,
        };
        let mut m = Measurement::new(kind, &md).unwrap();
        let mut clean = Measurement::new(kind, &md).unwrap();
        let first = clean.sample(&md).unwrap().clone();
        assert_eq!(*m.sample(&md).unwrap(), first);
        md.advance(1).unwrap();
        md.delete(3).unwrap();
        let mut fresh = Measurement::new(kind, &md).unwrap();
        for probe in [&mut m, &mut fresh] {
            let error = probe.sample(&md).unwrap_err();
            assert!(error.to_string().contains("non-finite analysis"), "{error}");
        }
        assert_eq!(m.reading(), Some(&first));
        assert!(fresh.reading().is_none());
        md.advance(1).unwrap();
        md.insert(Atom::new("Ar", [10.; 3]).unwrap()).unwrap();
        assert_eq!(m.sample(&md).unwrap(), clean.sample(&md).unwrap());
        assert_eq!(m.reading().unwrap().samples, 2);
        assert_eq!(fresh.sample(&md).unwrap().samples, 1);
    }
}

#[test]
fn rdf_failure_in_one_bin_does_not_change_the_other_bins() {
    // At N=4, three near neighbours in shell zero give a finite
    // contribution. Removing the shell-one atom makes that bin overflow.
    let width = 1e-101;
    for backend in backends() {
        let near = [0.25 * width, 0., 0.];
        let s = System::new(
            Cell::orthorhombic([100.; 3]).unwrap(),
            ["Ar"; 4],
            vec![[0.; 3], near, [0., 0.25 * width, 0.], [1.5 * width, 0., 0.]],
        )
        .unwrap();
        let mut md = simulation(s, pairs(2.), backend, 2);
        let kind = Analysis::Rdf {
            bins: 259,
            cutoff: 259. * width,
        };
        let mut m = Measurement::new(kind, &md).unwrap();
        let mut clean = Measurement::new(kind, &md).unwrap();
        let first = clean.sample(&md).unwrap().clone();
        assert!(first.values[0] > 1e308);
        assert_eq!(*m.sample(&md).unwrap(), first);
        md.delete(4).unwrap();
        assert!(m.sample(&md).is_err());
        assert_eq!(m.reading(), Some(&first));
        md.insert(Atom::new("Ar", [5.; 3]).unwrap()).unwrap();
        let recovered = m.sample(&md).unwrap();
        assert!(first.values[1] > 0.);
        assert_eq!(recovered.values[1], 0.5 * first.values[1]);
        assert_eq!(recovered, clean.sample(&md).unwrap());
    }
}
