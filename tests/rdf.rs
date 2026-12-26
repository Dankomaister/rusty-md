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
            workers,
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
    // Uniform radii enable grouped edges in the AVX-512 NEP kernel.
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
