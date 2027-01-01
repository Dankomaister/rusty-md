mod common;
use common::*;
use rusty_md::{Cell, Potential, Settings, Simulation, System, Tensor, Vec3};

fn energy_and_derivative(model: &Potential, r: f64) -> (f64, f64) {
    match *model {
        Potential::LennardJones { cutoff, .. } | Potential::Morse { cutoff, .. } if r < cutoff => {
            untruncated(model, r)
        }
        _ => (0., 0.),
    }
}

fn untruncated(model: &Potential, r: f64) -> (f64, f64) {
    match *model {
        Potential::LennardJones { epsilon, sigma, .. } => {
            let rep = (sigma / r).powi(12);
            let att = (sigma / r).powi(6);
            (
                4. * epsilon * (rep - att),
                4. * epsilon * (-12. * rep + 6. * att) / r,
            )
        }
        Potential::Morse {
            depth,
            alpha,
            equilibrium,
            ..
        } => {
            let x = -alpha * (r - equilibrium);
            (
                depth * ((2. * x).exp() - 2. * x.exp()),
                2. * alpha * depth * (x.exp() - (2. * x).exp()),
            )
        }
        _ => (0., 0.),
    }
}

// Direct full ordered-pair sum, with no minimum-image convention, list,
// Newton scatter, or shared production math. Two layers suffice here.
fn exhaustive(s: &System, model: &Potential) -> (f64, Vec<Vec3>, Tensor) {
    let mut u = 0.;
    let mut w = [[0.; 3]; 3];
    let mut f = vec![[0.; 3]; s.positions.len()];
    let h = s.cell.vectors();
    for ix in -2..=2 {
        for iy in -2..=2 {
            for iz in -2..=2 {
                let t: Vec3 = std::array::from_fn(|k| {
                    ix as f64 * h[0][k] + iy as f64 * h[1][k] + iz as f64 * h[2][k]
                });
                for (i, a) in s.positions.iter().enumerate() {
                    for (j, b) in s.positions.iter().enumerate() {
                        if i == j && [ix, iy, iz] == [0; 3] {
                            continue;
                        }
                        let d: Vec3 = std::array::from_fn(|k| b[k] - a[k] + t[k]);
                        let r = (d[0].powi(2) + d[1].powi(2) + d[2].powi(2)).sqrt();
                        let (e, deriv) = energy_and_derivative(model, r);
                        u += 0.5 * e;
                        for b in 0..3 {
                            let force = deriv * d[b] / r;
                            f[i][b] += force;
                            for a in 0..3 {
                                w[a][b] -= 0.5 * d[a] * force;
                            }
                        }
                    }
                }
            }
        }
    }
    (u, f, w)
}

#[test]
fn periodic_pair_references_and_derivatives() {
    let mut single = System::new(
        Cell::new([[4., 0.3, 0.2], [0.2, 5., 0.3], [0.2, 0., 4.7]]).unwrap(),
        ["Ar"],
        vec![[8.2, 9., 0.1]],
    )
    .unwrap();
    single.velocities[0] = [0.01; 3];
    for s in [argon(), single] {
        for law in laws() {
            let (u, f, w) = exhaustive(&s, &law);
            for backend in backends() {
                for &workers in worker_counts(backend, &[1, 3, 7]) {
                    let sim = Simulation::new(
                        s.clone(),
                        law.clone(),
                        Settings {
                            workers,
                            backend,
                            ..Settings::default()
                        },
                    )
                    .unwrap();
                    let sample = sim.sample().unwrap();
                    close(sample.potential.unwrap(), u, 5e-13, 5e-13);
                    for (&a, b) in sim.forces().iter().flatten().zip(f.iter().flatten()) {
                        close(a, *b, 2e-13, 2e-13);
                    }
                    for (&a, b) in sample
                        .virial
                        .unwrap()
                        .iter()
                        .flatten()
                        .zip(w.iter().flatten())
                    {
                        close(a, *b, 5e-13, 5e-13);
                    }
                }
                check_derivatives(&s, law.clone(), backend, &[0, s.positions.len() - 1], 4e-8);
            }
        }
    }
}
#[test]
fn exact_unshifted_cutoff_and_crossing_energy_jump() {
    for law in laws() {
        for backend in backends() {
            for r in [8.499999, 8.5, 8.500001] {
                let s = System::new(
                    Cell::orthorhombic([40.; 3]).unwrap(),
                    ["Ar"; 2],
                    vec![[0.; 3], [r, 0., 0.]],
                )
                .unwrap();
                let sim = Simulation::new(
                    s,
                    law.clone(),
                    Settings {
                        backend,
                        ..Settings::default()
                    },
                )
                .unwrap();
                let (u, d) = energy_and_derivative(&law, r);
                close(sim.sample().unwrap().potential.unwrap(), u, 1e-18, 1e-12);
                close(sim.forces()[0][0], d, 1e-18, 1e-12);
                if r >= 8.5 {
                    assert_eq!(sim.forces(), &[[0.; 3]; 2]);
                }
            }
            let mut s = System::new(
                Cell::orthorhombic([40.; 3]).unwrap(),
                ["Ar"; 2],
                vec![[0.; 3], [8.49999, 0., 0.]],
            )
            .unwrap();
            s.velocities[1][0] = 0.002;
            let mut sim = Simulation::new(
                s,
                law.clone(),
                Settings {
                    dt: 0.01,
                    backend,
                    ..Settings::default()
                },
            )
            .unwrap();
            let e0 = sim.sample().unwrap().total_energy().unwrap();
            sim.advance(1).unwrap();
            let e1 = sim.sample().unwrap().total_energy().unwrap();
            close(
                e1 - e0,
                -energy_and_derivative(&law, 8.5 - 1e-12).0,
                1e-12,
                1e-8,
            );
        }
    }
}

#[test]
fn independently_stepped_dimer() {
    for law in laws() {
        let mut s = System::new(
            Cell::orthorhombic([60.; 3]).unwrap(),
            ["Ar", "Ne"],
            vec![[0.; 3], [3.62, 0., 0.]],
        )
        .unwrap();
        s.velocities[0][0] = 0.0007;
        let dt = 1.3;
        for backend in backends() {
            let mut sim = Simulation::new(
                s.clone(),
                law.clone(),
                Settings {
                    backend,
                    dt,
                    ..Settings::default()
                },
            )
            .unwrap();
            let mut p = [0., 3.62];
            let mut v = [0.0007, 0.];
            let acc = |p: [f64; 2]| {
                let d = energy_and_derivative(&law, p[1] - p[0]).1;
                // SI eV/Å divided by kg, converted to Å/fs².
                let a = d * 1.602176634e-19 * 1e10 / 1.66053906892e-27 * 1e-20;
                [a / s.masses[0], -a / s.masses[1]]
            };
            for _ in 0..200 {
                let old = acc(p);
                for i in 0..2 {
                    p[i] += dt * v[i] + 0.5 * dt * dt * old[i];
                }
                let new = acc(p);
                for i in 0..2 {
                    v[i] += 0.5 * dt * (old[i] + new[i]);
                }
                sim.advance(1).unwrap();
                for i in 0..2 {
                    close(sim.system().positions[i][0], p[i], 1e-12, 1e-12);
                    close(sim.system().velocities[i][0], v[i], 1e-14, 1e-12);
                }
            }
        }
    }
}

// These test inputs (including 0.01) are exactly representable in units
// of 2^-60 Å. Use signed fixed-point arithmetic on the supplied binary64
// values, rounding once after subtracting the lattice translation.
const UNIT: f64 = (1_u64 << 60) as f64;
fn units(x: f64) -> i128 {
    let n = (x * UNIT) as i128;
    assert_eq!(n as f64 / UNIT, x);
    n
}

fn endpoint_delta(x: f64, y: f64) -> f64 {
    (units(y) - units(x) - units(40.)) as f64 / UNIT
}

#[test]
fn noninteger_lattice_translations_preserve_strict_and_inclusive_endpoints() {
    // All differences except the x component cancel exactly. Keep the
    // computed image endpoints and the two adjacent doubles in each
    // direction. The exact separations are on the physical or list cutoff.
    let h = [[39.1, 0., 0.], [1.7, 51.25, 0.], [-4.2, 0., -55.5]];
    let cell = Cell::new(h).unwrap();
    // In particular, 3 * 39.1 rounds up. Using this rounded product
    // alone includes an exactly 8.5 Å neighbor in the physical force.
    for n in [
        [3, 0, 0],
        [5, 0, 0],
        [-7, 2, 0],
        [17, -11, 5],
        [-8237, 15207, -9876],
        [9_480_327, -18_019_713, 211_874],
        [50_023_078_804, -253_128_499, 7_009_516_234],
    ] {
        let t: [i128; 3] = std::array::from_fn(|k| (0..3).map(|a| units(h[a][k]) * n[a]).sum());
        for radius in [8.5, 8.5 + 0.6] {
            for sign in [-1, 1] {
                let gap = [sign * units(radius), 0, 0];
                // Pick the large coordinate, then choose its small partner
                // so their difference minus n·h is exact in fixed point.
                let q: Vec3 = std::array::from_fn(|k| (t[k] + gap[k] + units(1.)) as f64 / UNIT);
                let p: Vec3 = std::array::from_fn(|k| (units(q[k]) - t[k] - gap[k]) as f64 / UNIT);
                for k in 0..3 {
                    assert_eq!(units(q[k]) - units(p[k]) - t[k], gap[k]);
                }
                let ulp = radius.next_up() - radius;
                for x in [p[0] - ulp, p[0], p[0] + ulp] {
                    for y in [q[0].next_down(), q[0], q[0].next_up()] {
                        let delta = (units(y) - units(x) - t[0]) as f64 / UNIT;
                        let a = [x, p[1], p[2]];
                        let b = [y, q[1], q[2]];
                        check_endpoint(cell, [a, b], delta, 0, 1);
                        check_endpoint(cell, [b, a], -delta, 0, 1);
                    }
                }
            }
        }
    }
}

fn periodic_endpoints() -> impl Iterator<Item = (f64, f64)> {
    // 0.01 and 31.51 differ by slightly more than 31.5 in the input
    // representation, although y - x rounds to 31.5. The next example
    // has exactly representable coordinates. In the last two, wrapping
    // just the first coordinate gives 8.5 ± 2 ULP.
    [
        (0.01, 31.51_f64),
        (0.03125, 31.53125),
        (-4.98, 26.52),
        (-4.91, 26.59),
    ]
    .into_iter()
    .flat_map(|(x, y)| [(x, y.next_down()), (x, y), (x, y.next_up())])
}

#[test]
fn periodic_cutoff_uses_a_symmetric_displacement() {
    assert_eq!(endpoint_delta(0.01, 31.51), -8.5_f64.next_down());
    assert_eq!(endpoint_delta(0.03125, 31.53125), -8.5);
    let cell = Cell::orthorhombic([40.; 3]).unwrap();
    for (x, y) in periodic_endpoints() {
        let delta = endpoint_delta(x, y);
        for workers in [1, 2] {
            let [a, b] = [[x, 0., 0.], [y, 0., 0.]];
            check_endpoint(cell, [a, b], delta, 0, workers);
            check_endpoint(cell, [b, a], -delta, 0, workers);
        }
    }
}

fn check_endpoint(cell: Cell, p: [Vec3; 2], delta: f64, axis: usize, workers: usize) {
    let r = delta.abs();
    let s = System::new(cell, ["Ar"; 2], p.to_vec()).unwrap();
    for law in laws() {
        let (energy, du) = energy_and_derivative(&law, r);
        for backend in backends() {
            for skin in [0., 0.6] {
                let sim = Simulation::new(
                    s.clone(),
                    law.clone(),
                    Settings {
                        backend,
                        workers: common::workers_for(backend, workers),
                        skin,
                        ..Settings::default()
                    },
                )
                .unwrap();
                assert_eq!(sim.statistics().buffered_entries > 0, r <= 8.5 + skin);
                close(
                    sim.sample().unwrap().potential.unwrap(),
                    energy,
                    1e-18,
                    1e-12,
                );
                let f = du * delta.signum();
                close(sim.forces()[0][axis], f, 1e-18, 1e-12);
                close(sim.forces()[1][axis], -f, 1e-18, 1e-12);
                assert_eq!(
                    sim.forces()[0][axis],
                    -sim.forces()[1][axis],
                    "{backend:?} at {p:?}, delta {delta:?}, skin {skin}"
                );
            }
        }
    }
}

#[test]
fn translating_pair_crosses_the_boundary_at_fixed_cutoff() {
    // All coordinates and motions are exact binary fractions. A boundary
    // crossing must not create even a one-step interaction at the cutoff.
    let mut system = System::new(
        Cell::orthorhombic([40.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[39.875, 0., 0.], [8.375, 0., 0.]],
    )
    .unwrap();
    system.velocities.fill([0.0625, 0., 0.]);
    for backend in backends() {
        for law in laws() {
            for skin in [0., 1.] {
                let mut sim = Simulation::new(
                    system.clone(),
                    law.clone(),
                    Settings {
                        skin,
                        backend,
                        workers: common::workers_for(backend, 2),
                        ..Settings::default()
                    },
                )
                .unwrap();
                sim.run(700, |frame| {
                    assert_eq!(frame.forces, &[[0.; 3]; 2]);
                    assert_eq!(frame.sample.potential, Some(0.));
                })
                .unwrap();
                assert!(sim.statistics().neighbor_builds > 1);
            }
        }
    }
}

#[test]
fn bin_roundoff_does_not_drop_a_pair_just_inside_the_cutoff() {
    // At 4096 cells, the fractional part of 40964 / 10 rounds up
    // enough to cross the nominal bin boundary. The Cartesian
    // coordinates, their wrapping and the near-cutoff gap are exact.
    let law = Potential::LennardJones {
        epsilon: 0.031,
        sigma: 1.6,
        cutoff: 2.,
    };
    for backend in backends() {
        for x in [2.0_f64.next_down(), 2., 2.0_f64.next_up()] {
            let s = System::new(
                Cell::orthorhombic([10., 2., 2.]).unwrap(),
                ["Ar"; 2],
                vec![[x, 0., 0.], [40964., 0., 0.]],
            )
            .unwrap();
            let sim = Simulation::new(
                s,
                law.clone(),
                Settings {
                    backend,
                    skin: 0.,
                    workers: common::workers_for(backend, 2),
                    ..Settings::default()
                },
            )
            .unwrap();
            let (u, du) = energy_and_derivative(&law, 4. - x);
            close(sim.sample().unwrap().potential.unwrap(), u, 1e-16, 5e-14);
            close(sim.forces()[0][0], du, 1e-16, 5e-14);
            close(sim.forces()[1][0], -du, 1e-16, 5e-14);
        }
    }
}

#[test]
fn cutoff_after_independent_lattice_translations() {
    // The short cell vector lies on a different axis in each test.
    // The other two give a tilted, left-handed cell and keep all
    // other replicas out of range.
    for axis in 0..3 {
        let mut h = [[40., 0., 0.], [8., 54., 0.], [2., -3., -50.]];
        for row in &mut h {
            row.rotate_right(axis);
        }
        let cell = Cell::new(h).unwrap();
        for images in [1., 2., 3., 1024., 16384.] {
            for side in [-1., 1.] {
                let gap: f64 = 40. * images + side * 8.5;
                let ulp = gap.next_up() - gap;
                for i in 1..=8 {
                    // Offset the pair by an odd number of ULPs. The
                    // difference is exact even when wrapping is inexact.
                    let x = -0.5 * f64::from(i) + f64::from(2 * i + 1) * ulp;
                    let y = x + gap;
                    assert_eq!((y - 40. * images) - x, side * 8.5);
                    for z in [y.next_down(), y, y.next_up()] {
                        let delta = side * 8.5 + (z - y);
                        let mut p = [[0.; 3]; 2];
                        p[0][axis] = x;
                        p[1][axis] = z;
                        check_endpoint(cell, p, delta, axis, 1);
                        p.reverse();
                        check_endpoint(cell, p, -delta, axis, 1);
                    }
                }
            }
        }
    }
}

#[test]
fn irregular_cells_and_pair_parameter_sweep() {
    // All fractional coordinates are internal. The smallest face height
    // exceeds 5 Å so the exhaustive reference's two image layers suffice.
    let cell = Cell::new([[8.5, 0.1, 0.2], [-2.1, 8.2, 0.], [1., 0.4, -5.8]]).unwrap();
    let p = (0..18)
        .map(|k| {
            let v = |offset| 0.014 * f64::sin(5.3 * f64::from(k + offset));
            cell.cartesian([
                (f64::from(k % 3) + 0.4) / 3. + v(0),
                (f64::from(k / 3 % 3) + 0.6) / 3. + v(1),
                (f64::from(k / 9) + 0.3) / 2. + v(2),
            ])
        })
        .collect();
    let system = System::new(cell, ["Ne"; 18], p).unwrap();
    for (i, cutoff) in [1.1, 2.77, 3.8, 5.25, 8.9, 8.3].into_iter().enumerate() {
        let depth = [0.1, 0.008, 0.22, 0.077, 0.31, 0.][i];
        let parameter = i as f64;
        for law in [
            Potential::LennardJones {
                epsilon: depth,
                sigma: 2. + 0.14 * parameter,
                cutoff,
            },
            Potential::Morse {
                depth,
                alpha: 0.21 + 0.63 * parameter,
                equilibrium: 2.86 - 0.1 * parameter,
                cutoff,
            },
        ] {
            let (u, f, w) = exhaustive(&system, &law);
            for backend in backends() {
                for (skin, workers) in [(0., 1), (0.37, 3), (3.1, 7)] {
                    let sim = Simulation::new(
                        system.clone(),
                        law.clone(),
                        Settings {
                            backend,
                            workers: common::workers_for(backend, workers),
                            skin,
                            ..Settings::default()
                        },
                    )
                    .unwrap();
                    let sample = sim.sample().unwrap();
                    close(sample.potential.unwrap(), u, 5e-13, 5e-13);
                    for (&a, &b) in sim.forces().iter().flatten().zip(f.iter().flatten()) {
                        close(a, b, 2e-13, 2e-13);
                    }
                    for (&a, &b) in sample
                        .virial
                        .unwrap()
                        .iter()
                        .flatten()
                        .zip(w.iter().flatten())
                    {
                        close(a, b, 5e-13, 5e-13);
                    }
                }
            }
        }
    }
}

#[test]
fn periodic_borderline_forces_with_worker_local_images() {
    // Widely spaced copies of the asymmetric-rounding dimer. Enough
    // independent work to distribute them across multiple workers.
    for law in laws() {
        for backend in backends() {
            for ((x, y), drift) in periodic_endpoints().flat_map(|p| [(p, 0.), (p, 0.015625)]) {
                let mut s = System::new(
                    Cell::orthorhombic([40.; 3]).unwrap(),
                    ["Ar"; 2],
                    vec![[x, 0., 0.], [y, 0., 0.]],
                )
                .unwrap()
                .replicate([1, 10, 10])
                .unwrap();
                // Check at the build and after moving each second endpoint
                // from outside the cutoff without rebuilding the list.
                for j in (1..s.positions.len()).step_by(2) {
                    s.positions[j][0] -= drift;
                    s.velocities[j][0] = drift;
                }
                let mut sim = Simulation::new(
                    s,
                    law.clone(),
                    Settings {
                        backend,
                        workers: common::workers_for(backend, 4),
                        ..Settings::default()
                    },
                )
                .unwrap();
                common::assert_active(backend, sim.statistics().active_workers);
                if drift > 0. {
                    assert_eq!(sim.sample().unwrap().potential, Some(0.));
                    sim.advance(1).unwrap();
                }
                assert_eq!(sim.system().positions[1][0], y);
                assert_eq!(sim.statistics().neighbor_builds, 1);
                let (u, du) = energy_and_derivative(&law, -endpoint_delta(x, y));
                close(
                    sim.sample().unwrap().potential.unwrap(),
                    100. * u,
                    1e-16,
                    1e-12,
                );
                for pair in sim.forces().as_chunks::<2>().0 {
                    close(pair[0][0], -du, 1e-18, 1e-12);
                    close(pair[1][0], du, 1e-18, 1e-12);
                }
            }
        }
    }
}

#[test]
fn bulk_nve_accounts_for_unshifted_cutoff_jumps() {
    // At this radius in this cubic cell there is at most one interacting
    // image per pair. Count the pairs directly, independently of the list.
    const R: f64 = 6.7;
    let mut crystal = System::read_xyz(common::data("models/orthorhombic/Ar_108.xyz")).unwrap();
    crystal.thermalize(57., 2390).unwrap();
    let side = crystal.cell.vectors()[0][0];
    assert!(2. * R < side);
    let count = |s: &System| {
        let mut inside = 0i64;
        for (i, p) in s.positions.iter().enumerate() {
            for q in &s.positions[..i] {
                let r2: f64 = p
                    .iter()
                    .zip(q)
                    .map(|(x, y)| {
                        let d = x - y;
                        (d - side * (d / side).round()).powi(2)
                    })
                    .sum();
                inside += i64::from(r2 < R * R);
            }
        }
        inside
    };
    let initial = count(&crystal);
    for mut law in laws() {
        let edge = energy_and_derivative(&law, R).0;
        match &mut law {
            Potential::LennardJones { cutoff, .. } | Potential::Morse { cutoff, .. } => *cutoff = R,
            _ => unreachable!(),
        }
        for backend in backends() {
            for &workers in worker_counts(backend, &[1, 4]) {
                let mut previous = f64::INFINITY;
                for substeps in [1, 2] {
                    let mut sim = Simulation::new(
                        crystal.clone(),
                        law.clone(),
                        Settings {
                            dt: 1. / substeps as f64,
                            sampling: rusty_md::Sampling::Energy(5 * substeps),
                            workers,
                            backend,
                            ..Settings::default()
                        },
                    )
                    .unwrap();
                    let e0 = sim.sample().unwrap().total_energy().unwrap();
                    let (mut raw, mut corrected) = (0f64, 0f64);
                    sim.run(600 * substeps, |f| {
                        let drift = f.sample.total_energy().unwrap() - e0;
                        let jumps = (count(f.system) - initial) as f64 * edge;
                        raw = raw.max(drift.abs());
                        corrected = corrected.max((drift - jumps).abs());
                    })
                    .unwrap();
                    eprintln!(
                        "bulk {law:?} {backend:?} ×{workers} dt={} raw {raw:e} corrected {corrected:e}",
                        sim.settings().dt
                    );
                    assert!(raw > 0.01);
                    assert!(corrected < 5e-5);
                    assert!(corrected < 0.001 * raw);
                    assert!(corrected < 0.8 * previous);
                    previous = corrected;
                }
            }
        }
    }
}

#[test]
fn common_and_canceling_translations_preserve_the_cutoff() {
    // When wrapped separately, the first two pairs round to opposite
    // sides of 8.5. The third pair acquires a cancelling ghost shift.
    for left in [-16.48_f64, -16.49, -7.94] {
        let right = left + 8.5;
        assert_eq!(right - left, 8.5);
        for x in [left.next_down(), left, left.next_up()] {
            for law in laws() {
                // Near -7.94 a single ULP becomes half an ULP at 8.5.
                // Compare exact fixed-point inputs before rounding the gap.
                let gap = units(right) - units(x);
                let (u, du) = if gap < units(8.5) {
                    untruncated(&law, right - x)
                } else {
                    (0., 0.)
                };
                for backend in backends() {
                    for skin in [0., 0.6] {
                        for &workers in worker_counts(backend, &[1, 4]) {
                            // With skin, move to the test distance on
                            // the next step without rebuilding the list.
                            let dx = if skin == 0. { 0. } else { 0.015625 };
                            let mut s = System::new(
                                Cell::orthorhombic([40.; 3]).unwrap(),
                                ["Ar"; 2],
                                vec![[x - dx, 0., 0.], [right, 0., 0.]],
                            )
                            .unwrap()
                            .replicate([1, 8, 8])
                            .unwrap();
                            for v in s.velocities.iter_mut().step_by(2) {
                                v[0] = dx;
                            }
                            let mut sim = Simulation::new(
                                s,
                                law.clone(),
                                Settings {
                                    backend,
                                    workers,
                                    skin,
                                    ..Settings::default()
                                },
                            )
                            .unwrap();
                            if skin > 0. {
                                sim.advance(1).unwrap();
                                assert_eq!(sim.system().positions[0][0], x);
                                assert_eq!(sim.statistics().neighbor_builds, 1);
                            }
                            if gap == units(8.5) {
                                assert!(sim.statistics().buffered_entries >= 64);
                            }
                            close(
                                sim.sample().unwrap().potential.unwrap(),
                                64. * u,
                                1e-16,
                                1e-12,
                            );
                            for pair in sim.forces().as_chunks::<2>().0 {
                                close(pair[0][0], du, 1e-18, 1e-12);
                                close(pair[1][0], -du, 1e-18, 1e-12);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn mixed_packet_boundaries_in_a_tilted_cell() {
    // All unshifted sites are within 5 Å of the origin. Every nonzero
    // lattice translation is >=20 Å long, so only one image of a pair
    // can contribute. Deliberately store some sites in different cells.
    let cell = Cell::new([[24., 0., 0.], [4., 20., 0.], [2., -3., 20.]]).unwrap();
    let unit = (1_u64 << 52) as f64;
    let fixed = |x: f64| {
        let n = (x * unit) as i128;
        assert_eq!(n as f64 / unit, x);
        n
    };
    for list in [false, true] {
        let k: f64 = if list { 1_000_000_018. } else { 1_000_000_002. } / 1_073_741_824.;
        let [a, b, c] = [3. * k, 4. * k, 5. * k];
        let skin = 0.5;
        let cutoff = if list { c - skin } else { c };
        let raw = [
            [0.; 3],
            [a, b, 0.],
            [-a.next_up(), b, 0.],
            [a.next_down(), -b, 0.],
            [-a, -b, 0.],
            [0., a, b],
            [0., -a, b],
            [0., a, -b],
            [0., -a, -b],
            [b, 0., a],
            [-b, 0., a],
            [b, 0., -a],
            [-b, 0., -a],
            [c, 0., 0.],
            [0., -c, 0.],
            [0., 0., c],
            [0., 0., -2.25],
        ];
        for n in 8..=raw.len() {
            let mut xyz = Vec::new();
            let mut points = Vec::new();
            for (i, &p) in raw[..n].iter().enumerate() {
                let t = if i >= 5 {
                    cell.vectors()[i % 3]
                } else {
                    [0.; 3]
                };
                let q: Vec3 = std::array::from_fn(|j| t[j] + p[j]);
                points.push([0, 1, 2].map(|j| fixed(q[j]) - fixed(t[j])));
                xyz.push(q);
            }
            let system = System::new(cell, vec!["Ar"; n], xyz).unwrap();
            for law in [
                Potential::LennardJones {
                    epsilon: 1.,
                    sigma: 2.,
                    cutoff,
                },
                Potential::Morse {
                    depth: 1.,
                    alpha: 1.,
                    equilibrium: 3.,
                    cutoff,
                },
            ] {
                let mut count = 0;
                let mut u = 0.;
                let mut w = [[0.; 3]; 3];
                let mut forces = vec![[0.; 3]; n];
                for (i, p) in points.iter().enumerate() {
                    for (j, q) in points.iter().enumerate() {
                        if i == j {
                            continue;
                        }
                        let d = [0, 1, 2].map(|k| q[k] - p[k]);
                        let square = d.iter().map(|x| x * x).sum::<i128>();
                        count += usize::from(square <= (fixed(cutoff) + fixed(skin)).pow(2));
                        if square >= fixed(cutoff).pow(2) {
                            continue;
                        }
                        let r = (square as f64).sqrt() / unit;
                        let (e, deriv) = untruncated(&law, r);
                        let v = d.map(|x| x as f64 / unit);
                        u += 0.5 * e;
                        for (b, &z) in v.iter().enumerate() {
                            let g = deriv * z / r;
                            forces[i][b] += g;
                            for (a, &x) in v.iter().enumerate() {
                                w[a][b] -= 0.5 * x * g;
                            }
                        }
                    }
                }
                for backend in backends() {
                    for &workers in worker_counts(backend, &[1, 3]) {
                        let sim = Simulation::new(
                            system.clone(),
                            law.clone(),
                            Settings {
                                backend,
                                workers,
                                skin,
                                ..Settings::default()
                            },
                        )
                        .unwrap();
                        let expected = if backend == rusty_md::Backend::Portable {
                            count / 2
                        } else {
                            count
                        };
                        assert_eq!(sim.statistics().buffered_entries, expected);
                        let sample = sim.sample().unwrap();
                        close(sample.potential.unwrap(), u, 5e-13, 5e-13);
                        for (x, y) in sim.forces().iter().flatten().zip(forces.iter().flatten()) {
                            close(*x, *y, 2e-13, 2e-13);
                        }
                        for (x, y) in sample
                            .virial
                            .unwrap()
                            .iter()
                            .flatten()
                            .zip(w.iter().flatten())
                        {
                            close(*x, *y, 5e-13, 5e-13);
                        }
                    }
                }
            }
        }
    }
}

/// Independent dimers approach across an x face, pass and separate.
/// In a half list the later atoms can have empty rows but nonzero forces.
#[test]
fn sparse_rows_enter_and_leave_the_buffer() {
    const N: usize = 96;
    let cell = Cell::new([[30., 0., 0.], [6., 180., 0.], [2., 12., 140.]]).unwrap();
    let mut pos = vec![[0.; 3]; 2 * N];
    for i in 0..N {
        let y = 15. * (i % 12) as f64;
        let z = 15. * (i / 12) as f64;
        let gap = if i < 80 && i % 4 != 3 { 3.9 } else { 7.3 };
        pos[i] = [24., y, z];
        pos[N + i] = [0.25, y + gap, z];
    }
    let mut s = System::new(cell, ["Ar"; 2 * N], pos).unwrap();
    s.velocities[..N].fill([0.05, 0., 0.]);
    for mut law in laws() {
        match &mut law {
            Potential::LennardJones { cutoff, .. } | Potential::Morse { cutoff, .. } => {
                *cutoff = 5.
            }
            _ => unreachable!(),
        }
        for backend in backends() {
            for &workers in worker_counts(backend, &[1, 8]) {
                let opts = Settings {
                    backend,
                    workers,
                    ..Settings::default()
                };
                let mut sim = Simulation::new(s.clone(), law.clone(), opts).unwrap();
                for step in [0, 55, 85, 120, 121, 160, 201, 241, 250] {
                    sim.advance(step - sim.step()).unwrap();
                    let p = &sim.system().positions;
                    let f = sim.forces();
                    let mut u = 0.;
                    let mut w = [[0.; 3]; 3];
                    for i in 0..N {
                        let j = N + i;
                        let mut d: Vec3 = std::array::from_fn(|k| p[j][k] - p[i][k]);
                        d[0] += 30.;
                        let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
                        let (e, deriv) = energy_and_derivative(&law, r);
                        u += e;
                        for b in 0..3 {
                            let force = deriv * d[b] / r;
                            close(f[i][b], force, 3e-15, 2e-13);
                            close(f[j][b], -force, 3e-15, 2e-13);
                            for a in 0..3 {
                                w[a][b] -= d[a] * force;
                            }
                        }
                    }
                    let sample = sim.sample().unwrap();
                    close(sample.potential.unwrap(), u, 5e-14, 5e-13);
                    for (a, b) in sample
                        .virial
                        .unwrap()
                        .iter()
                        .flatten()
                        .zip(w.iter().flatten())
                    {
                        close(*a, *b, 5e-14, 5e-13);
                    }
                    assert_eq!(
                        sim.statistics().buffered_entries > 0,
                        (55..=201).contains(&step)
                    );
                    assert_eq!(u != 0., (85..=160).contains(&step));
                    if u == 0. {
                        assert_eq!(f, &[[0.; 3]; 2 * N]);
                        assert_eq!(sample.potential, Some(0.));
                        assert_eq!(sample.virial, Some([[0.; 3]; 3]));
                    }
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86_64", feature = "cuda"))]
#[test]
fn exclusive_force_rows_cover_every_center_between_builds() {
    use rusty_md::Backend;
    let Some(backend) = required_or_available(Backend::Avx512) else {
        return;
    };
    let many = std::env::var_os("RMD_MANY_WORKERS").is_some();
    let workers = if many { 33 } else { 5 };
    let repeats = if many { [2, 2, 1] } else { [1; 3] };
    let mut system = System::read_xyz(common::data("models/triclinic/Ar_500.xyz"))
        .unwrap()
        .replicate(repeats)
        .unwrap();
    system.thermalize(37., 9557).unwrap();
    for law in laws() {
        for skin in [0.08, 0.6] {
            let start = |backend, workers| {
                Simulation::new(
                    system.clone(),
                    law.clone(),
                    Settings {
                        workers: workers_for(backend, workers),
                        skin,
                        backend,
                        ..Settings::default()
                    },
                )
                .unwrap()
            };
            let mut serial = start(single_device(backend), 1);
            let mut parallel = start(backend, workers);
            for step in 0..=32 {
                if step != 0 {
                    serial.advance(1).unwrap();
                    parallel.advance(1).unwrap();
                }
                // Independent full rows have exactly the same addition
                // order at any worker or device count, even after repartitioning.
                assert_eq!(parallel.forces(), serial.forces());
                assert_eq!(parallel.system().velocities, serial.system().velocities);
                let active = match backend {
                    Backend::Cuda(d) => d.ordinals().count(),
                    _ => workers,
                };
                assert_eq!(parallel.statistics().active_workers, active);
                assert_eq!(
                    parallel.statistics().neighbor_builds,
                    serial.statistics().neighbor_builds
                );
                let a = serial.sample().unwrap();
                let b = parallel.sample().unwrap();
                close(a.potential.unwrap(), b.potential.unwrap(), 2e-10, 5e-13);
                for (x, y) in a
                    .virial
                    .unwrap()
                    .into_iter()
                    .flatten()
                    .zip(b.virial.unwrap().into_iter().flatten())
                {
                    close(x, y, 2e-10, 5e-13);
                }
            }
            if skin == 0.08 {
                assert!(parallel.statistics().neighbor_builds > 1);
            }
            assert!(parallel.statistics().neighbor_builds < 32);
        }
    }
}

// Exact recovery must address the proper output row, including when a
// helper owns only a nonzero-offset subrange of the final forces.
#[test]
fn parallel_force_rows_at_strict_cutoffs_and_near_contact() {
    let k: f64 = 1_000_000_002. / 1_073_741_824.;
    let cutoff = 5. * k;
    let lj = Potential::LennardJones {
        epsilon: 1.,
        sigma: 3.,
        cutoff,
    };
    let morse = Potential::Morse {
        depth: 1.,
        alpha: 1.,
        equilibrium: 3.,
        cutoff,
    };
    let cell = Cell::orthorhombic([10.1, 1280., 20.]).unwrap();
    for (law, contact) in [(lj, false), (morse.clone(), false), (morse, true)] {
        let positions = (0..128)
            .flat_map(|i| {
                let y = 10. * f64::from(i);
                let x = 3. * k;
                let x = match i % 4 {
                    1 => x,
                    2 => x.next_up(),
                    3 if contact => return [[31., y, 0.], [10.8_f64.next_up(), y, 0.]],
                    _ => x.next_down(),
                };
                [[0., y, 0.], [x, y, 4. * k]]
            })
            .collect();
        let sys = System::new(cell, ["Ar"; 256], positions).unwrap();
        for backend in backends() {
            let start = |backend, workers| {
                Simulation::new(
                    sys.clone(),
                    law.clone(),
                    Settings {
                        backend,
                        workers: common::workers_for(backend, workers),
                        skin: 0.5,
                        dt: 0.01,
                        ..Settings::default()
                    },
                )
                .unwrap()
            };
            let mut reference = start(single_device(backend), 1);
            let mut parallel = start(backend, 5);
            for step in 0..=2 {
                if step != 0 {
                    reference.advance(1).unwrap();
                    parallel.advance(1).unwrap();
                }
                common::assert_active(backend, parallel.statistics().active_workers);
                assert_eq!(parallel.statistics().neighbor_builds, 1);
                assert_eq!(reference.forces(), parallel.forces());
                for (i, pair) in parallel.forces().as_chunks::<2>().0.iter().enumerate() {
                    let [a, b] = *pair;
                    assert_eq!(a, b.map(|f| -f));
                    match i % 4 {
                        1 | 2 => assert_eq!(a, [0.; 3]),
                        3 if contact => assert!(a[0] < 0.),
                        _ => assert!(a[0] > 0.),
                    }
                }
                let a = reference.sample().unwrap();
                let b = parallel.sample().unwrap();
                close(b.potential.unwrap(), a.potential.unwrap(), 5e-13, 5e-13);
                for (x, y) in b
                    .virial
                    .unwrap()
                    .into_iter()
                    .flatten()
                    .zip(a.virial.unwrap().into_iter().flatten())
                {
                    close(x, y, 5e-13, 5e-13);
                }
            }
        }
    }
}

// Across a periodic face in a tilted box the first dimer closes by half
// the skin. A nonzero residual whose square vanishes must survive
// compaction, even as the other dimers reach or enter their cutoff.
#[test]
fn sparse_periodic_contact_mixed_with_active_and_cutoff_rows() {
    const N: usize = 180;
    let cell = Cell::new([[10.1, 0., 0.], [4., 540., 0.], [-1.5, 2., 18.]]).unwrap();
    let law = Potential::Morse {
        depth: 1.,
        alpha: 1.,
        equilibrium: 3.,
        cutoff: 0.125,
    };
    for backend in backends() {
        for pairs in [9, 56] {
            for k in [0., f64::from_bits(1), 1e-200, 1e-157] {
                let p = (0..N).map(|i| [0., 3. * i as f64, 0.]).collect();
                let mut s = System::new(cell, ["Ar"; N], p).unwrap();
                for i in 0..pairs {
                    let j = N - 1 - i;
                    s.positions[j] = [10.1 + 0.25, 3. * i as f64, 0.];
                    s.velocities[j][0] = if i % 2 == 0 { -0.125 } else { -0.1875 };
                }
                s.positions[N - 1] = [10.1 + 0.25, -3. * k, 4. * k];
                s.velocities[N - 1][0] = -0.25;
                let mut sim = Simulation::new(
                    s,
                    law.clone(),
                    Settings {
                        backend,
                        dt: 1.,
                        workers: common::workers_for(backend, 4),
                        skin: 0.5,
                        ..Settings::default()
                    },
                )
                .unwrap();
                let copies = if backend == rusty_md::Backend::Portable {
                    1
                } else {
                    2
                };
                assert_eq!(sim.statistics().buffered_entries, pairs * copies);
                assert_eq!(sim.sample().unwrap().potential, Some(0.));
                assert!(sim.forces().iter().all(|&f| f == [0.; 3]));
                let result = sim.advance(1);
                assert_eq!(sim.statistics().neighbor_builds, 1);
                if k == 0. {
                    assert!(result.unwrap_err().to_string().contains("overlap"));
                    assert_eq!(sim.statistics().force_evaluations, 1);
                    continue;
                }
                result.unwrap();
                assert_eq!(sim.statistics().force_evaluations, 2);
                let (u, du) = untruncated(&law, 5. * k);
                let (v, dv) = untruncated(&law, 0.0625);
                let active = (pairs / 2) as f64;
                let sample = sim.sample().unwrap();
                close(sample.potential.unwrap(), u + active * v, 0., 2e-14);
                let contact = [0., -0.6 * du, 0.8 * du];
                let mut virial = [0., -3. * k, 4. * k].map(|x| contact.map(|g| -x * g));
                virial[0][0] = -active * 0.0625 * dv;
                for (got, expected) in sample
                    .virial
                    .unwrap()
                    .into_iter()
                    .flatten()
                    .zip(virial.into_iter().flatten())
                {
                    // Allow two subnormal increments for rounding
                    // the products before halving the directed sum.
                    close(got, expected, f64::from_bits(2), 2e-14);
                }
                for i in 0..N / 2 {
                    let expected = match i {
                        0 => contact,
                        _ if i < pairs && i % 2 != 0 => [dv, 0., 0.],
                        _ => [0.; 3],
                    };
                    for (a, e) in expected.into_iter().enumerate() {
                        close(sim.forces()[i][a], e, 0., 2e-14);
                        close(sim.forces()[N - 1 - i][a], -e, 0., 2e-14);
                    }
                }
            }
        }
    }
}

// Even the smallest stored separation can contribute an ordinary
// binary64 virial with a sufficiently steep (but finite) force.
#[test]
fn morse_virial_multiplies_a_subnormal_separation_before_halving() {
    let d = f64::from_bits(1);
    let cell = Cell::orthorhombic([12.; 3]).unwrap();
    let law = Potential::Morse {
        depth: 1e304,
        alpha: 1.,
        equilibrium: 3.,
        cutoff: 4.,
    };
    let (u, du) = untruncated(&law, d);
    let expected = -d * du;
    assert!(expected.is_normal());
    for backend in backends() {
        for sign in [-1., 1.] {
            let sys = System::new(cell, ["Ar"; 2], vec![[0.; 3], [0., d * sign, 0.]]).unwrap();
            let sim = Simulation::new(
                sys,
                law.clone(),
                Settings {
                    backend,
                    ..Settings::default()
                },
            )
            .unwrap();
            let sample = sim.sample().unwrap();
            close(sample.potential.unwrap(), u, 0., 1e-14);
            close(sim.forces()[0][1], sign * du, 0., 1e-14);
            close(sample.virial.unwrap()[1][1], expected, 0., 1e-14);
        }
    }
}

// At the Morse minimum the energy is exactly -depth. Rounding
// each directed half separately can discard the entire well.
#[test]
fn subnormal_half_depths_survive_directed_pair_reduction() {
    let measure = |backend, law: Potential, d| {
        let run = |distribute: bool| {
            let cell = Cell::orthorhombic([12., 384., 12.]).unwrap();
            let mut p: Vec<_> = (0..48).map(|i| [0., 8. * f64::from(i), 0.]).collect();
            p[47] = d;
            if distribute {
                // Add buffered rows beyond the 2 Å physical cutoff so
                // the two active rows go to different AVX-512 workers.
                for (i, p) in p[1..47].iter_mut().enumerate() {
                    p[1] = 8. + 2.25 * i as f64;
                }
            }
            Simulation::new(
                System::new(cell, ["Ar"; 48], p).unwrap(),
                law.clone(),
                Settings {
                    backend,
                    workers: common::workers_for(backend, 4),
                    ..Settings::default()
                },
            )
            .unwrap()
        };
        let single = run(false);
        let full = run(true);
        common::assert_active(backend, full.statistics().active_workers);
        assert_eq!(single.sample(), full.sample());
        assert_eq!(single.forces(), full.forces());
        full
    };
    for backend in backends() {
        // At squared separation 2 the well contributes -7ε/16.
        let lj = Potential::LennardJones {
            epsilon: f64::from_bits(2),
            sigma: 1.,
            cutoff: 2.,
        };
        let sim = measure(backend, lj, [1., 1., 0.]);
        assert_eq!(sim.sample().unwrap().potential, Some(-f64::from_bits(1)));
        for r in [f64::MIN_POSITIVE, 2_f64.next_down(), 1.] {
            for depth in [
                f64::from_bits(1),
                f64::from_bits(3),
                f64::MIN_POSITIVE.next_up(),
            ] {
                let law = Potential::Morse {
                    depth,
                    alpha: 1.,
                    equilibrium: r,
                    cutoff: 2.,
                };
                let sim = measure(backend, law, [r, 0., 0.]);
                assert_eq!(
                    sim.sample().unwrap().potential,
                    Some(-depth),
                    "{backend:?} at {r:e}"
                );
                assert!(sim.forces().iter().all(|&f| f == [0.; 3]));
            }
        }
    }
}

/// A second image of the same owner sits exactly at the unshifted
/// cutoff, then enters it as the first atom crosses a lattice plane.
/// Permute the rows. Changing the number of dimers moves the same
/// geometry between shared sparse, local and dense representations.
#[test]
fn short_rows_with_two_images_of_one_owner() {
    use rusty_md::{Backend, Sampling};
    const N: usize = 64;
    let cell = Cell::new([[9.5, 0., 0.], [1., 1024., 0.], [2., -3., 32.]]).unwrap();
    let index = |i: usize| (19 * i + 5) % N;
    for dimers in [2, 13, 16, 17] {
        let mut p = vec![[0.; 3]; N];
        for i in 0..N {
            p[index(i)] = [9.46875, 16. * i as f64 + 8., 16.];
        }
        let mut s = System::new(cell, ["Ar"; N], p).unwrap();
        // Keep both velocities exactly representable throughout.
        s.masses.fill(1e20);
        for i in 0..dimers {
            let a = index(i);
            let b = index(N - 1 - i);
            s.positions[b] = s.positions[a];
            s.positions[b][0] -= if i == 0 { 5.75 } else { 5. };
            s.velocities[a][0] = 0.03125;
            s.velocities[b][0] = 0.0625;
        }
        for mut law in laws() {
            match &mut law {
                Potential::LennardJones { cutoff, .. } | Potential::Morse { cutoff, .. } => {
                    *cutoff = 5.
                }
                _ => unreachable!(),
            }
            let frames = [0, 1, 2, 3, 7, 8, 9, 24, 25, 27, 30].map(|step| {
                let mut expected = s.clone();
                for (p, v) in expected.positions.iter_mut().zip(&s.velocities) {
                    p[0] += step as f64 * v[0];
                }
                (step, exhaustive(&expected, &law), expected.positions)
            });
            for backend in backends() {
                for &workers in worker_counts(backend, &[1, 8]) {
                    for skin in [0., 0.25] {
                        let opts = Settings {
                            backend,
                            workers,
                            skin,
                            ..Settings::default()
                        };
                        let mut sim = Simulation::new(s.clone(), law.clone(), opts).unwrap();
                        let orientations = if backend == Backend::Portable { 1 } else { 2 };
                        assert_eq!(
                            sim.statistics().buffered_entries,
                            orientations * (2 * dimers - 1)
                        );
                        for &(step, (u, ref f, w), ref p) in &frames {
                            sim.advance(step - sim.step()).unwrap();
                            assert_eq!(&sim.system().positions, p);
                            let interval = if skin == 0. { 1 } else { 3 };
                            assert_eq!(sim.statistics().neighbor_builds, 1 + step / interval);
                            let sample = sim.sample().unwrap();
                            close(sample.potential.unwrap(), u, 5e-14, 2e-13);
                            for (&a, &b) in sim.forces().iter().flatten().zip(f.iter().flatten()) {
                                close(a, b, 3e-15, 2e-13);
                            }
                            for (a, b) in sample
                                .virial
                                .unwrap()
                                .into_iter()
                                .flatten()
                                .zip(w.into_iter().flatten())
                            {
                                close(a, b, 5e-14, 2e-13);
                            }
                        }
                        assert_eq!(
                            sim.statistics().buffered_entries,
                            orientations * (dimers + 1)
                        );
                        let mut quiet = Simulation::new(
                            s.clone(),
                            law.clone(),
                            Settings {
                                sampling: Sampling::None,
                                ..opts
                            },
                        )
                        .unwrap();
                        quiet.advance(sim.step()).unwrap();
                        assert_eq!(quiet.forces(), sim.forces());
                        assert_eq!(quiet.system().positions, sim.system().positions);
                    }
                }
            }
        }
    }
}

// A common translation by 1024 Å costs about 5e-14 Å per bond here.
// The sign is the same across a whole layer. Check the virial at low
// pressure, including when another bond needs an actual periodic image.
#[test]
fn shared_translation_in_a_layer_of_dimers() {
    const L: f64 = 1024.;
    const PAIRS: usize = 96;
    let mut errors = Vec::new();
    for backend in backends() {
        for (law, r) in laws().into_iter().zip([3.82, 3.8]) {
            for (skew, periodic, distant) in [
                (0., false, false),
                (8., false, false),
                (8., true, false),
                (8., true, true),
            ] {
                let cell = Cell::new([[L, 0., 0.], [skew, 144., 0.], [0., 0., 208.]]).unwrap();
                let mut points = Vec::new();
                for i in 0..PAIRS + usize::from(periodic) {
                    let y = 8. + (i % 9) as f64 * 16.;
                    let z = 8. + (i / 9) as f64 * 16.;
                    let x = if i < PAIRS {
                        [-3.5 - r, -3.5]
                    } else {
                        [1.5, L - 2.25]
                    };
                    points.extend(x.map(|x| [x, y, z]));
                }
                if distant {
                    // An unrelated distant atom selects the rebased refresh path.
                    points.push([L * 12_345.5, 0., 0.]);
                }
                let mut initial = System::new(cell, vec!["Ar"; points.len()], points).unwrap();
                initial.velocities.fill([0.01, 0., 0.]);
                for &workers in worker_counts(backend, &[1, 4]) {
                    let mut sim = Simulation::new(
                        initial.clone(),
                        law.clone(),
                        Settings {
                            workers,
                            backend,
                            skin: 0.6,
                            ..Settings::default()
                        },
                    )
                    .unwrap();
                    for step in 0..=2 {
                        if step != 0 {
                            sim.advance(1).unwrap();
                        }
                        let mut u = 0.;
                        let mut w = 0.;
                        if distant {
                            assert_eq!(sim.forces().last(), Some(&[0.; 3]));
                        }
                        for (i, p) in sim.system().positions.as_chunks::<2>().0.iter().enumerate() {
                            // Rows are separated by at least 16 Å in y or z.
                            // For the last pair subtract L before forming dx.
                            let dx = (p[1][0] - if i < PAIRS { 0. } else { L }) - p[0][0];
                            let (e, deriv) = untruncated(&law, dx.abs());
                            let f = dx.signum() * deriv;
                            u += e;
                            w -= f * dx;
                            close(sim.forces()[2 * i][0], f, 2e-13, 2e-13);
                            close(sim.forces()[2 * i + 1][0], -f, 2e-13, 2e-13);
                        }
                        let sample = sim.sample().unwrap();
                        close(sample.potential.unwrap(), u, 5e-13, 5e-13);
                        let delta = (sample.virial.unwrap()[0][0] - w).abs();
                        if !delta.is_finite() || delta > 5e-13 * (1. + w.abs()) {
                            errors.push(format!("{backend:?} r={r} skew={skew} periodic={periodic} distant={distant} workers={workers} step={step} dW={delta:e}"));
                        }
                        assert_eq!(sim.statistics().neighbor_builds, 1);
                    }
                }
            }
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

// The bounding box first fits strictly inside the available vacuum.
// Opposite velocities then bring each dimer together through the x
// face. Reflection at the repulsive wall eventually restores the gap.
#[test]
fn periodic_collisions_between_two_compact_intervals() {
    const N: usize = 11;
    let mut p = Vec::new();
    for i in 0..N {
        p.extend([0.125, 34.375].map(|x| [x, 7. + 14. * i as f64, 10.]));
    }
    let mut initial = System::new(
        Cell::orthorhombic([40., 154., 20.]).unwrap(),
        vec!["Ar"; p.len()],
        p,
    )
    .unwrap();
    for (i, v) in initial.velocities.iter_mut().enumerate() {
        v[0] = if i % 2 == 0 { -0.00535 } else { 0.00535 };
    }
    for mut law in laws() {
        match &mut law {
            Potential::LennardJones { cutoff, .. } | Potential::Morse { cutoff, .. } => {
                *cutoff = 5.
            }
            _ => unreachable!(),
        }
        for backend in backends() {
            let mut md = Simulation::new(
                initial.clone(),
                law.clone(),
                Settings {
                    workers: common::workers_for(backend, 3),
                    backend,
                    skin: 0.5,
                    ..Settings::default()
                },
            )
            .unwrap();
            assert_eq!(md.statistics().buffered_entries, 0);
            let mut reached = false;
            for _ in 0..720 {
                md.advance(1).unwrap();
                let mut u = 0.;
                let mut w = 0.;
                for (i, [a, b]) in md.system().positions.as_chunks::<2>().0.iter().enumerate() {
                    let r = (a[0] + 40.) - b[0];
                    let (energy, f) = energy_and_derivative(&law, r);
                    close(md.forces()[2 * i][0], -f, 2e-13, 2e-13);
                    close(md.forces()[2 * i + 1][0], f, 2e-13, 2e-13);
                    u += energy;
                    w -= r * f;
                    reached |= r < 3.6;
                }
                let s = md.sample().unwrap();
                close(s.potential.unwrap(), u, 5e-13, 5e-13);
                close(s.virial.unwrap()[0][0], w, 5e-13, 5e-13);
            }
            assert!(reached);
            assert_eq!(md.statistics().buffered_entries, 0);
            assert!((3..72).contains(&md.statistics().neighbor_builds));
        }
    }
}

#[test]
fn zero_skin_rebuilds_only_for_a_changed_position() {
    // All nonzero velocities are one least subnormal. At y = 1
    // they round away. At y = 0 the displacement is representable,
    // although its square is always zero. Include a block tail.
    let tiny = f64::from_bits(1);
    let n = 129;
    for backend in backends() {
        for moving in [None, Some(31), Some(32), Some(n - 1)] {
            let positions = (0..n)
                .map(|i| [2. * i as f64, if Some(i) == moving { 0. } else { 1. }, -0.])
                .collect();
            let mut s = System::new(
                Cell::orthorhombic([260., 20., 20.]).unwrap(),
                vec!["Ar"; n],
                positions,
            )
            .unwrap();
            s.velocities.fill([0., tiny, 0.]);
            for skin in [0., -0., 2. * tiny, 0.25] {
                let mut sim = Simulation::new(
                    s.clone(),
                    Potential::LennardJones {
                        epsilon: 0.,
                        sigma: 1.,
                        cutoff: 1.,
                    },
                    Settings {
                        backend,
                        skin,
                        ..Settings::default()
                    },
                )
                .unwrap();
                for step in 1..=4 {
                    sim.advance(1).unwrap();
                    let changes = if moving.is_none() || skin == 0.25 {
                        0
                    } else if skin == 0. {
                        step
                    } else {
                        step / 2
                    };
                    assert_eq!(sim.statistics().neighbor_builds, 1 + changes);
                    if let Some(i) = moving {
                        assert_eq!(sim.system().positions[i][1].to_bits(), step);
                    }
                }
            }
        }
    }
}

#[test]
fn pair_rows_follow_population_and_stride_changes() {
    use rusty_md::{
        Atom, Edit, Sampling,
        spatial::{Group, Selection},
    };

    // The last 65 atoms have exactly 64 buffered neighbors each.
    // The next insertion doubles their row stride. Exercise both a
    // growing population and a smaller one reusing wider edit buffers.
    let mut positions = (0..256)
        .map(|i| [16. + 8. * i as f64, 0., 0.])
        .collect::<Vec<_>>();
    for x in 2..6 {
        for y in 2..6 {
            for z in 2..6 {
                positions.push([x as f64, y as f64, z as f64]);
            }
        }
    }
    positions.push([1., 3., 3.]);
    let s = System::new(
        Cell::orthorhombic([2080., 20., 20.]).unwrap(),
        vec!["Ar"; positions.len()],
        positions,
    )
    .unwrap();
    let extra = Atom::new("Ar", [6., 4., 4.]).unwrap();
    let trim = Group::dynamic(Selection::Ids((1..=52).collect()));

    // Direct unordered pairs. All periodic images and all rows at
    // x >= 16 are farther away than the buffered cutoff.
    let check =
        |law: &Potential, state: &System, forces: &[Vec3], sample: Option<rusty_md::Sample>| {
            let mut u = 0.;
            let mut f = vec![[0.; 3]; state.positions.len()];
            let mut w = [[0.; 3]; 3];
            for (i, &a) in state.positions.iter().enumerate() {
                if a[0] >= 16. {
                    continue;
                }
                for (j, &b) in state.positions.iter().enumerate().skip(i + 1) {
                    let d: Vec3 = std::array::from_fn(|k| b[k] - a[k]);
                    let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let (e, g) = energy_and_derivative(law, r);
                    u += e;
                    for (k, x) in d.iter().enumerate() {
                        let component = g * x / r;
                        f[i][k] += component;
                        f[j][k] -= component;
                        for (row, y) in w.iter_mut().zip(d) {
                            row[k] -= y * component;
                        }
                    }
                }
            }
            assert_eq!(forces.len(), f.len());
            for (&value, want) in forces.iter().flatten().zip(f.into_iter().flatten()) {
                close(value, want, 2e-13, 2e-13);
            }
            if let Some(obs) = sample {
                close(obs.potential.unwrap(), u, 5e-13, 5e-13);
                for (value, want) in obs
                    .virial
                    .unwrap()
                    .into_iter()
                    .flatten()
                    .zip(w.into_iter().flatten())
                {
                    close(value, want, 5e-13, 5e-13);
                }
            }
        };
    for law in [
        Potential::LennardJones {
            epsilon: 0.002,
            sigma: 0.8,
            cutoff: 5.125,
        },
        Potential::Morse {
            depth: 0.002,
            alpha: 1.5,
            equilibrium: 1.,
            cutoff: 5.125,
        },
    ] {
        for backend in backends() {
            let copies = if backend == rusty_md::Backend::Portable {
                1
            } else {
                2
            };
            for shrink in [false, true] {
                let run = |sampling| {
                    Simulation::new(
                        s.clone(),
                        law.clone(),
                        Settings {
                            dt: 0.125,
                            skin: 0.625,
                            sampling,
                            backend,
                            ..Settings::default()
                        },
                    )
                    .unwrap()
                };
                let mut a = run(Sampling::Full(7));
                let mut b = run(Sampling::Full(1));
                for sim in [&mut a, &mut b] {
                    assert_eq!(sim.statistics().buffered_entries, 65 * 32 * copies);
                    sim.advance(1).unwrap();
                    if shrink {
                        assert_eq!(sim.delete_group(&trim).unwrap(), 52);
                        sim.delete(53).unwrap();
                    }
                    let before = sim.statistics();
                    let reject = sim
                        .trial(Edit::Insert(extra.clone()), |trial| {
                            check(&law, trial.system, trial.forces, Some(trial.sample));
                            false
                        })
                        .unwrap();
                    assert_eq!(reject, None);
                    same_work(before, sim.statistics());
                    check(&law, sim.system(), sim.forces(), sim.sample());
                    let id = sim.insert(extra.clone()).unwrap();
                    assert_eq!(id, 322);
                    assert_eq!(sim.statistics().buffered_entries, 33 * 65 * copies);
                    check(&law, sim.system(), sim.forces(), sim.sample());
                    sim.advance(6).unwrap();
                    check(&law, sim.system(), sim.forces(), sim.sample());
                    assert_eq!(sim.trial(Edit::Delete(id), |_| true).unwrap(), Some(id));
                    sim.advance(1).unwrap();
                    check(&law, sim.system(), sim.forces(), sim.sample());
                }
                assert_eq!(a.system(), b.system());
                assert_eq!(a.forces(), b.forces());
            }
        }
    }
}

#[test]
fn finite_pair_observables_can_exceed_half_the_binary64_range() {
    // Summing both directed rows before halving can overflow either
    // energy or virial even for an isolated, representable dimer.
    for backend in backends() {
        for (r, law) in [
            (
                1.,
                Potential::Morse {
                    depth: 4.514292885150251e306,
                    alpha: 0.1,
                    equilibrium: 21.,
                    cutoff: 2.,
                },
            ),
            (
                0.9,
                Potential::LennardJones {
                    epsilon: 1e306,
                    sigma: 1.,
                    cutoff: 2.,
                },
            ),
        ] {
            let (energy, derivative) = untruncated(&law, r);
            let system = System::new(
                Cell::orthorhombic([16.; 3]).unwrap(),
                ["Ar"; 2],
                vec![[0.; 3], [r, 0., 0.]],
            )
            .unwrap();
            let md = Simulation::new(
                system,
                law,
                Settings {
                    backend,
                    ..Settings::default()
                },
            )
            .unwrap();
            let sample = md.sample().unwrap();
            close(sample.potential.unwrap(), energy, 0., 1e-14);
            close(sample.virial.unwrap()[0][0], -r * derivative, 0., 1e-14);
            close(md.forces()[0][0], derivative, 0., 1e-14);
            close(md.forces()[1][0], -derivative, 0., 1e-14);
        }
    }
}
