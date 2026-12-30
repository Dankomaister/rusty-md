//! Boundary predicates must classify the stored binary64 inputs, including
//! displacements whose rounded dot product is exactly the squared threshold.
mod common;
use common::close;
use rusty_md::{Backend, Cell, Nep4, Potential, Settings, Simulation, System, Vec3};

fn argon(length: f64, positions: Vec<Vec3>) -> System {
    System::new(
        Cell::orthorhombic([length, 20., 20.]).unwrap(),
        vec!["Ar"; positions.len()],
        positions,
    )
    .unwrap()
}

fn lj(sigma: f64, cutoff: f64) -> Potential {
    Potential::LennardJones {
        epsilon: 1.,
        sigma,
        cutoff,
    }
}
fn morse(cutoff: f64) -> Potential {
    Potential::Morse {
        depth: 1.,
        alpha: 1.,
        equilibrium: 3.,
        cutoff,
    }
}

fn missed_rebuild(backend: Backend, n: usize) {
    let mut p = vec![[0.; 3], [2.386274302958688, 0.25631026323389244, 0.]];
    p.extend((2..n).map(|i| [4. * i as f64, 10., 0.]));
    let mut gas = argon(40., p);
    gas.velocities[0] = [0.44742643180475405, 0.04805817435635484, 0.];
    gas.velocities[1] = gas.velocities[0].map(|x| -x);
    let advance = |skin| {
        let mut sim = Simulation::new(
            gas.clone(),
            lj(1., 1.5),
            Settings {
                backend,
                skin,
                ..Settings::default()
            },
        )
        .unwrap();
        assert_eq!(sim.statistics().buffered_entries, 0);
        sim.advance(1).unwrap();
        sim
    };
    let fresh = advance(0.);
    close(
        fresh.sample().unwrap().potential.unwrap(),
        -0.320336594278575,
        2e-15,
        0.,
    );
    close(fresh.forces()[0][0], 1.151406017337804, 5e-15, 0.);
    let buffered = advance(0.9);
    assert_eq!(buffered.statistics().neighbor_builds, 2);
    assert_eq!(buffered.statistics().force_evaluations, 2);
    assert_eq!(buffered.sample(), fresh.sample());
    assert_eq!(buffered.forces(), fresh.forces());
    assert_eq!(buffered.system(), fresh.system());
}

fn inactive(sim: &Simulation) {
    let sample = sim.sample().unwrap();
    assert_eq!(sample.potential, Some(0.));
    assert_eq!(sample.virial, Some([[0.; 3]; 3]));
    assert!(sim.forces().iter().all(|&f| f == [0.; 3]));
}

fn sphere(backend: Backend, list: bool, law: fn(f64) -> Potential) {
    let k: f64 = if list { 1_000_000_018. } else { 1_000_000_002. } / 1_073_741_824.;
    let cutoff = if list { 5. * k - 0.5 } else { 5. * k };
    let x = 3. * k;
    for dx in [x, x.next_down(), x.next_up()] {
        let system = argon(24., vec![[0.; 3], [dx, 4. * k, 0.]]);
        let sim = Simulation::new(
            system,
            law(cutoff),
            Settings {
                backend,
                skin: 0.5,
                ..Settings::default()
            },
        )
        .unwrap();
        assert_eq!(sim.statistics().buffered_entries > 0, !list || dx <= x);
        if list || dx >= x {
            inactive(&sim);
        } else {
            assert!(sim.sample().unwrap().potential.unwrap() < -0.1);
            assert!(sim.forces()[0][0] > 0.);
            assert!(sim.sample().unwrap().virial.unwrap()[1][1] < 0.);
        }
    }
}

fn collision(backend: Backend, name: &str) {
    let (element, potential) = match name {
        "lj" => ("Ar", lj(1., 4.)),
        "morse" => ("Ar", morse(4.)),
        name => ("C", Nep4::read(common::model(name)).unwrap().into()),
    };
    // These input doubles satisfy 31 - 10.8 = 2 * 10.1 exactly.
    // Wrapping each position on its own produces distinct doubles.
    for flipped in [false, true] {
        let run = |x| {
            let mut p = [[31., 0., 0.], [x, 0., 0.]];
            if flipped {
                p.reverse();
            }
            let system = System::new(
                Cell::orthorhombic([10.1, 20., 20.]).unwrap(),
                [element; 2],
                p.to_vec(),
            )
            .unwrap();
            Simulation::new(
                system,
                potential.clone(),
                Settings {
                    backend,
                    workers: common::workers_for(backend, 2),
                    ..Settings::default()
                },
            )
        };
        let Some(err) = run(10.8).err() else {
            panic!("accepted periodic overlap for {name}");
        };
        assert!(err.to_string().contains("overlap"), "{err}");
        for x in [10.8_f64.next_down(), 10.8_f64.next_up()] {
            let separated = run(x).unwrap();
            let gap = x - 10.8;
            let reference = Simulation::new(
                System::new(
                    Cell::orthorhombic([10.1, 20., 20.]).unwrap(),
                    [element; 2],
                    vec![[0.; 3], [gap.abs(), 0., 0.]],
                )
                .unwrap(),
                potential.clone(),
                Settings {
                    backend,
                    ..Settings::default()
                },
            )
            .unwrap();
            close(
                separated.sample().unwrap().potential.unwrap(),
                reference.sample().unwrap().potential.unwrap(),
                1e-10,
                5e-13,
            );
            let dir = if flipped { -gap.signum() } else { gap.signum() };
            close(
                separated.forces()[0][0],
                dir * reference.forces()[0][0],
                1e-8,
                1e-11,
            );
        }
    }
}

macro_rules! case {
    ($name:ident, $func:ident, $($arg:expr),*) => {
        #[test]
        fn $name() {
            if let Some(backend) = common::required_or_available(CPU) {
                $func(backend, $($arg),*);
            }
        }
    }
}

macro_rules! regressions {
    ($module:ident, $cpu:expr) => {
        mod $module {
            use super::*;
            const CPU: Backend = $cpu;
            case!(drift_tail, missed_rebuild, 2);
            case!(drift_block, missed_rebuild, 8);
            case!(lj_cutoff, sphere, false, |r| lj(3., r));
            case!(morse_cutoff, sphere, false, morse);
            case!(inclusive_list, sphere, true, |r| lj(3., r));
            case!(lj_overlap, collision, "lj");
            case!(morse_overlap, collision, "morse");
            case!(nep_overlap, collision, "C");
            case!(zbl_overlap, collision, "YC");
        }
    };
}

regressions!(portable, Backend::Portable);
#[cfg(target_arch = "x86_64")]
regressions!(avx512, Backend::Avx512);

// A small independent signed fixed-point oracle. The chosen test coordinates
// are exact multiples of 2^-57 Å and all squared norms fit in i128.
fn fixed(x: f64) -> i128 {
    const SCALE: f64 = (1_u64 << 57) as f64;
    let v = (SCALE * x) as i128;
    assert_eq!(v as f64 / SCALE, x);
    v
}

#[test]
fn tilted_cutoffs_and_contacts_at_large_image_offsets() {
    translated_boundaries(false);
}

#[test]
fn tilted_cutoffs_and_contacts_in_full_blocks_and_tails() {
    translated_boundaries(true);
}

fn translated_boundaries(padded: bool) {
    // Construct a known lattice translation exactly with the small integer
    // oracle. Choose the remote position q first, then absorb the rounding
    // of q into p. Moving p one ULP need not change a rounded q - p at all.
    let mut random = 8_572_943_053_741_105_353_u64;
    let mut draw = |n: i128| {
        random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
        i128::from(random >> 12) % n
    };
    let trials = if std::env::var_os("RMD_ENDPOINT_SWEEP").is_some() {
        2048
    } else {
        32
    };
    let scale = fixed(1.) as f64;
    let mut count = 0;
    for trial in 0..trials {
        let span = [15, 100_000, 1_000_000_000, 1_000_000_000_000][trial % 4];
        let image: [i128; 3] = std::array::from_fn(|_| draw(2 * span + 1) - span);
        // Any other image differs by at least 36 - 2*4 = 28 Å in
        // some coordinate. Every tested sphere has radius below 10 Å.
        // The large box also accommodates complete eight-atom groups
        // and every scalar tail. Place extra sites 24 Å apart. With the
        // pair inside the central 10 Å, the extra sites never interact
        // with it or one another, even after shifting by a lattice vector.
        let side = if padded { 96. } else { 36. };
        let mut extra = Vec::new();
        if padded {
            for j in 0..6 + trial % 10 {
                // Three base-3 digits, omitting the origin at index 13.
                let k = j + usize::from(j >= 13);
                extra.push([1, 3, 9].map(|d| 24. * ((k / d % 3) as f64 - 1.)));
            }
        }
        let h = std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                let sign = if draw(2) == 0 { -1. } else { 1. };
                sign * (if a == b { side } else { 1. } + draw(3000) as f64 / 1000.)
            })
        });
        let cell = Cell::new(h).unwrap();
        let translation: [i128; 3] =
            std::array::from_fn(|b| (0..3).map(|a| fixed(h[a][b]) * image[a]).sum());
        let (mut v, length) =
            [([3., 4., 0.], 5.), ([2., 3., 6.], 7.), ([1., 4., 8.], 9.)][trial % 3];
        let axis = draw(3) as usize;
        v.rotate_right(axis);
        let k = (900_000_000 + draw(170_000_000)) as f64 / (1_u64 << 30) as f64;
        let radius = length * k;
        for (cutoff, skin, zero) in [
            (radius, 0., false),
            (radius, 0.6, false),
            (radius - 0.5, 0.5, false),
            (radius - 0.6, 0.6, false),
            (4., 0.3, true),
        ] {
            let gap = v.map(|x| if zero { 0 } else { fixed(k * x) });
            let q: Vec3 =
                std::array::from_fn(|a| (translation[a] + gap[a] + fixed(0.75)) as f64 / scale);
            let mut p: Vec3 =
                std::array::from_fn(|a| (fixed(q[a]) - translation[a] - gap[a]) as f64 / scale);
            let difference = |a: usize, p: Vec3| fixed(q[a]) - translation[a] - fixed(p[a]);
            assert_eq!(std::array::from_fn(|a| difference(a, p)), gap);
            let x = p[axis];
            for xp in [x.next_down(), x, x.next_up()] {
                p[axis] = xp;
                let d2: i128 = (0..3).map(|a| difference(a, p).pow(2)).sum();
                let listed = d2 <= (fixed(cutoff) + fixed(skin)).pow(2);
                for pair in [[p, q], [q, p]] {
                    let mut positions = pair.to_vec();
                    positions.extend_from_slice(&extra);
                    let n = positions.len();
                    let i = trial % n;
                    let j = (i + 1) % n;
                    positions.rotate_right(i);
                    let system = System::new(cell, vec!["Ar"; n], positions).unwrap();
                    for backend in common::backends() {
                        for law in [lj(3., cutoff), morse(cutoff)] {
                            count += 1;
                            let result = Simulation::new(
                                system.clone(),
                                law,
                                Settings {
                                    skin,
                                    backend,
                                    ..Settings::default()
                                },
                            );
                            if d2 == 0 {
                                assert!(result.err().unwrap().to_string().contains("overlap"));
                                continue;
                            }
                            let sim = result.unwrap();
                            assert_eq!(sim.statistics().buffered_entries > 0, listed);
                            if d2 >= fixed(cutoff).pow(2) {
                                inactive(&sim);
                            } else {
                                assert_ne!(sim.sample().unwrap().potential.unwrap(), 0.);
                                assert_ne!(sim.forces()[i], [0.; 3]);
                                assert_eq!(sim.forces()[i], sim.forces()[j].map(|x| -x));
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("{count} translated endpoint and contact checks");
}

#[test]
fn displacement_on_either_side_and_at_equality() {
    // All eight vector lanes, and tails of varying length. The other atoms
    // are stationary. Include a difference rounded back to the threshold.
    for backend in common::backends() {
        for moving in 0..15 {
            let n = 8.max(moving + 1);
            let mut gas = argon(40., (0..n).map(|i| [2. * i as f64, 10., 0.]).collect());
            let k = 1_000_000_002. / 1_073_741_824.;
            for (p, step, r) in [
                ([0.; 3], [3. * k, 4. * k, 0.], 5. * k),
                ([0.125, 0., 0.], [1., 0., 0.], 1.),
                ([-0.125, 0., 0.], [1., 0., 0.], 1.),
                ([0.5, 0., 0.], [1., 0., 0.], 1.),
            ] {
                gas.positions[moving] = p;
                let x: f64 = p[0] + step[0];
                for end in [x.next_down(), x, x.next_up()] {
                    gas.velocities[moving] = [end - p[0], step[1], 0.];
                    let mut sim = Simulation::new(
                        gas.clone(),
                        lj(1., 1.),
                        Settings {
                            skin: 2. * r,
                            backend,
                            ..Settings::default()
                        },
                    )
                    .unwrap();
                    sim.advance(1).unwrap();
                    let q = sim.system().positions[moving];
                    let d2: i128 = (0..3).map(|a| (fixed(q[a]) - fixed(p[a])).pow(2)).sum();
                    assert_eq!(
                        sim.statistics().neighbor_builds,
                        1 + u64::from(d2 > fixed(r).pow(2)),
                        "{backend:?} lane {moving} {p:?} {q:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn underflowing_drifts_rebuild_on_the_first_strict_excess() {
    // All rounded squared displacements are zero, including the largest.
    // In units of the smallest subnormal the faster atom moves two per
    // step. Put that atom in a vector block and then in its scalar tail.
    for backend in common::backends() {
        for fast in [0, 8] {
            let mut gas = argon(40., (0..9).map(|i| [0., 2. * i as f64, 0.]).collect());
            gas.velocities[fast][0] = f64::from_bits(2);
            gas.velocities[8 - fast][0] = f64::from_bits(1);
            for count in 0..=12 {
                let mut sim = Simulation::new(
                    gas.clone(),
                    lj(1., 1.),
                    Settings {
                        backend,
                        skin: f64::from_bits(count),
                        ..Settings::default()
                    },
                )
                .unwrap();
                for step in 1..=8 {
                    sim.advance(1).unwrap();
                    assert_eq!(sim.system().positions[fast][0].to_bits(), 2 * step);
                    assert_eq!(sim.statistics().neighbor_builds, 1 + step / (count / 4 + 1));
                }
            }
        }
    }
}

#[test]
fn a_single_subnormal_component_breaks_an_exact_tie() {
    let tiny = f64::from_bits(1);
    // 32 - 10.8 - 2*10.1 is exactly 1 for the stored doubles.
    // The true norm squared lies strictly between 1 and (1 + tiny)^2.
    for backend in common::backends() {
        for (skin, listed) in [(0., false), (tiny, true)] {
            let sim = Simulation::new(
                argon(10.1, vec![[32., tiny, 0.], [10.8, 0., 0.]]),
                morse(1.),
                Settings {
                    backend,
                    skin,
                    ..Settings::default()
                },
            )
            .unwrap();
            assert_eq!(sim.statistics().buffered_entries > 0, listed);
            assert!(sim.forces().iter().all(|&f| f == [0.; 3]));
        }

        // Two equal rounded maxima. Only the atom with nonzero z has
        // moved strictly farther than half the skin.
        for moving in [0, 8] {
            let mut gas = argon(40., (0..9).map(|i| [0., 2. * i as f64, 0.]).collect());
            gas.velocities[0][0] = 1.;
            gas.velocities[8][0] = 1.;
            gas.velocities[moving][2] = tiny;
            let mut sim = Simulation::new(
                gas,
                lj(1., 1.),
                Settings {
                    backend,
                    skin: 2.,
                    ..Settings::default()
                },
            )
            .unwrap();
            sim.advance(1).unwrap();
            assert_eq!(sim.statistics().neighbor_builds, 2);
        }
    }
}

#[test]
fn triclinic_crossing_with_a_reused_list() {
    let k: f64 = 1_000_000_002. / 1_073_741_824.;
    let cutoff = 5. * k;
    let x = 3. * k;
    let cell = Cell::new([[24., 0., 0.], [3.25, 20., 0.], [2.5, -4., -20.]]).unwrap();
    for backend in common::backends() {
        for law in [lj(3., cutoff), morse(cutoff)] {
            for dx in [x.next_down(), x, x.next_up()] {
                // Both atoms are stationary in y. A crosses x=0 on the
                // third drift, still inside half the skin since the build.
                let mut s = System::new(cell, ["Ar"; 2], vec![[-0.1875, 0., 0.], [dx, 4. * k, 0.]])
                    .unwrap();
                s.velocities[0][0] = 0.0625;
                let mut sim = Simulation::new(
                    s,
                    law.clone(),
                    Settings {
                        backend,
                        skin: 0.5,
                        workers: common::workers_for(backend, 2),
                        ..Settings::default()
                    },
                )
                .unwrap();
                for _ in 0..3 {
                    inactive(&sim);
                    sim.advance(1).unwrap();
                }
                assert_eq!(sim.statistics().neighbor_builds, 1);
                assert_eq!(sim.system().positions[0], [0.; 3]);
                let inside = fixed(dx).pow(2) + fixed(4. * k).pow(2) < fixed(cutoff).pow(2);
                if inside {
                    assert!(sim.sample().unwrap().potential.unwrap() < -0.1);
                } else {
                    inactive(&sim);
                }
            }
        }
    }
}

#[test]
fn inclusive_radius_includes_the_low_bits_of_the_skin() {
    let one = 1.0_f64;
    // The true separation and radius both round to 1 after subtraction
    // or addition. The residuals decide membership.
    for backend in common::backends() {
        for exponent in [53, 55, 57] {
            let skin = 2f64.powi(-exponent);
            for x in [skin.next_down(), skin, skin.next_up()] {
                let sim = Simulation::new(
                    argon(24., vec![[-x, 0., 0.], [one, 0., 0.]]),
                    lj(1., one),
                    Settings {
                        skin,
                        backend,
                        ..Settings::default()
                    },
                )
                .unwrap();
                assert_eq!(sim.statistics().buffered_entries > 0, x <= skin);
                inactive(&sim);
            }
        }
    }
}

#[test]
fn periodic_overlap_stops_before_a_second_force_even_without_a_rebuild() {
    for backend in common::backends() {
        for skin in [0., 0.5] {
            let mut s = argon(10.1, vec![[31., 0., 0.], [10.8 + 0.125, 0., 0.]]);
            s.velocities[1][0] = -0.125;
            // Keep the first force exactly zero without disabling the law.
            let law = Potential::Morse {
                depth: 1.,
                alpha: 1.,
                equilibrium: 0.125,
                cutoff: 4.,
            };
            let mut sim = Simulation::new(
                s,
                law,
                Settings {
                    backend,
                    skin,
                    ..Settings::default()
                },
            )
            .unwrap();
            let err = sim.advance(1).unwrap_err();
            assert!(err.to_string().contains("overlap"), "{err}");
            assert_eq!(sim.statistics().force_evaluations, 1);
            assert!(sim.sample().is_none());
        }
    }
}

// A nonzero component can be much smaller than the square root of
// the smallest double. A finite law still has a well-defined radial
// direction there. Include a negative position which can wrap to zero.
#[test]
fn morse_nonzero_distance_with_underflowing_square() {
    for backend in common::backends() {
        for k in [1e-157, 1e-200, f64::MIN_POSITIVE, f64::from_bits(1)] {
            let sim = Simulation::new(
                argon(20., vec![[0.; 3], [-3. * k, 4. * k, 0.]]),
                morse(4.),
                Settings {
                    backend,
                    ..Settings::default()
                },
            )
            .unwrap();
            let x = 3f64.exp();
            close(
                sim.sample().unwrap().potential.unwrap(),
                x * (x - 2.),
                1e-12,
                0.,
            );
            let f = 2. * x * (1. - x);
            for (i, u) in [-0.6, 0.8, 0.].into_iter().enumerate() {
                close(sim.forces()[0][i], f * u, 1e-12, 0.);
                close(sim.forces()[1][i], -f * u, 1e-12, 0.);
            }
        }
    }
}

#[test]
fn zero_strength_stays_inactive_but_still_checks_exact_overlap() {
    for backend in common::backends() {
        for law in [
            Potential::LennardJones {
                epsilon: 0.,
                sigma: 1.,
                cutoff: 4.,
            },
            Potential::Morse {
                depth: 0.,
                alpha: 1000.,
                equilibrium: 2.,
                cutoff: 4.,
            },
        ] {
            for x in [0., 1., 1e-28, f64::from_bits(1)] {
                let sim = Simulation::new(
                    argon(20., vec![[0.; 3], [x, 0., 0.]]),
                    law.clone(),
                    Settings {
                        backend,
                        ..Settings::default()
                    },
                );
                if x == 0. {
                    assert!(sim.err().unwrap().to_string().contains("overlap"));
                } else {
                    inactive(&sim.unwrap());
                }
            }
        }
    }
}

#[test]
fn nep_nonzero_contact_preserves_direction_down_to_subnormal_distances() {
    let model = Nep4::read(common::model("C")).unwrap();
    let cell = Cell::orthorhombic([20.; 3]).unwrap();
    for backend in common::backends() {
        let run = |x| {
            Simulation::new(
                System::new(cell, ["C"; 2], vec![[0.; 3], [x, 0., 0.]]).unwrap(),
                model.clone(),
                Settings {
                    backend,
                    ..Settings::default()
                },
            )
            .unwrap()
        };
        let reference = run(1e-120);
        for x in [1e-157, 1e-200, f64::MIN_POSITIVE, f64::from_bits(1)] {
            let sim = run(x);
            close(
                sim.sample().unwrap().potential.unwrap(),
                reference.sample().unwrap().potential.unwrap(),
                1e-11,
                1e-12,
            );
            close(sim.forces()[0][0], reference.forces()[0][0], 1e-9, 1e-10);
        }
    }
}

#[test]
fn nearly_coincident_nep_bond_matches_angular_virtual_work() {
    // When the short bond rotates by dθ, its tip moves r dθ in y.
    // The third center makes the angular force nonzero. Even for a
    // subnormal r², dU/dθ is of ordinary magnitude. Negative y wraps.
    let cell = Cell::orthorhombic([20.; 3]).unwrap();
    let model = Nep4::read(common::model("C")).unwrap();
    for backend in common::backends() {
        for r in [1e-8, 1e-157, 1e-300] {
            let at = |theta: f64| {
                let b = [r * theta.cos(), r * theta.sin(), 0.];
                let s = System::new(cell, ["C"; 3], vec![[0.; 3], b, [1.4, 1.1, 0.2]]).unwrap();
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
            let h = 2e-4;
            let [a, b, c, d] =
                [-2., -1., 1., 2.].map(|j| at(j * h).sample().unwrap().potential.unwrap());
            let du = (a - d + 8. * (c - b)) / (12. * h);
            assert!(du.abs() > 1e-4);
            let analytic = -r * at(0.).forces()[1][1];
            close(analytic, du, 1e-8, 1e-8);
        }
    }
}

#[test]
fn finite_lj_force_when_the_inverse_distance_factor_overflows() {
    // At r = 2^-78, 1/r^14 is infinite but 1/r^13 still fits.
    let r = 2f64.powi(-78);
    for backend in common::backends() {
        let sim = Simulation::new(
            argon(20., vec![[0.; 3], [r, 0., 0.]]),
            lj(1., 4.),
            Settings {
                backend,
                ..Settings::default()
            },
        )
        .unwrap();
        let f = -48. * 2f64.powi(13 * 78);
        assert!(f.is_finite());
        assert_eq!(sim.forces()[0], [f, 0., 0.]);
        assert_eq!(sim.forces()[1], [-f, 0., 0.]);
        assert_eq!(sim.sample().unwrap().virial.unwrap()[0][0], -r * f);
    }
}

/// The two endpoints are separated by empty rows. The last atom
/// moves from outside the physical cutoff into a tie or its nearest
/// neighbors without a rebuild. The surrounding atoms must remain inert.
#[test]
fn sparse_reuse_at_the_physical_boundary() {
    let k: f64 = 1_000_000_002. / 1_073_741_824.;
    let x = 3. * k;
    for backend in common::backends() {
        for law in [lj(3., 5. * k), morse(5. * k)] {
            for dx in [x, x.next_down(), x.next_up()] {
                let mut p: Vec<_> = (0..16)
                    .map(|i| {
                        [
                            6. * f64::from(i % 4),
                            8. * f64::from(i / 4 % 2),
                            7. + 6. * f64::from(i / 8),
                        ]
                    })
                    .collect();
                p.insert(5, [0.; 3]);
                p.push([dx + 0.0625, 4. * k, 0.]);
                let mut s = argon(24., p);
                s.velocities[17][0] = -0.0625;
                let mut sim = Simulation::new(
                    s,
                    law.clone(),
                    Settings {
                        backend,
                        skin: 0.5,
                        workers: common::workers_for(backend, 4),
                        ..Settings::default()
                    },
                )
                .unwrap();
                inactive(&sim);
                sim.advance(1).unwrap();
                assert_eq!(sim.system().positions[17][0], dx);
                assert_eq!(sim.statistics().neighbor_builds, 1);
                if dx >= x {
                    inactive(&sim);
                } else {
                    assert!(sim.sample().unwrap().potential.unwrap() < -0.1);
                    assert!(sim.sample().unwrap().virial.unwrap()[1][1] < 0.);
                    let f = sim.forces();
                    assert!(f[5][0] > 0.);
                    assert_eq!(f[5], f[17].map(|v| -v));
                    assert!(
                        f.iter()
                            .enumerate()
                            .all(|(i, &v)| matches!(i, 5 | 17) || v == [0.; 3])
                    );
                }
            }
        }
    }
}
