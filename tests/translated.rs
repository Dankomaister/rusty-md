//! Coordinates of a distant periodic replica lose low bits when the
//! integer lattice translation is rounded before undoing the wrap.
mod common;
use common::close;
use rusty_md::{Backend, Cell, Nep4, Potential, Settings, Simulation, System, Vec3};

// Each lattice entry and every stored, distant coordinate in this test
// is an exact multiple of 2^-56. Independent signed integer arithmetic
// gives the equivalent nearby coordinates with a single final rounding.
fn local(p: Vec3, n: [i64; 3], cell: Cell) -> Vec3 {
    const SCALE: f64 = (1_u64 << 56) as f64;
    let fixed = |x: f64| {
        let v = (SCALE * x) as i128;
        assert_eq!(v as f64 / SCALE, x);
        v
    };
    std::array::from_fn(|k| {
        let translation: i128 = n
            .into_iter()
            .zip(cell.vectors())
            .map(|(i, h)| i128::from(i) * fixed(h[k]))
            .sum();
        (fixed(p[k]) - translation) as f64 / SCALE
    })
}

fn check(backend: Backend, element: &str, law: Potential) {
    let Some(backend) = common::required_or_available(backend) else {
        return;
    };
    let trials = if std::env::var_os("RMD_TRANSLATION_SWEEP").is_some() {
        38
    } else {
        1
    };
    for trial in 0..trials {
        // Trial zero is the regression. Mix nearby and faraway
        // owners over 37 more scales from 2^7 to 2^43 cells.
        let images = std::array::from_fn(|i| {
            let i = i as i64;
            let t = if trial == 0 {
                if i % 2 == 0 {
                    14_413_041 + i
                } else {
                    -72_111_053 - i
                }
            } else if i % 4 == 0 {
                0
            } else {
                let t = (1_i64 << (trial + 6)) + 97 * i;
                if i % 2 == 0 { t } else { -t }
            };
            [t, t / 3, -t / 7]
        });
        for h in [
            [[6.9, 0., 0.], [0., 10.4, 0.], [0., 0., 8.7]],
            [[6.9, 0., 0.], [1.13, 10.4, 0.], [-0.29, 0.74, 8.7]],
            [[6.9, 0.65, -0.5], [1.13, 10.4, 0.81], [-0.29, 0.74, 8.7]],
        ] {
            let cell = Cell::new(h).unwrap();
            for workers in [1, 3] {
                let options = Settings {
                    backend,
                    workers: common::workers_for(backend, workers),
                    dt: 0.05,
                    skin: 0.6,
                    ..Settings::default()
                };
                compare(&images, cell, element, &law, options);
            }
        }
    }
}

fn compare(images: &[[i64; 3]; 18], cell: Cell, element: &str, law: &Potential, options: Settings) {
    let is_pair = element == "Ar";
    let (a, f, r) = if is_pair {
        (5e-13, 2e-13, 2e-13)
    } else {
        (1e-8, 1e-9, 1e-10)
    };
    // The x axis is short enough for multiple images. One
    // compressed bond also lies inside the ZBL switch.
    let positions = images
        .iter()
        .enumerate()
        .map(|(i, &image)| {
            let mut p = [
                1.05 + (i % 3) as f64 * 2.26 + 0.003 * i as f64,
                2. + (i / 3 % 3) as f64 * 2.35,
                1.7 + (i / 9) as f64 * 2.6,
            ];
            if i == 1 {
                p[0] -= 0.38;
            }
            let shift = cell.cartesian(image.map(|x| x as f64));
            std::array::from_fn(|k| p[k] + shift[k])
        })
        .collect();
    let mut s = System::new(cell, [element; 18], positions).unwrap();
    s.thermalize(300., 5387).unwrap();
    let mut sim = Simulation::new(s, law.clone(), options).unwrap();
    for step in 0..=4 {
        if step != 0 {
            sim.advance(1).unwrap();
        }
        // Compare at exactly the stored positions of each step.
        // Integrating translated coordinates separately would
        // introduce a different rounding in the drift itself.
        let mut state = sim.system().clone();
        for (p, &n) in state.positions.iter_mut().zip(images) {
            *p = local(*p, n, cell);
        }
        let reference = Simulation::new(state, law.clone(), options).unwrap();
        assert_eq!(sim.statistics().neighbor_builds, 1);
        if step == 0 {
            assert_eq!(
                sim.statistics().buffered_entries,
                reference.statistics().buffered_entries
            );
        }
        let got = sim.sample().unwrap();
        let want = reference.sample().unwrap();
        close(got.potential.unwrap(), want.potential.unwrap(), a, r);
        for (x, y) in got
            .virial
            .unwrap()
            .into_iter()
            .flatten()
            .zip(want.virial.unwrap().into_iter().flatten())
        {
            close(x, y, a, r);
        }
        for (&x, &y) in sim
            .forces()
            .iter()
            .flatten()
            .zip(reference.forces().iter().flatten())
        {
            close(x, y, f, r);
        }
    }
}

macro_rules! checks {
    ($module:ident, $cpu:expr) => {
        mod $module {
            use super::*;

            #[test]
            fn lj() {
                check(
                    $cpu,
                    "Ar",
                    Potential::LennardJones {
                        epsilon: 0.08,
                        sigma: 1.83,
                        cutoff: 7.1,
                    },
                );
            }

            #[test]
            fn morse() {
                check(
                    $cpu,
                    "Ar",
                    Potential::Morse {
                        depth: 0.11,
                        alpha: 1.28,
                        equilibrium: 2.47,
                        cutoff: 7.1,
                    },
                );
            }

            #[test]
            fn nep() {
                check($cpu, "C", Nep4::read(common::model("C")).unwrap().into());
            }

            #[test]
            fn zbl() {
                check($cpu, "C", Nep4::read(common::model("YC")).unwrap().into());
            }
        }
    };
}

checks!(portable, Backend::Portable);
#[cfg(target_arch = "x86_64")]
checks!(avx512, Backend::Avx512);

// After a common translation, even a small error of the same sign on
// each bond can dominate the low-pressure virial of an entire layer.
// Only bonds along x contribute to Wxx. The nearest transverse atoms
// are inside the cutoff; diagonal and periodic neighbors are outside.
#[test]
fn virial_of_translated_square_layers() {
    let full = std::env::var_os("RMD_TRANSLATION_SWEEP").is_some();
    let sides: &[usize] = if full {
        &[7, 9, 10, 12, 13, 14, 15, 16, 17, 20, 24, 32]
    } else {
        &[14, 15, 32]
    };
    let lengths: &[f64] = if full {
        &[
            32., 52., 64., 70., 75., 84., 96., 112., 124., 128., 130., 134., 135.99, 136., 138.,
            142., 169., 202., 256., 512., 1024.,
        ]
    } else {
        &[124., 135.99, 1024.]
    };
    // Per-bond -rU'(r), rounded once from 72-digit arithmetic on the
    // stored binary64 positions. See docs/VALIDATION.md for the recipe.
    let reference = [
        (-0.125, [3.8747875161679795e-4, 0., -4.560811959406194e-17]),
        (-1.4375, [3.8747875161671073e-4, 0., -4.560811959406194e-17]),
        (-3.5, [3.8747875161671073e-4, 0., -4.560811959406194e-17]),
        (
            -4.75,
            [
                3.8747875161671073e-4,
                -1.7514629746528923e-16,
                -2.1828079908438551e-16,
            ],
        ),
    ];
    for backend in common::backends() {
        for &side in sides {
            let width = 8.125 * (side + 1) as f64;
            for &length in lengths {
                let cell = Cell::orthorhombic([length, width, width]).unwrap();
                for (x, expected) in reference {
                    for (k, r) in [3.82, 3.8, 3.821983274493415].into_iter().enumerate() {
                        let mut p = Vec::with_capacity(2 * side * side);
                        for y in 1..=side {
                            for z in 1..=side {
                                p.extend(
                                    [x - r, x].map(|a| [a, 8.125 * y as f64, 8.125 * z as f64]),
                                );
                            }
                        }
                        let mut pairs = side * side + 4 * side * (side - 1);
                        for plane in [false, true] {
                            if plane {
                                // A spectator on the other side of the x face
                                // and a disjoint denser plane. All additional
                                // bonds lie along y and z, so Wxx is unchanged.
                                p.push([length - 4., 0., 0.]);
                                for y in 1..=side {
                                    for z in 1..=side {
                                        p.push([length - 20., 3.25 * y as f64, 3.25 * z as f64]);
                                    }
                                }
                                // In-plane offsets (1,0), (2,0), (1,1), (2,1)
                                // and their rotations and reflections.
                                let a = side - 1;
                                let b = side - 2;
                                pairs += 2 * side * (a + b) + 2 * a * a + 4 * a * b;
                            }
                            let s = System::new(cell, vec!["Ar"; p.len()], p.clone()).unwrap();
                            for scale in [1., 8.] {
                                let law = if k == 1 {
                                    Potential::Morse {
                                        depth: scale * 0.0108,
                                        alpha: 1.55,
                                        equilibrium: 3.8,
                                        cutoff: 8.5,
                                    }
                                } else {
                                    Potential::LennardJones {
                                        epsilon: scale * 0.01032,
                                        sigma: 3.405,
                                        cutoff: 8.5,
                                    }
                                };
                                let md = Simulation::new(
                                    s.clone(),
                                    law,
                                    Settings {
                                        backend,
                                        skin: 0.25,
                                        ..Settings::default()
                                    },
                                )
                                .unwrap();
                                let copies = if backend == Backend::Portable { 1 } else { 2 };
                                assert_eq!(md.statistics().buffered_entries, pairs * copies);
                                let w = md.sample().unwrap().virial.unwrap()[0][0];
                                close(w, expected[k] * scale * (side * side) as f64, 5e-13, 5e-13);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn distant_single_image_keeps_the_nearest_bond_and_shell() -> rusty_md::Result<()> {
    use rusty_md::spatial::{Group, Selection};
    use rusty_md::{Analysis, Measurement};

    // 8n is exactly representable. Subtracting -127/32 from it rounds
    // the separation to 8n + 4, spuriously halfway between two images.
    let n = ((1_u64 << 46) + 7) as f64;
    let r = 127. / 32.;
    let cutoff = 255. / 64.;
    for backend in common::backends() {
        for sign in [-1., 1.] {
            let cell = Cell::orthorhombic([8.; 3])?;
            let xyz = vec![[sign * 8. * n, 0., 0.], [-sign * r, 0., 0.]];
            let law = Potential::Morse {
                depth: 0.25,
                alpha: 1.,
                equilibrium: r,
                cutoff,
            };
            let md = Simulation::new(
                System::new(cell, ["Ar"; 2], xyz)?,
                law,
                Settings {
                    backend,
                    skin: 0.,
                    ..Settings::default()
                },
            )?;
            close(md.sample().unwrap().potential.unwrap(), -0.25, 1e-14, 1e-14);
            let all = Group::dynamic(Selection::All);
            for (bound, count) in [(r.next_down(), 0), (r, 2)] {
                let near = Group::dynamic(Selection::Within(bound, all.clone()));
                assert_eq!(near.count(md.spatial()?)?, count);
            }
            let mut rdf = Measurement::new(Analysis::Rdf { bins: 255, cutoff }, &md)?;
            let bins = &rdf.sample(&md)?.values;
            assert_eq!(bins.iter().filter(|&&x| x != 0.).count(), 1);
            assert!(bins[254] > 0.);
        }
    }
    Ok(())
}

#[test]
fn short_image_at_morse_equilibrium_has_zero_stress() -> rusty_md::Result<()> {
    // The second position is a lattice vector, so the exact displacement
    // is (-3.8, 0, 0). Subtracting the positions before cancelling that
    // single image can lose the low bits of the equilibrium distance.
    let length = 1_048_576.;
    for tilt in [0., 0.125] {
        let a = [length, tilt, 0.];
        let h = Cell::new([a, [0., length, 0.], [0., 0., length]])?;
        let system = System::new(h, ["Ar"; 2], vec![[3.8, 0., 0.], a])?;
        let law = Potential::Morse {
            depth: 0.0108,
            alpha: 1.55,
            equilibrium: 3.8,
            cutoff: 8.5,
        };
        for backend in common::backends() {
            let run = Simulation::new(
                system.clone(),
                law.clone(),
                Settings {
                    backend,
                    ..Settings::default()
                },
            )?;
            let frame = run.try_sample()?.unwrap();
            close(frame.potential.unwrap(), -0.0108, 5e-13, 5e-13);
            for w in frame.virial.unwrap().into_iter().flatten() {
                close(w, 0., 5e-13, 5e-13);
            }
            for &f in run.try_forces()?.iter().flatten() {
                close(f, 0., 2e-13, 2e-13);
            }
        }
    }
    Ok(())
}

#[test]
fn short_image_at_mixed_offsets() -> rusty_md::Result<()> {
    // All relative image indices are small. The lattice products are
    // large enough that dropping any of their low bits matters.
    let cell = Cell::new([
        [1_048_576.19, 0.125, -0.5],
        [-0.39, 1_048_576.24, 0.67],
        [0.42, 0.21, 1_048_576.72],
    ])?;
    let images = std::array::from_fn(|i| {
        let j = i as i64;
        [j % 7 - 3, j % 3 - 1, (j * 3) % 5 - 2]
    });
    let models = [
        (
            "Ar",
            Potential::LennardJones {
                epsilon: 0.08,
                sigma: 1.83,
                cutoff: 7.1,
            },
        ),
        (
            "Ar",
            Potential::Morse {
                depth: 0.11,
                alpha: 1.28,
                equilibrium: 2.47,
                cutoff: 7.1,
            },
        ),
        ("C", Nep4::read(common::model("C"))?.into()),
        ("C", Nep4::read(common::model("YC"))?.into()),
    ];
    for backend in common::backends() {
        for (element, law) in &models {
            compare(
                &images,
                cell,
                element,
                law,
                Settings {
                    backend,
                    dt: 0.05,
                    skin: 0.6,
                    ..Settings::default()
                },
            );
        }
    }
    Ok(())
}

#[test]
fn one_period_cancellation_with_multiple_candidate_images() -> rusty_md::Result<()> {
    // At 16 Å the short axis admits more than one candidate image.
    // Only the two atoms in each dimer can interact. Their exact
    // separation is 3.8 Å, even if the first subtraction loses bits.
    // Straddle the exponent range of the compensated displacement,
    // exercise both shift signs and reverse the input order.
    use rusty_md::Sampling;
    let period = 1_048_576.;
    let small: f64 = period / (1_u64 << 42) as f64;
    let n = 257;
    let cell = Cell::orthorhombic([period, 24. * n as f64, 16.])?;
    let offsets = [
        0.,
        small.next_down(),
        small,
        small.next_up(),
        f64::from_bits(1),
    ];
    let mut points = Vec::with_capacity(2 * n);
    for i in 0..n {
        let y = 24. * i as f64;
        let z = offsets[i % offsets.len()];
        let sign = if i & 1 == 0 { 1. } else { -1. };
        let mut pair = [[3.8, y, z], [sign * period, y, z]];
        if i & 2 != 0 {
            pair.reverse();
        }
        points.extend(pair);
    }
    let system = System::new(cell, vec!["Ar"; 2 * n], points)?;
    let law = Potential::Morse {
        depth: 0.0108,
        alpha: 1.55,
        equilibrium: 3.8,
        cutoff: 8.5,
    };
    for backend in common::backends() {
        let mut md = Simulation::new(
            system.clone(),
            law.clone(),
            Settings {
                backend,
                sampling: Sampling::Full(3),
                skin: 0.6,
                ..Settings::default()
            },
        )?;
        for step in 0..=3 {
            if step > 0 {
                md.advance(1)?;
            }
            assert_eq!(md.statistics().neighbor_builds, 1);
            for &f in md.try_forces()?.iter().flatten() {
                close(f, 0., 2e-13, 2e-13);
            }
            if step % 3 == 0 {
                let frame = md.try_sample()?.unwrap();
                close(frame.potential.unwrap(), -0.0108 * n as f64, 5e-13, 5e-13);
                for w in frame.virial.unwrap().into_iter().flatten() {
                    close(w, 0., 5e-13, 5e-13);
                }
            }
        }
    }
    Ok(())
}
