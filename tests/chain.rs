//! A force-free gas isolates the four thermostat links. Integrate their
//! continuous equations independently of the splitting used by the engine.
mod common;
use rusty_md::{
    Backend, Cell, Ensemble, KB, MASS_VELOCITY_TO_EV, Potential, Sampling, Settings, Simulation,
    System,
};

const TARGET: f64 = 300.;

/// RK4 in t / tau. State is log(T / target) and the four friction rates
/// multiplied by tau. Return temperatures at quarter-fs intervals.
fn reference(n: usize, tau: f64, initial: f64, per_fs: usize) -> Vec<f64> {
    let g = 3. * n as f64;
    let rhs = |[u, a, b, c, d]: [f64; 5]| {
        [
            -2. * a,
            u.exp_m1() - a * b,
            g * a * a - 1. - b * c,
            b * b - 1. - c * d,
            c * c - 1.,
        ]
    };
    let shift = |x: [f64; 5], y: [f64; 5], h: f64| std::array::from_fn(|i| x[i] + h * y[i]);
    let h = 1. / (tau * per_fs as f64);
    let mut t = [0.; 5];
    t[0] = (initial / TARGET).ln();
    let mut result = vec![initial];
    for _ in 0..400 {
        for _ in 0..per_fs / 4 {
            let a = rhs(t);
            let b = rhs(shift(t, a, h / 2.));
            let c = rhs(shift(t, b, h / 2.));
            let d = rhs(shift(t, c, h));
            t = shift(
                t,
                std::array::from_fn(|i| a[i] + 2. * (b[i] + c[i]) + d[i]),
                h / 6.,
            );
        }
        result.push(TARGET * t[0].exp());
    }
    result
}

fn gas(n: usize, temperature: f64) -> System {
    let side = (n as f64).cbrt().ceil() as usize;
    let xyz = (0..n)
        .map(|i| [i % side, i / side % side, i / (side * side)].map(|k| 6. * k as f64))
        .collect();
    let mut system = System::new(
        Cell::orthorhombic([6. * side as f64; 3]).unwrap(),
        vec!["Ar"; n],
        xyz,
    )
    .unwrap();
    // Common velocity keeps every separation fixed. The thermostat and
    // sampled temperature use all 3N degrees of freedom.
    let speed = (3. * KB * temperature / (system.masses[0] * MASS_VELOCITY_TO_EV)).sqrt();
    system.velocities.fill([speed, 0., 0.]);
    system
}

fn run(
    n: usize,
    tau: f64,
    stride: usize,
    backend: Backend,
    temperatures: &[f64],
    workers: usize,
    verbose: bool,
) -> (f64, f64) {
    let dt = stride as f64 / 4.;
    let steps = 400 / stride as u64;
    let options = Settings {
        dt,
        workers: common::workers_for(backend, workers),
        backend,
        sampling: Sampling::Energy(1),
        ensemble: Ensemble::NoseHoover {
            temperature: TARGET,
            tau,
        },
        ..Settings::default()
    };
    let build = || {
        Simulation::new(
            gas(n, temperatures[0]),
            Potential::LennardJones {
                epsilon: 1.,
                sigma: 1.,
                cutoff: 2.,
            },
            options,
        )
        .unwrap()
    };
    let mut sim = build();
    let initial = sim.sample().unwrap();
    common::close(initial.temperature, temperatures[0], 1e-10, 0.);
    assert_eq!(initial.bath_energy, Some(0.));
    let (mut temp, mut energy) = (0f64, 0f64);
    sim.run(steps, |frame| {
        let s = frame.sample;
        assert_eq!(s.potential, Some(0.));
        common::close(s.kinetic, frame.system.kinetic_energy(), 2e-10, 5e-13);
        temp = temp.max((s.temperature - temperatures[stride * s.step as usize]).abs());
        energy = energy
            .max((s.kinetic + s.bath_energy.unwrap() - initial.kinetic).abs() / (KB * TARGET));
    })
    .unwrap();
    assert_eq!(sim.statistics().force_evaluations, steps + 1);
    assert_eq!(sim.statistics().buffered_entries, 0);
    if n == 3000 && tau == 10. && temperatures[0] == 75. {
        let mut replay = build();
        replay.advance(13).unwrap();
        replay.advance(0).unwrap();
        replay.advance(steps - 30).unwrap();
        replay.advance(17).unwrap();
        assert_eq!(replay.sample(), sim.sample());
        assert_eq!(replay.system(), sim.system());
        assert_eq!(
            replay.statistics().neighbor_builds,
            sim.statistics().neighbor_builds
        );
        assert_eq!(replay.statistics().force_evaluations, steps + 1);
    }
    if verbose {
        let start = temperatures[0];
        eprintln!(
            "chain {backend:?} initial={start} n={n} tau={tau} dt={dt} T(100 fs)={:.10} K max|dT|={temp:.6e} K max|dH|={energy:.6e} kT",
            sim.sample().unwrap().temperature
        );
    }
    (temp, energy)
}

#[test]
fn chain_quench_against_converged_rk4() {
    // Limit this numerical stress test to 1 mK and 0.01 kBT for the
    // entire system, even for thousands of particles.
    let cases = [3000, 1000, 64, 8]
        .into_iter()
        .flat_map(|n| [10., 25., 100.].map(move |tau| (n, tau, 75.)))
        .chain([(3000, 10., 30.), (3000, 10., 1200.)]);
    for (n, tau, initial) in cases {
        let fine = reference(n, tau, initial, 512);
        let coarse = reference(n, tau, initial, 256);
        let difference = fine
            .iter()
            .zip(coarse)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        assert!(difference < 2e-8, "RK4 discrepancy {difference:e}");
        if n == 3000 && tau == 10. && initial == 75. {
            common::close(fine[400], 212.553780657, 1e-9, 0.);
        }
        for backend in common::backends() {
            let mut last = (f64::INFINITY, f64::INFINITY);
            for stride in [4, 2, 1] {
                let current = run(n, tau, stride, backend, &fine, 3, true);
                assert!(
                    current.0 < 1e-3 && current.1 < 1e-2,
                    "T and H errors {current:?}"
                );
                assert!(
                    current.0 <= last.0 + 1e-8 && current.1 <= last.1 + 1e-8,
                    "T and H errors {last:?} to {current:?}"
                );
                last = current;
            }
        }
    }
}

// A long comparison to a particular trajectory would be sensitive to
// initial roundoff. Instead compare to the continuous invariant. In this
// gas every particle has the same velocity along x throughout the run.
#[test]
fn extended_energy_through_many_coupling_times() {
    let long = std::env::var_os("RMD_CHAIN_LONG").is_some();
    let duration = if long { 1000 } else { 20 };
    let strides: &[u64] = if long { &[1, 2, 4] } else { &[1] };
    for backend in common::backends() {
        for n in [64, 3000] {
            for start in [75., 600.] {
                for tau in [10, 100] {
                    for &per_fs in strides {
                        let dt = 1. / per_fs as f64;
                        let steps = duration * tau * per_fs;
                        let settings = Settings {
                            dt,
                            ensemble: Ensemble::NoseHoover {
                                temperature: TARGET,
                                tau: tau as f64,
                            },
                            sampling: Sampling::Energy(1),
                            backend,
                            ..Settings::default()
                        };
                        let law = Potential::LennardJones {
                            epsilon: 1.,
                            sigma: 1.,
                            cutoff: 2.,
                        };
                        let mut sim = Simulation::new(gas(n, start), law, settings).unwrap();
                        let mass = sim.system().masses[0] * n as f64 * MASS_VELOCITY_TO_EV;
                        let initial = 1.5 * n as f64 * KB * start;
                        let mut peak = 0_f64;
                        let mut last = 0.;
                        sim.run(steps, |frame| {
                            let s = frame.sample;
                            let vx = frame.system.velocities[0][0];
                            let kinetic = 0.5 * mass * vx * vx;
                            common::close(s.kinetic, kinetic, 2e-10, 5e-13);
                            assert_eq!(s.potential, Some(0.));
                            last = (kinetic + s.bath_energy.unwrap() - initial) / (KB * TARGET);
                            assert!(last.is_finite());
                            peak = peak.max(last.abs());
                        })
                        .unwrap();
                        let v = &sim.system().velocities;
                        assert!(v.iter().all(|&x| x == v[0]));
                        assert_eq!(sim.statistics().buffered_entries, 0);
                        assert_eq!(sim.statistics().force_evaluations, steps + 1);
                        eprintln!(
                            "{backend:?} n={n} T0={start} tau={tau} dt={dt} steps={steps} peak={peak:.6e} final={last:.6e} kT"
                        );
                        assert!(peak < 0.01);
                    }
                }
            }
        }
    }
}

#[test]
fn kinetic_temperature_for_identical_translations_in_large_gases() {
    // All terms are equal. A long sequential sum loses enough low bits
    // to bias the initial temperature and the thermostat's input.
    for backend in common::backends() {
        for n in [5000, 5007] {
            for temperature in [800., 1200.] {
                let mut sim = Simulation::new(
                    gas(n, temperature),
                    Potential::LennardJones {
                        epsilon: 1.,
                        sigma: 1.,
                        cutoff: 2.,
                    },
                    Settings {
                        dt: 1.,
                        backend,
                        sampling: Sampling::Kinetic(1),
                        ..Settings::default()
                    },
                )
                .unwrap();
                for _ in 0..4 {
                    let direct = sim.system().kinetic_energy() / (1.5 * KB * n as f64);
                    common::close(sim.sample().unwrap().temperature, temperature, 1e-10, 0.);
                    common::close(direct, temperature, 1e-10, 0.);
                    sim.advance(1).unwrap();
                }
            }
        }
    }
}

#[test]
fn large_cold_quenches_and_small_systems_with_strong_coupling() {
    // These are independent stress cases found by sweeping the force-free
    // ODE between the sizes and starting temperatures in the main test.
    let mut peaks = (0_f64, 0_f64);
    for (n, initial) in [
        (1, 720.),
        (8, 225.),
        (8, 1000.),
        (8, 1200.),
        (17, 1200.),
        (637, 1200.),
        (2704, 30.),
        (5000, 30.),
        (5000, 800.),
    ] {
        let fine = reference(n, 10., initial, 512);
        let coarse = reference(n, 10., initial, 256);
        for (&x, y) in fine.iter().zip(coarse) {
            common::close(x, y, 2e-8, 0.);
        }
        for backend in common::backends() {
            for stride in [4, 2, 1] {
                let (dt, dh) = run(n, 10., stride, backend, &fine, 3, true);
                peaks.0 = peaks.0.max(dt);
                peaks.1 = peaks.1.max(dh);
            }
        }
    }
    assert!(peaks.0 < 1e-3 && peaks.1 < 1e-2, "T and H errors {peaks:?}");
    if std::env::var_os("RMD_CHAIN_SWEEP").is_some() {
        extended_sweep();
    }
}

/// The extended grid takes minutes. Use one worker to avoid timing
/// thread startup in tens of thousands of independent gas simulations.
fn extended_sweep() {
    let sizes = (1..=64).chain([
        80, 108, 124, 145, 192, 217, 255, 318, 419, 500, 637, 820, 910, 1000, 1111, 1450, 1666,
        2000, 2354, 2475, 2704, 2900, 3000, 3500, 4000, 5000,
    ]);
    let starts = [
        30., 45., 75., 125., 150., 200., 225., 260., 295., 315., 350., 410., 450., 525., 600.,
        720., 800., 900., 1000., 1100., 1200.,
    ];
    let (mut count, mut peak_t, mut peak_h, mut peak_rk) = (0, 0_f64, 0_f64, 0_f64);
    for n in sizes {
        for tau in [10., 13., 20., 25., 50., 75., 100.] {
            for initial in starts {
                let fine = reference(n, tau, initial, 512);
                let coarse = reference(n, tau, initial, 256);
                for (&x, y) in fine.iter().zip(coarse) {
                    peak_rk = peak_rk.max((x - y).abs());
                    assert!(
                        peak_rk < 2e-8,
                        "RK4: {peak_rk:e} K at n={n}, tau={tau}, initial={initial}"
                    );
                }
                for backend in common::backends() {
                    for stride in [4, 2, 1] {
                        let (dt, dh) = run(n, tau, stride, backend, &fine, 1, false);
                        assert!(
                            dt < 1e-3 && dh < 1e-2,
                            "{backend:?}, n={n}, tau={tau}, initial={initial}, stride={stride}: {dt:e} K, {dh:e} kT"
                        );
                        count += 1;
                        peak_t = peak_t.max(dt);
                        peak_h = peak_h.max(dh);
                    }
                }
            }
        }
        eprintln!(
            "through n={n}, {count} trajectories, peak errors {peak_t:.6e} K, {peak_h:.6e} kT, RK4 {peak_rk:.6e} K"
        );
    }
}
