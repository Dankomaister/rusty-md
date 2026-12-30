//! An interacting solid with a well separated first shell. Check both the
//! velocity distribution and the positions sampled by the thermostats.
mod common;
use common::backends;
use rusty_md::{
    Backend, Ensemble, KB, MASS_VELOCITY_TO_EV, Potential, Sampling, Settings, Simulation, System,
};

const DEPTH: f64 = 0.0108;
const ALPHA: f64 = 1.55;
const R0: f64 = 3.8;
const RC: f64 = 4.65;
const TEMP: f64 = 10.;

fn separation2(a: &[f64; 3], b: &[f64; 3], l: f64) -> f64 {
    let mut r2 = 0.;
    for k in 0..3 {
        let x = a[k] - b[k];
        r2 += (x - (x / l).round() * l).powi(2);
    }
    r2
}

// Independent Metropolis sampler. A perfect crystal has no thermal
// potential energy. Give both positions and velocities a thermal start.
fn equilibrium(mut s: System, rep: u64) -> System {
    let mut seed = 0x8422_8839_0cef_ab1d ^ rep;
    let mut uniform = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 12) as f64 + 0.5) * 2f64.powi(-52)
    };
    let l = s.cell.vectors()[0][0];
    for _ in 0..200 {
        for i in 0..s.positions.len() {
            let at = |a| {
                let mut e = 0.;
                for (j, b) in s.positions.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let r2 = separation2(&a, b, l);
                    if r2 < RC * RC {
                        let x = ALPHA * (R0 - r2.sqrt());
                        e += DEPTH * ((2. * x).exp() - 2. * x.exp());
                    }
                }
                e
            };
            let pos = s.positions[i];
            let trial = pos.map(|x| x + 0.2 * (uniform() - 0.5));
            let delta = at(trial) - at(pos);
            if delta < -KB * TEMP * uniform().ln() {
                s.positions[i] = trial;
            }
        }
    }
    s.thermalize(TEMP, 1551 + rep).unwrap();
    s
}

// Independent trace of the Cartesian potential Hessian. The crystal is
// cubic and 2 rc < L, allowing a direct minimum-image sum. Count shells
// to detect incursions into the discontinuous region of the potential.
fn laplacian(s: &System) -> f64 {
    let l = s.cell.vectors()[0][0];
    assert!(2. * RC < l);
    let mut trace = 0.;
    let mut bonds = 0;
    for (i, a) in s.positions.iter().enumerate() {
        for b in &s.positions[..i] {
            let r2 = separation2(a, b, l);
            if r2 < RC * RC {
                let r = r2.sqrt();
                let z = (-ALPHA * (r - R0)).exp();
                let du = 2. * ALPHA * DEPTH * (z - z * z);
                let ddu = 2. * ALPHA * ALPHA * DEPTH * (2. * z * z - z);
                trace += 2. * (ddu + 2. * du / r);
                bonds += 1;
            }
        }
    }
    assert_eq!(bonds, 6 * s.positions.len());
    trace
}

fn check(inputs: &[System], backend: Backend, workers: usize, stochastic: bool, cold: bool) {
    // Canonical integration by parts gives <|grad U|²> = kT <laplacian U>.
    // Take the ratio of the two ensemble sums.
    let s = &inputs[0];
    let law = Potential::Morse {
        depth: DEPTH,
        alpha: ALPHA,
        equilibrium: R0,
        cutoff: RC,
    };
    let expected_sd = TEMP * (2. / (3 * s.masses.len()) as f64).sqrt();
    let (mut x, mut x2, mut force2, mut trace, mut com, mut n) = (0., 0., 0., 0., 0., 0.);
    for (rep, initial) in inputs.iter().enumerate() {
        let ensemble = if stochastic {
            Ensemble::Svr {
                temperature: TEMP,
                tau: 80.,
                seed: 8135 + rep as u64,
            }
        } else {
            Ensemble::NoseHoover {
                temperature: TEMP,
                tau: 80.,
            }
        };
        let mut sim = Simulation::new(
            initial.clone(),
            law.clone(),
            Settings {
                backend,
                workers,
                ensemble,
                dt: 2.,
                sampling: Sampling::Kinetic(50),
                ..Settings::default()
            },
        )
        .unwrap();
        sim.advance(if cold { 20_000 } else { 10_000 }).unwrap();
        sim.run(if cold { 150_000 } else { 30_000 }, |frame| {
            let t = frame.sample.temperature;
            x += t;
            x2 += t * t;
            n += 1.;
            force2 += frame.forces.iter().flatten().map(|f| f * f).sum::<f64>();
            trace += laplacian(frame.system);
            // Equal masses. This diagnostic leaves 3N in the
            // integrator and does not alter any velocity.
            let v = &frame.system.velocities;
            let vcm2 = (0..3)
                .map(|a| (v.iter().map(|u| u[a]).sum::<f64>() / v.len() as f64).powi(2))
                .sum::<f64>();
            com += vcm2 * s.masses[0] * MASS_VELOCITY_TO_EV / (3. * KB);
        })
        .unwrap();
    }
    let mean = x / n;
    let sd = (x2 / n - mean * mean).sqrt();
    let config = force2 / (KB * trace);
    let atoms = s.masses.len() as f64;
    let internal = (mean - com / n) * atoms / (atoms - 1.);
    let thermostat = if stochastic { "SVR" } else { "NHC" };
    eprintln!(
        "{backend:?} {workers} {thermostat} cold={cold}, <T>={mean:.6}, sd(T)={sd:.6}, T_config={config:.6}, T_internal={internal:.6}, expected {TEMP} ± {expected_sd:.6}"
    );
    // For the far-from-equilibrium start only internal modes
    // exchange energy with positions, and COM drift can persist.
    if !cold {
        assert!((config / TEMP - 1.).abs() < 0.04);
    }
    assert!((config / internal - 1.).abs() < 0.02);
    assert!((mean / TEMP - 1.).abs() < 0.015);
    assert!((sd / expected_sd - 1.).abs() < 0.15);
}

#[test]
fn morse_configurational_and_kinetic_temperatures() {
    // The global scale affects both center-of-mass motion and internal
    // velocities. Their energy partition decorrelates slowly, so test
    // several independent thermal starts and a cold crystal separately.
    let mut crystal = System::read_xyz(common::data("models/orthorhombic/Ar_108.xyz")).unwrap();
    let starts: Vec<_> = (0..8)
        .map(|rep| equilibrium(crystal.clone(), rep))
        .collect();
    crystal.thermalize(18., 1551).unwrap();
    for backend in backends() {
        for stochastic in [false, true] {
            for &workers in common::worker_counts(backend, &[1, 4]) {
                check(&starts, backend, workers, stochastic, false);
            }
            check(std::slice::from_ref(&crystal), backend, 1, stochastic, true);
        }
    }
}

#[test]
fn periodic_nep_silicon_kinetic_distribution() {
    // Diamond conventional cell. Both descriptor spheres reach beyond
    // half a cell height. Use the supplied general NEP4 fit with ZBL.
    use rusty_md::{Cell, Nep4};
    const SIDE: f64 = 5.43;
    const TARGET: f64 = 300.;
    let positions = [0., 0.25]
        .into_iter()
        .flat_map(|shift| {
            [[0., 0., 0.], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]]
                .map(|site| site.map(|v| (v + shift) * SIDE))
        })
        .collect();
    let crystal =
        System::new(Cell::orthorhombic([SIDE; 3]).unwrap(), ["Si"; 8], positions).unwrap();
    let model = Nep4::read(common::model("YC")).unwrap();
    let expected_sd = TARGET / 12.0_f64.sqrt();
    for backend in backends() {
        for &workers in common::worker_counts(backend, &[1, 3]) {
            for stochastic in [false, true] {
                let mut n = 0.;
                let mut first = 0.;
                let mut second = 0.;
                for rep in 0..4 {
                    let mut system = crystal.clone();
                    system.thermalize(TARGET, 239 + rep).unwrap();
                    let ensemble = if stochastic {
                        Ensemble::Svr {
                            temperature: TARGET,
                            tau: 30.,
                            seed: 7549 + rep,
                        }
                    } else {
                        Ensemble::NoseHoover {
                            temperature: TARGET,
                            tau: 30.,
                        }
                    };
                    let mut sim = Simulation::new(
                        system,
                        model.clone(),
                        Settings {
                            backend,
                            workers,
                            ensemble,
                            dt: 1.5,
                            sampling: Sampling::Kinetic(8),
                            ..Settings::default()
                        },
                    )
                    .unwrap();
                    sim.advance(4000).unwrap();
                    sim.run(16000, |frame| {
                        let t = frame.sample.temperature;
                        n += 1.;
                        first += t;
                        second += t * t;
                        common::close(
                            frame.sample.kinetic,
                            frame.system.kinetic_energy(),
                            2e-14,
                            2e-14,
                        );
                    })
                    .unwrap();
                    let work = sim.statistics();
                    assert!(work.neighbor_builds > 10);
                    assert_eq!(work.energy_evaluations, 0);
                    assert_eq!(work.virial_evaluations, 0);
                }
                let mean = first / n;
                let sd = (second / n - mean * mean).sqrt();
                let control = if stochastic { "SVR" } else { "NHC" };
                eprintln!(
                    "Si {backend:?} ×{workers} {control} <T>={mean:.5}, sd(T)={sd:.5}, expected {TARGET} ± {expected_sd:.5}"
                );
                // Each setting includes 96,000 fs of production. Allow
                // fluctuations correlated across several sampling intervals.
                assert!((mean - TARGET).abs() < 12.);
                assert!((sd / expected_sd - 1.).abs() < 0.15);
            }
        }
    }
}
