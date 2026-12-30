//! Replay an SVR trajectory in irregular segments. Arguments select
//! the backend, lj or a NEP directory, step count and number of workers.
//! Uses the 1 fs timing convention. Assess convergence for production use.
mod support;
use rusty_md::{
    Ensemble, Initialization, KB, MASS_VELOCITY_TO_EV, Nep4, Potential, Sampling, Simulation,
    SimulationSpec, System,
};
use std::collections::BTreeMap;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1).peekable();
    let backend = support::backend(&mut args)?;
    let case = args.next().unwrap_or_else(|| "lj".into());
    let steps: u64 = args.next().map(|s| s.parse()).transpose()?.unwrap_or(5000);
    let workers = args.next().map(|s| s.parse()).transpose()?.unwrap_or(1);
    if steps < 400 || args.next().is_some() {
        return Err("usage: continuity --backend portable|avx512|cuda [--devices IDS] [lj|NEP_DIRECTORY] [STEPS >= 400] [WORKERS]".into());
    }
    let (system, potential, temperature) = if case == "lj" {
        (
            System::read_xyz("tests/fixtures/synthetic/models/orthorhombic/Ar_500.xyz")?,
            Potential::LennardJones {
                epsilon: 0.01032,
                sigma: 3.405,
                cutoff: 8.5,
            },
            35.,
        )
    } else {
        let dir = Path::new(&case);
        (
            System::read_xyz(dir.join("model.xyz"))?,
            Nep4::read(dir.join("nep.txt"))?.into(),
            300.,
        )
    };
    let spec = SimulationSpec {
        system,
        potential,
        dt: 1.,
        skin: 0.6,
        ensemble: Ensemble::Svr {
            temperature,
            tau: 100.,
            seed: 507,
        },
    };
    let prepare = || {
        spec.clone().start_with(
            backend,
            workers,
            Sampling::Energy(100),
            Initialization {
                repeats: None,
                thermal: Some((temperature, 4815)),
            },
        )
    };
    let system = &spec.system;
    let mut whole = prepare()?;
    let mut samples = Vec::new();
    whole.advance(50)?;
    let builds = whole.statistics().neighbor_builds;
    whole.run_samples(steps, |sample| samples.push(sample))?;

    // The validation replay requests complete frames so the example can
    // independently check kinetic energy and per-species statistics.
    let mut replay = prepare()?;
    let mut expected = samples.iter();
    let mut error = 0f64;
    let (mut count, mut mean, mut m2) = (0u64, 0., 0.);
    let mut speeds = vec![0.; system.positions.len()];
    while replay.step() < whole.step() {
        replay.run((whole.step() - replay.step()).min(2333), |f| {
            let s = f.sample;
            assert_eq!(expected.next(), Some(&s));
            error = error.max((s.kinetic - f.system.kinetic_energy()).abs());
            if s.step > 50 + steps / 2 {
                // Online mean and sample variance over the second half.
                count += 1;
                let delta = s.temperature - mean;
                mean += delta / count as f64;
                m2 += delta * (s.temperature - mean);
                for (sum, [x, y, z]) in speeds.iter_mut().zip(&f.system.velocities) {
                    *sum += x * x + y * y + z * z;
                }
            }
        })?;
    }
    assert!(expected.next().is_none());
    assert_eq!(whole.system(), replay.system());
    assert_eq!(whole.forces(), replay.forces());
    // Wall-clock profiling, when enabled, varies between these runs.
    let work = |sim: &Simulation| {
        let s = sim.statistics();
        (
            s.force_evaluations,
            s.energy_evaluations,
            s.virial_evaluations,
            s.neighbor_builds,
            s.active_workers,
            s.buffered_entries,
        )
    };
    assert_eq!(work(&whole), work(&replay));
    let stats = whole.statistics();
    let sd = (m2 / (count - 1) as f64).sqrt();
    println!(
        "{case} {backend:?} {steps} steps, {} builds, {} entries, final K {:.12} eV",
        stats.neighbor_builds - builds,
        stats.buffered_entries,
        whole.kinetic_energy()?
    );
    println!(
        "  {count} samples in second half, T {mean:.5} K, SD {sd:.5} K, max |ΔK| {error:.3e} eV"
    );
    // A global thermostat can leave groups at different temperatures.
    let mut groups = BTreeMap::new();
    for ((symbol, mass), speed2) in system.species.iter().zip(&system.masses).zip(speeds) {
        let (n, sum) = groups.entry(symbol).or_insert((0, 0.));
        *n += 1;
        *sum += mass * speed2;
    }
    for (symbol, (n, sum)) in groups {
        let t = sum * MASS_VELOCITY_TO_EV / (3. * KB * count as f64 * n as f64);
        println!("  {symbol} ({n} atoms) mean T {t:.3} K");
    }
    Ok(())
}
