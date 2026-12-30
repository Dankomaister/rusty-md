//! Global and species temperatures during relaxation of the supplied FeCH system.
//! These are observations of a transient, with no assumption of equipartition.
mod validation_backend;
use rusty_md::{
    Backend, Ensemble, KB, MASS_VELOCITY_TO_EV, Nep4, Result, Sampling, Settings, System,
};
use std::collections::BTreeMap;

fn main() -> Result<()> {
    let system = System::read_xyz("assets/nep/FeCH/model.xyz")?;
    let model = Nep4::read("assets/nep/FeCH/nep.txt")?;
    let backend = if let Some(b) = validation_backend::required_cuda() {
        b
    } else if Backend::Avx512.is_available() {
        Backend::Avx512
    } else {
        Backend::Portable
    };
    println!(
        "{backend:?} with {} host workers",
        validation_backend::workers(backend, 8)
    );
    let prepare = |denom: u64, ensemble, interval| {
        validation_backend::start(
            system.clone(),
            model.clone(),
            Settings {
                backend,
                workers: 8,
                dt: 1. / denom as f64,
                skin: 0.6,
                ensemble,
                sampling: Sampling::Energy(interval),
            },
            None,
            Some((300., 4815)),
        )
    };
    // Same starting state and duration at each resolution.
    for denom in [1, 2, 4, 8] {
        let mut md = prepare(denom, Ensemble::Nve, 1)?;
        let initial = md.sample().unwrap().total_energy().unwrap();
        let mut peak = 0_f64;
        md.run(500 * denom, |f| {
            peak = peak.max((f.sample.total_energy().unwrap() - initial).abs());
        })?;
        let excursion = peak * 1000. / system.positions.len() as f64;
        println!(
            "NVE at {} fs, max |ΔE| {excursion:.6} meV/atom",
            1. / denom as f64
        );
    }
    let chains = Ensemble::NoseHoover {
        temperature: 300.,
        tau: 100.,
    };
    let rescale = Ensemble::Svr {
        temperature: 300.,
        tau: 100.,
        seed: 507,
    };
    for (name, control) in [("NHC", chains), ("SVR", rescale)] {
        for denom in [1, 2, 4] {
            let mut md = prepare(denom, control, 25 * denom)?;
            // 120,000 steps. Report separate 10 ps blocks, every 25 fs.
            for block in 1..=12 / denom {
                let mut groups = BTreeMap::new();
                let mut total = 0.;
                let mut samples = 0;
                md.run(10_000 * denom, |f| {
                    let mut sum = 0.;
                    let pairs = f.system.masses.iter().zip(&f.system.velocities);
                    for (element, (&m, v)) in system.species.iter().zip(pairs) {
                        let t = m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) * MASS_VELOCITY_TO_EV
                            / (3. * KB);
                        let (count, subtotal) = groups.entry(element).or_insert((0_u64, 0.));
                        *count += 1;
                        *subtotal += t;
                        sum += t;
                    }
                    assert!(
                        (sum / system.positions.len() as f64 - f.sample.temperature).abs() < 1e-9
                    );
                    total += f.sample.temperature;
                    samples += 1;
                })?;
                assert_eq!(samples, 400);
                let dt = 1. / denom as f64;
                print!(
                    "{name} dt {dt} fs through {} ps, mean {:.4} K",
                    10 * block,
                    total / 400.
                );
                for (symbol, (count, subtotal)) in groups {
                    print!(" {symbol} {:.3} K", subtotal / count as f64);
                }
                println!();
            }
            assert_eq!(md.statistics().force_evaluations, 120_001);
        }
    }
    Ok(())
}
