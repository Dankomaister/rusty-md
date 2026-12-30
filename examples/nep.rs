//! Run a NEP4 potential with global stochastic rescaling.
//! Use --backend portable|avx512|cuda [--devices IDS], then an optional input directory and worker count.
//! The default network is a synthetic test case.
mod support;
use rusty_md::{Ensemble, Initialization, Nep4, Sampling, SimulationSpec, System};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1).peekable();
    let backend = support::backend(&mut args)?;
    let dir = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "tests/fixtures/synthetic/nep/FeC".into()),
    );
    let workers = args.next().map(|s| s.parse()).transpose()?.unwrap_or(1);
    if args.next().is_some() {
        return Err("unexpected argument after worker count".into());
    }
    let model = Nep4::read(dir.join("nep.txt"))?;
    let system = System::read_xyz(dir.join("model.xyz"))?;
    let mut spec = SimulationSpec::new(system, model);
    spec.dt = 0.5;
    spec.ensemble = Ensemble::Svr {
        temperature: 300.,
        tau: 100.,
        seed: 777,
    };
    let mut md = spec.start_with(
        backend,
        workers,
        Sampling::Energy(10),
        Initialization {
            thermal: Some((300., 1234)),
            repeats: None,
        },
    )?;
    eprintln!(
        "{backend:?} with {workers} worker(s), initial U = {:.8} eV",
        md.try_sample()?.unwrap().potential.unwrap()
    );
    println!("# step T_K total_energy_eV max_force_eV_per_angstrom");
    // The sample schedule continues at steps 40, 50, ... in segment two.
    for end in [35, 100] {
        while md.step() < end {
            md.advance((10 - md.step() % 10).min(end - md.step()))?;
            if let Some(s) = md.try_sample()? {
                // Request a device reduction of the peak, keeping the force rows resident.
                println!(
                    "{} {:.4} {:.9} {:.6}",
                    s.step,
                    s.temperature,
                    s.total_energy().unwrap(),
                    md.max_force()?
                );
            }
        }
    }
    assert_eq!(md.statistics().force_evaluations, 101);
    Ok(())
}
