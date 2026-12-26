//! Run a NEP4 potential with global stochastic rescaling.
//! Use --backend portable|avx512, then an optional input directory and worker count.
//! The default network is a synthetic test case.
mod support;
use rusty_md::{Ensemble, Frame, Nep4, Sampling, Settings, Simulation, System};
use std::path::PathBuf;

fn report(frame: Frame<'_>) {
    let peak = frame
        .forces
        .iter()
        .map(|f| f.iter().map(|x| x * x).sum::<f64>())
        .fold(0., f64::max)
        .sqrt();
    let s = frame.sample;
    println!(
        "{} {:.4} {:.9} {:.6}",
        s.step,
        s.temperature,
        s.total_energy().unwrap(),
        peak
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let backend = support::backend(&mut args)?;
    let dir = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "tests/fixtures/synthetic/nep/FeC".into()),
    );
    let workers = args.next().map(|s| s.parse()).transpose()?.unwrap_or(1);
    let model = Nep4::read(dir.join("nep.txt"))?;
    let mut system = System::read_xyz(dir.join("model.xyz"))?;
    system.thermalize(300., 1234)?;
    let mut md = Simulation::new(
        system,
        model,
        Settings {
            backend,
            workers,
            dt: 0.5,
            ensemble: Ensemble::Svr {
                temperature: 300.,
                tau: 100.,
                seed: 777,
            },
            sampling: Sampling::Energy(10),
            ..Settings::default()
        },
    )?;
    eprintln!(
        "{backend:?} with {workers} worker(s), initial U = {:.8} eV",
        md.sample().unwrap().potential.unwrap()
    );
    println!("# step T_K total_energy_eV max_force_eV_per_angstrom");
    // The sample schedule continues at steps 40, 50, ... in segment two.
    md.run(35, report)?;
    md.run(65, report)?;
    assert_eq!(md.statistics().force_evaluations, 101);
    Ok(())
}
