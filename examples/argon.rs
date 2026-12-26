//! Run from the repository root with `cargo run --release --example argon -- --backend portable`.
//! The optional arguments are the pair law (lj or morse) and worker count.
mod support;
use rusty_md::{Ensemble, Potential, Sampling, Settings, Simulation, System};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let backend = support::backend(&mut args)?;
    let law = match args.next().as_deref().unwrap_or("lj") {
        "lj" => Potential::LennardJones {
            epsilon: 0.01032,
            sigma: 3.405,
            cutoff: 8.5,
        },
        "morse" => Potential::Morse {
            depth: 0.0108,
            alpha: 1.55,
            equilibrium: 3.8,
            cutoff: 8.5,
        },
        _ => return Err("choose lj or morse".into()),
    };
    let workers = args.next().map(|s| s.parse()).transpose()?.unwrap_or(1);
    let mut system = System::read_xyz("tests/fixtures/synthetic/models/triclinic/Ar_500.xyz")?;
    system.thermalize(45., 123)?;
    let mut md = Simulation::new(
        system,
        law,
        Settings {
            backend,
            workers,
            ensemble: Ensemble::NoseHoover {
                temperature: 35.,
                tau: 100.,
            },
            sampling: Sampling::Full(250),
            ..Settings::default()
        },
    )?;
    println!("# time_fs T_K kinetic_eV potential_eV trace_W_eV");
    md.run(2500, |frame| {
        let s = frame.sample;
        let w = s.virial.unwrap();
        println!(
            "{:.1} {:.5} {:.8} {:.8} {:.8}",
            s.time,
            s.temperature,
            s.kinetic,
            s.potential.unwrap(),
            w[0][0] + w[1][1] + w[2][2]
        );
    })?;
    let stats = md.statistics();
    eprintln!(
        "{} force evaluations and {} list builds",
        stats.force_evaluations, stats.neighbor_builds
    );
    Ok(())
}
