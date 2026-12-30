//! Run from the repository root with `cargo run --release --example argon -- --backend portable`.
//! The optional arguments are the pair law (lj or morse) and worker count.
mod support;
use rusty_md::{Ensemble, Initialization, Potential, Sampling, SimulationSpec, System};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1).peekable();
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
    if args.next().is_some() {
        return Err("unexpected argument after worker count".into());
    }
    let system = System::read_xyz("tests/fixtures/synthetic/models/triclinic/Ar_500.xyz")?;
    let mut spec = SimulationSpec::new(system, law);
    spec.ensemble = Ensemble::NoseHoover {
        temperature: 35.,
        tau: 100.,
    };
    let mut md = spec.start_with(
        backend,
        workers,
        Sampling::Full(250),
        Initialization {
            thermal: Some((45., 123)),
            repeats: None,
        },
    )?;
    println!("# time_fs T_K kinetic_eV potential_eV trace_W_eV");
    // Only scalar samples cross the device boundary, once per 250 steps.
    md.run_samples(2500, |s| {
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
