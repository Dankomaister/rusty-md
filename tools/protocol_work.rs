//! Replay generated protocols outside the timer to compare physical work.
//! Their file outputs are written normally, including replacement on first use.
use rusty_md::{Backend, Protocol};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [backend, workers, first, rest @ ..] = &args[..] else {
        return Err("expected portable|avx512 WORKERS SCRIPT...".into());
    };
    let backend = match backend.as_str() {
        "portable" => Backend::Portable,
        "avx512" => Backend::Avx512,
        _ => return Err("choose portable or avx512".into()),
    };
    let workers = workers.parse()?;
    println!(
        "script backend steps edits forces energies virials builds last_entries active_workers"
    );
    for path in std::iter::once(first).chain(rest) {
        let run = Protocol::read(path)?.execute(backend, workers, std::io::sink())?;
        let stats = run.simulation.statistics();
        println!(
            "{path:?} {backend:?} {} {} {} {} {} {} {} {}",
            run.simulation.step(),
            stats.particle_edits,
            stats.force_evaluations,
            stats.energy_evaluations,
            stats.virial_evaluations,
            stats.neighbor_builds,
            stats.buffered_entries,
            stats.active_workers,
        );
    }
    Ok(())
}
