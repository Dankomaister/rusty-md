//! Standalone driver for old and new release libraries. See the protocol benchmarks.
use rusty_md::{
    Analysis, Atom, Backend, Measurement, Nep4, Potential, Sampling, Settings, Simulation, System,
};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [backend, workers, xyz, model, cutoff, bins, samples, mode] = &args[..] else {
        panic!(
            "expected portable|avx512 WORKERS XYZ MODEL|lj CUTOFF BINS SAMPLES fixed|edit|warm-edit"
        )
    };
    let backend = match &**backend {
        "portable" => Backend::Portable,
        "avx512" => Backend::Avx512,
        _ => panic!("expected portable or avx512"),
    };
    let workers = workers.parse().unwrap();
    let potential = if model == "lj" {
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 7.,
        }
    } else {
        Nep4::read(model).unwrap().into()
    };
    let mut system = System::read_xyz(xyz).unwrap();
    system.thermalize(300., 4815).unwrap();
    let mut md = Simulation::new(
        system,
        potential,
        Settings {
            backend,
            workers,
            sampling: Sampling::None,
            ..Settings::default()
        },
    )
    .unwrap();
    let samples: usize = samples.parse().unwrap();
    let mut rdf = Measurement::new(
        Analysis::Rdf {
            cutoff: cutoff.parse().unwrap(),
            bins: bins.parse().unwrap(),
        },
        &md,
    )
    .unwrap();
    for _ in 0..3 {
        black_box(rdf.sample(&md).unwrap());
    }
    let elapsed = match mode.as_str() {
        "fixed" => {
            let start = Instant::now();
            for _ in 0..samples {
                black_box(rdf.sample(&md).unwrap());
            }
            start.elapsed()
        }
        "edit" | "warm-edit" => {
            // Measure just the histogram, after each membership change.
            let s = md.system();
            let i = s.ids.len() - 1;
            let atom = Atom {
                species: s.species[i].clone(),
                position: s.positions[i],
                velocity: s.velocities[i],
                mass: s.masses[i],
            };
            let mut id = s.ids[i];
            let mut elapsed = std::time::Duration::ZERO;
            for k in 0..samples {
                if k % 2 == 0 {
                    md.delete(id).unwrap();
                } else {
                    id = md.insert(atom.clone()).unwrap();
                }
                // Compare the first and second histogram at identical edited
                // positions. Neither the edit nor an extra read is timed.
                if mode == "warm-edit" {
                    black_box(rdf.sample(&md).unwrap());
                }
                let start = Instant::now();
                black_box(rdf.sample(&md).unwrap());
                elapsed += start.elapsed();
            }
            elapsed
        }
        _ => panic!("expected fixed, edit or warm-edit"),
    };
    let us = elapsed.as_secs_f64() * 1e6 / samples as f64;
    let checksum: f64 = rdf
        .reading()
        .unwrap()
        .values
        .iter()
        .enumerate()
        .map(|(i, g)| (i + 1) as f64 * g)
        .sum();
    println!("{us:.6} {checksum:.16e}");
}
