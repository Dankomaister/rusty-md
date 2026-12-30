//! Compile unchanged against either release library. Time only measurements
//! at a completed ballistic state with nonzero displacement and shear.
mod bench_backend;
use rusty_md::{Analysis, Cell, Measurement, Potential, Settings, Simulation, System};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (backend, atoms, samples, supplied) = match &args[..] {
        [backend, atoms, samples] => (backend, atoms, samples, false),
        [backend, atoms, samples, opt] if opt == "supplied" => (backend, atoms, samples, true),
        _ => panic!("portable|avx512|cuda[:ID,...] ATOMS SAMPLES [supplied]"),
    };
    let backend = bench_backend::parse(backend);
    let n: usize = atoms.parse().unwrap();
    let count: usize = samples.parse().unwrap();
    let side = (n as f64).cbrt().ceil() as usize + 1;
    let points = (0..n)
        .map(|i| [i % side, i / side % side, i / (side * side)].map(|x| 4. * x as f64))
        .collect();
    let mut system = System::new(
        Cell::orthorhombic([side as f64 * 4.; 3]).unwrap(),
        vec!["Ar"; n],
        points,
    )
    .unwrap();
    system.ids.reverse();
    let potential = Potential::LennardJones {
        epsilon: 0.,
        sigma: 1.,
        cutoff: 2.,
    };
    let settings = Settings {
        backend,
        ..Settings::default()
    };
    let mut md = if supplied {
        // Compare libraries on either side of the change to ID-keyed
        // Maxwell draws while retaining reversed, nontrivial identities.
        for (i, v) in system.velocities.iter_mut().enumerate() {
            let sign = if i % 2 == 0 { 1. } else { -1. };
            let speed = sign * (1 + i % 16) as f64 / 4096.;
            *v = [speed, speed * 0.5, speed * 0.25];
        }
        Simulation::new(system, potential, settings)
    } else {
        bench_backend::thermal(system, potential, settings, 310., 45)
    }
    .unwrap();
    let mut tests = [
        ("msd", Analysis::Msd),
        ("diffusion", Analysis::Diffusion),
        ("viscosity", Analysis::Viscosity { temperature: 310. }),
    ]
    .map(|(name, kind)| (name, Measurement::new(kind, &md).unwrap()));
    md.advance(1).unwrap();
    for (name, measurement) in &mut tests {
        let measure = |measurement: &mut Measurement| {
            black_box(measurement.sample(black_box(&md)).unwrap().values[0]);
        };
        for _ in 0..10 {
            measure(measurement);
        }
        let start = Instant::now();
        for _ in 0..count {
            measure(measurement);
        }
        let us = start.elapsed().as_secs_f64() * 1e6 / count as f64;
        println!(
            "{name} {us:.7} {:.16e}",
            measurement.reading().unwrap().values[0]
        );
    }
}
