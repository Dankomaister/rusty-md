//! Compile unchanged against either release library. Time only measurements
//! at a completed ballistic state with nonzero displacement and shear.
use rusty_md::{Analysis, Backend, Cell, Measurement, Potential, Settings, Simulation, System};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [backend, atoms, samples] = &args[..] else {
        panic!("portable|avx512 ATOMS SAMPLES")
    };
    let backend = match backend.as_str() {
        "portable" => Backend::Portable,
        "avx512" => Backend::Avx512,
        _ => panic!("unknown backend"),
    };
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
    system.thermalize(310., 45).unwrap();
    system.ids.reverse();
    let mut md = Simulation::new(
        system,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 2.,
        },
        Settings {
            backend,
            ..Settings::default()
        },
    )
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
