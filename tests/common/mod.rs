#![allow(dead_code)]
mod corpus;
pub use corpus::*;
use rusty_md::{Backend, Cell, Ensemble, Potential, Settings, Simulation, System, Vec3};

pub fn backends() -> Vec<Backend> {
    [Backend::Portable, Backend::Avx512]
        .into_iter()
        .filter(|b| b.is_available())
        .collect()
}
pub fn laws() -> [Potential; 2] {
    [
        Potential::LennardJones {
            epsilon: 0.01032,
            sigma: 3.405,
            cutoff: 8.5,
        },
        Potential::Morse {
            depth: 0.0108,
            alpha: 1.55,
            equilibrium: 3.8,
            cutoff: 8.5,
        },
    ]
}
pub fn ensembles() -> [Ensemble; 3] {
    [
        Ensemble::Nve,
        Ensemble::NoseHoover {
            temperature: 44.,
            tau: 50.,
        },
        Ensemble::Svr {
            temperature: 44.,
            tau: 50.,
            seed: 177,
        },
    ]
}
pub fn close(actual: f64, expected: f64, abs: f64, rel: f64) {
    assert!(
        actual.is_finite()
            && expected.is_finite()
            && (actual - expected).abs() <= abs + rel * expected.abs(),
        "actual {actual:.16e}, expected {expected:.16e}, difference {:.4e}, atol {abs} rtol {rel}",
        actual - expected
    );
}
pub fn argon() -> System {
    let mut system = System::read_xyz(data("models/triclinic/Ar_48.xyz")).unwrap();
    system.thermalize(45., 156).unwrap();
    for (i, p) in system.positions.iter_mut().enumerate() {
        for (k, v) in p.iter_mut().enumerate() {
            *v += 0.02 * (3.71 * (i + k) as f64).sin();
        }
    }
    system
}

pub fn deformation(mut s: System, a: usize, b: usize, h: f64) -> System {
    let transform = |mut p: Vec3| {
        p[b] += h * p[a];
        p
    };
    s.cell = Cell::new(s.cell.vectors().map(transform)).unwrap();
    for p in &mut s.positions {
        *p = transform(*p);
    }
    s
}
pub fn check_derivatives(
    s: &System,
    potential: Potential,
    backend: Backend,
    atoms: &[usize],
    tolerance: f64,
) {
    let options = Settings {
        backend,
        ..Settings::default()
    };
    let run = |s: System| Simulation::new(s, potential.clone(), options).unwrap();
    let energy = |s: System| run(s).sample().unwrap().potential.unwrap();
    let sim = run(s.clone());
    let virial = sim.sample().unwrap().virial.unwrap();
    let h = 2e-6;
    for &i in atoms {
        for k in 0..3 {
            let at = |delta: f64| {
                let mut config = s.clone();
                config.positions[i][k] += delta;
                energy(config)
            };
            close(
                sim.forces()[i][k],
                (at(-h) - at(h)) / (2. * h),
                tolerance,
                tolerance,
            );
        }
    }
    for (a, row) in virial.iter().enumerate() {
        for (b, &value) in row.iter().enumerate() {
            let at = |delta: f64| energy(deformation(s.clone(), a, b, delta));
            close(
                value,
                (at(-h) - at(h)) / (2. * h),
                tolerance * 3.,
                tolerance,
            );
        }
    }
}

/// Elapsed time differs across runs even when all work is identical.
pub fn same_work(a: rusty_md::Statistics, b: rusty_md::Statistics) {
    #[cfg(feature = "profile-workers")]
    let a = rusty_md::Statistics {
        profile: b.profile,
        ..a
    };
    assert_eq!(a, b);
}
