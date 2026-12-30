//! Independent, double-precision pair and chain trajectories. To refresh
//! the offline files, see tests/fixtures/README.md.
mod common;
use common::{backends, laws};
use rusty_md::{Backend, Cell, Ensemble, Potential, Settings, Simulation, System};

fn trajectory(
    name: &str,
    potential: Potential,
    kind: &str,
    backend: Backend,
    workers: usize,
) -> [f64; 7] {
    let dir = if common::supplied() {
        "tests/fixtures/lammps"
    } else {
        "tests/fixtures/synthetic/lammps"
    };
    let source = std::fs::read_to_string(format!("{dir}/{name}_{kind}.ref")).unwrap();
    let mut fields = source.split_whitespace();
    let n: usize = fields.next().unwrap().parse().unwrap();
    let steps: u64 = fields.next().unwrap().parse().unwrap();
    let mut read = || fields.next().unwrap().parse::<f64>().unwrap();
    let (dt, temperature, tau) = (read(), read(), read());
    let ensemble = if kind.starts_with("nhc") {
        Ensemble::NoseHoover { temperature, tau }
    } else {
        Ensemble::Nve
    };
    let mut triple = || [read(), read(), read()];
    let cell = Cell::new([triple(), triple(), triple()]).unwrap();
    let (p, v): (Vec<_>, Vec<_>) = (0..n).map(|_| (triple(), triple())).unzip();
    let mut system = System::new(cell, vec!["Ar"; n], p).unwrap();
    system.velocities = v;
    let mut sim = Simulation::new(
        system,
        potential,
        Settings {
            dt,
            ensemble,
            backend,
            workers,
            ..Settings::default()
        },
    )
    .unwrap();

    let mut error = [0.0_f64; 7];
    let mut check = |column: usize, actual: f64| {
        let diff = (actual - read()).abs();
        assert!(diff.is_finite());
        error[column] = error[column].max(diff);
    };
    for step in 0..=steps {
        if step != 0 {
            sim.advance(1).unwrap();
        }
        let s = sim.sample().unwrap();
        assert_eq!(s.step, step);
        check(0, s.potential.unwrap());
        check(1, s.kinetic);
        let w = s.virial.unwrap();
        for (i, j) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            check(2, w[i][j]);
        }
        check(3, s.bath_energy.unwrap_or(0.));
    }
    assert_eq!(sim.statistics().force_evaluations, steps + 1);
    for i in 0..n {
        for (field, values) in [
            sim.system().positions[i],
            sim.system().velocities[i],
            sim.forces()[i],
        ]
        .into_iter()
        .enumerate()
        {
            for x in values {
                check(field + 4, x);
            }
        }
    }
    assert!(fields.next().is_none());
    eprintln!(
        "LAMMPS {name} {kind} {backend:?} ×{workers} U K W bath x v F {:?}",
        error.map(|e| format!("{e:.3e}"))
    );
    error
}

#[test]
fn pair_trajectories_and_four_link_thermostat() {
    for backend in backends() {
        for &workers in common::worker_counts(backend, &[1, 4]) {
            for (name, law) in ["lj", "morse"].into_iter().zip(laws()) {
                let micro = trajectory(name, law.clone(), "nve_1", backend, workers);
                let coarse = trajectory(name, law.clone(), "nhc_1", backend, workers);
                let fine = trajectory(name, law, "nhc_0.5", backend, workers);
                // U, K, W, bath (eV), position, velocity, force. Both
                // integrators split the dynamics from the thermostat,
                // using different propagators for the same chain ODE.
                let nve = [1e-12, 5e-14, 1e-12, 1e-12, 1e-12, 1e-14, 1e-12];
                let nhc = [7e-10, 3e-8, 3e-9, 3e-7, 4e-10, 2e-10, 2e-10];
                for i in 0..7 {
                    assert!(micro[i] < nve[i]);
                    assert!(coarse[i] < nhc[i]);
                    assert!(fine[i] < 0.15 * coarse[i] + 2e-13);
                }
            }
        }
    }
}
