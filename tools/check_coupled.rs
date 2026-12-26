//! Independent 100 fs RK4 comparison for the *coupled* chain and mechanical motion.
//! All dimers have the same bond length and start with equal, opposite
//! velocities. Symmetry reduces 3N interacting coordinates and four links to
//! a bond, its speed and four rates. The full MD run has no constraints.
use rusty_md::{
    Backend, Cell, Ensemble, KB, MASS_VELOCITY_TO_EV, Potential, Sampling, Settings, Simulation,
    System,
};

const DEPTH: f64 = 0.025;
const ALPHA: f64 = 1.1;
const EQUILIBRIUM: f64 = 3.;
const TARGET: f64 = 300.;
const INITIAL: f64 = 75.;

type State = [f64; 6];
type Errors = [f64; 3];

fn temperature(mass: f64, relative: f64) -> f64 {
    mass * relative.powi(2) / (12. * KB)
}

fn reference(n: usize, tau: f64, mass: f64, subdivisions: u64) -> Vec<State> {
    let g = 3. * n as f64;
    // Use fs and the four physical friction rates, independent of the
    // dimensionless substeps used by the simulation. v = dr/dt.
    let rhs = |[r, v, a, b, c, d]: State| {
        let y = (ALPHA * (EQUILIBRIUM - r)).exp();
        let gradient = 2. * DEPTH * ALPHA * (y - y * y);
        [
            v,
            -2. * gradient / mass - a * v,
            (temperature(mass, v) / TARGET - 1.) / tau.powi(2) - b * a,
            g * a * a - tau.powi(-2) - b * c,
            b * b - tau.powi(-2) - d * c,
            c * c - tau.powi(-2),
        ]
    };
    let mut x = [
        EQUILIBRIUM,
        -(12. * KB * INITIAL / mass).sqrt(),
        0.,
        0.,
        0.,
        0.,
    ];
    let mut states = vec![x];
    let h = 0.25 / subdivisions as f64;
    for _ in 0..400 {
        for _ in 0..subdivisions {
            let at = |s: f64, k: State| std::array::from_fn(|i| x[i] + s * h * k[i]);
            let p = rhs(x);
            let q = rhs(at(0.5, p));
            let u = rhs(at(0.5, q));
            let w = rhs(at(1., u));
            x = std::array::from_fn(|i| x[i] + h * (p[i] + 2. * (q[i] + u[i]) + w[i]) / 6.);
        }
        // Every pair stays within the 5 Å cutoff. Distinct dimers are
        // separated by at least 14 - 5 Å even across periodic boundaries.
        assert!((1.0..5.).contains(&x[0]));
        states.push(x);
    }
    states
}

fn dimers(n: usize) -> System {
    let side = ((n / 2) as f64).cbrt().ceil() as usize;
    let cell = Cell::orthorhombic([14. * side as f64; 3]).unwrap();
    let mut points = Vec::with_capacity(n);
    for i in 0..n / 2 {
        let [x, y, z] = [i % side, i / side % side, i / side / side].map(|k| 14. * k as f64);
        points.extend([[x, y, z], [x + EQUILIBRIUM, y, z]]);
    }
    let mut gas = System::new(cell, vec!["Ar"; n], points).unwrap();
    let speed = (3. * KB * INITIAL / (gas.masses[0] * MASS_VELOCITY_TO_EV)).sqrt();
    for [a, b] in gas.velocities.as_chunks_mut::<2>().0 {
        a[0] = speed;
        b[0] = -speed;
    }
    gas
}

fn measure(
    gas: &System,
    states: &[State],
    tau: f64,
    backend: Backend,
    stride: usize,
) -> rusty_md::Result<Errors> {
    let mut md = Simulation::new(
        gas.clone(),
        Potential::Morse {
            depth: DEPTH,
            alpha: ALPHA,
            equilibrium: EQUILIBRIUM,
            cutoff: 5.,
        },
        Settings {
            backend,
            workers: 4,
            dt: 0.25 * stride as f64,
            ensemble: Ensemble::NoseHoover {
                temperature: TARGET,
                tau,
            },
            skin: 0.25,
            sampling: Sampling::Energy(1),
        },
    )?;
    let mass = gas.masses[0] * MASS_VELOCITY_TO_EV;
    let h0 = md.sample().unwrap().total_energy().unwrap();
    let mut err = [0.0f64; 3];
    let steps = 400 / stride as u64;
    md.run(steps, |frame| {
        let s = frame.sample;
        let [r, v, ..] = states[s.step as usize * stride];
        for [a, b] in frame.system.positions.as_chunks::<2>().0 {
            err[0] = err[0].max((b[0] - a[0] - r).abs());
        }
        err[1] = err[1].max((s.temperature - temperature(mass, v)).abs());
        err[2] = err[2]
            .max((s.total_energy().unwrap() + s.bath_energy.unwrap() - h0).abs() / (KB * TARGET));
    })?;
    assert_eq!(md.statistics().force_evaluations, steps + 1);
    Ok(err)
}

fn main() -> rusty_md::Result<()> {
    let mut rk = [0.0f64; 2];
    for n in [8, 64, 1000, 3000] {
        let gas = dimers(n);
        let mass = gas.masses[0] * MASS_VELOCITY_TO_EV;
        for tau in [10., 100.] {
            let fine = reference(n, tau, mass, 128);
            let coarse = reference(n, tau, mass, 64);
            for (p, q) in fine.iter().zip(coarse) {
                rk[0] = rk[0].max((p[0] - q[0]).abs());
                rk[1] = rk[1].max((temperature(mass, p[1]) - temperature(mass, q[1])).abs());
            }
            for b in [Backend::Portable, Backend::Avx512] {
                if !b.is_available() {
                    continue;
                }
                let mut previous = None;
                for stride in [4, 2, 1] {
                    let err = measure(&gas, &fine, tau, b, stride)?;
                    println!(
                        "{b:?} N={n} tau={tau} dt={} dr={:.6e} dT={:.6e} dH/kT={:.6e}",
                        stride as f64 / 4.,
                        err[0],
                        err[1],
                        err[2]
                    );
                    // Absolute budgets of 1 part in 10,000 of the equilibrium
                    // length, target temperature and mean target kinetic energy.
                    for (error, scale) in err.into_iter().zip([EQUILIBRIUM, TARGET, 1.5 * n as f64])
                    {
                        assert!(error < 1e-4 * scale);
                    }
                    if let Some(prev) = previous {
                        for (error, last) in err.into_iter().zip(prev) {
                            assert!((0.18 * last..0.32 * last).contains(&error));
                        }
                    }
                    previous = Some(err);
                }
            }
        }
    }
    println!("RK4 residuals {rk:?}");
    assert!(rk[0] < 2e-10 && rk[1] < 2e-8);
    Ok(())
}
