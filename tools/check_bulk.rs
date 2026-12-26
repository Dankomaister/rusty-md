//! Large equilibrium test after heating a 3,000-atom Lennard-Jones solid.
//! Independent velocity starts are the replication units. Repeated samples
//! from a trajectory are correlated, especially for strong chain coupling.
//! Set RMD_BULK_CONFIRM=1 to run 64 more starts with separate seeds.
use rusty_md::{Backend, Cell, Ensemble, KB, Potential, Sampling, Settings, Simulation, System};

const TARGET: f64 = 300.;
const N: usize = 3000;
const SHAPE: usize = 3 * N / 2;
const STARTS: usize = 8;
const POINTS: [f64; 5] = [-2., -1., 0., 1., 2.];

// For X = K / kBT, shape m = 3N/2 is integer. The Gamma CDF at x
// equals Pr[Poisson(x) >= m]. Sum in both directions from weight m,
// normalizing afterwards to avoid underflow in exp(-x).
fn probability(z: f64) -> f64 {
    let x = SHAPE as f64 + (SHAPE as f64).sqrt() * z;
    let (mut lower, mut upper, mut w) = (0., 1., 1.);
    for k in (1..=SHAPE).rev() {
        w *= k as f64 / x;
        lower += w;
    }
    w = 1.;
    for k in SHAPE + 1.. {
        w *= x / k as f64;
        upper += w;
        if w < f64::EPSILON * upper {
            break;
        }
    }
    upper / (lower + upper)
}

fn lattice() -> rusty_md::Result<System> {
    let cell = Cell::orthorhombic([5.9; 3])?;
    let points = vec![
        [0.; 3],
        [0., 2.95, 2.95],
        [2.95, 0., 2.95],
        [2.95, 2.95, 0.],
    ];
    System::new(cell, ["Ar"; 4], points)?.replicate([15, 10, 5])
}

fn measure(
    backend: Backend,
    tau: f64,
    stochastic: bool,
    replica: usize,
) -> rusty_md::Result<[f64; 7]> {
    let mut system = lattice()?;
    assert_eq!(system.positions.len(), N);
    system.thermalize(75., 4815 + replica as u64)?;
    let ensemble = if stochastic {
        Ensemble::Svr {
            temperature: TARGET,
            tau,
            seed: 507 + replica as u64,
        }
    } else {
        Ensemble::NoseHoover {
            temperature: TARGET,
            tau,
        }
    };
    let potential = Potential::LennardJones {
        epsilon: 0.01032,
        sigma: 3.4,
        cutoff: 8.5,
    };
    let settings = Settings {
        backend,
        workers: 8,
        sampling: Sampling::Kinetic(4),
        ensemble,
        ..Settings::default()
    };
    let mut md = Simulation::new(system, potential, settings)?;
    md.advance(20_000)?;
    let mut sums = [0.; 7];
    let mut count = 0;
    md.run(80_000, |frame| {
        // Recompute from the actual post-thermostat velocities.
        let t = frame.system.kinetic_energy() / (KB * SHAPE as f64);
        assert!((frame.sample.temperature - t).abs() < 1e-9);
        let z = (t / TARGET - 1.) * (SHAPE as f64).sqrt();
        count += 1;
        sums[0] += z;
        sums[1] += z * z;
        for (sum, point) in sums[2..].iter_mut().zip(POINTS) {
            *sum += f64::from(z <= point);
        }
    })?;
    assert_eq!(count, 20_000);
    assert_eq!(md.statistics().force_evaluations, 100_001);
    Ok(sums.map(|x| x / f64::from(count)))
}

fn main() -> rusty_md::Result<()> {
    let (first, starts) = if std::env::var_os("RMD_BULK_CONFIRM").is_some() {
        (STARTS, 64)
    } else {
        (0, STARTS)
    };
    let width = TARGET / (SHAPE as f64).sqrt();
    let expected = POINTS.map(probability);
    println!("Canonical width {width:.6} K and CDF {expected:.8?}");
    let mut passed = true;
    for backend in [Backend::Portable, Backend::Avx512] {
        if !backend.is_available() {
            continue;
        }
        for (tau, stochastic) in [(10., false), (100., false), (100., true)] {
            let method = if stochastic { "SVR" } else { "NHC" };
            let mut rows = vec![[0.; 7]; starts];
            for (replica, dest) in rows.iter_mut().enumerate() {
                *dest = measure(backend, tau, stochastic, first + replica)?;
                println!(
                    "{backend:?} {method} {tau} fs start {replica}, moments and CDF {dest:.6?}"
                );
            }
            let n = starts as f64;
            let average = |i: usize| rows.iter().map(|r| r[i]).sum::<f64>() / n;
            let mean = average(0);
            let sd = (average(1) - mean * mean).sqrt();
            let errors: [f64; 5] = std::array::from_fn(|i| average(i + 2) - expected[i]);
            let standard_error = |i: usize| {
                let mu = average(i);
                (rows.iter().map(|r| (r[i] - mu).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt()
            };
            let uncertainty: [f64; 7] = std::array::from_fn(standard_error);
            println!(
                "{backend:?} {method} {tau} fs pooled mean {:.6} K, SD {:.6} K, CDF errors {errors:+.6?}, replica SE {uncertainty:.6?}",
                TARGET + width * mean,
                width * sd
            );
            // Bound mean, width and distribution separately, allowing
            // for finite equilibration time and persistent motion.
            passed &= mean.abs() < 0.15
                && (sd - 1.).abs() < 0.12
                && errors.iter().all(|v| v.abs() < 0.04);
        }
    }
    assert!(passed, "bulk kinetic statistics outside acceptance ranges");
    Ok(())
}
