//! Untimed integration checks for the exact module in a release.
//! See docs/CUDA_V010.md for controls, tolerances and units.
mod validation_backend;
use rusty_md::{
    Backend, Ensemble, Nep4, Potential, Sample, Sampling, Settings, Simulation, System,
};
use validation_backend::start;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy)]
struct Team {
    backend: Backend,
    workers: usize,
}

fn baths(temperature: f64, seed: u64) -> [(&'static str, Ensemble); 2] {
    [
        (
            "nhc",
            Ensemble::NoseHoover {
                temperature,
                tau: 100.,
            },
        ),
        (
            "svr",
            Ensemble::Svr {
                temperature,
                tau: 100.,
                seed,
            },
        ),
    ]
}

fn short(team: Team, s: System, m: Nep4, limit: f64) -> Result<()> {
    println!("ensemble,steps,dt_fs,atoms,position_A,velocity_A_fs,kinetic_eV,rebuilds");
    for (name, ensemble) in [("nve", Ensemble::Nve)].into_iter().chain(baths(300., 507)) {
        let settings = Settings {
            backend: team.backend,
            workers: team.workers,
            dt: 0.25,
            ensemble,
            sampling: Sampling::Full(8),
            ..Settings::default()
        };
        let seeded = || start(s.clone(), m.clone(), settings, None, Some((300., 4815)));
        let mut whole = seeded()?;
        let mut split = seeded()?;
        let initial = whole.try_system()?.clone();
        assert_eq!(&initial, split.try_system()?);
        let mut cpu = Simulation::new(
            initial,
            m.clone(),
            Settings {
                backend: Backend::Portable,
                workers: 1,
                ..settings
            },
        )?;
        whole.advance(8)?;
        for n in [3, 1, 4] {
            split.advance(n)?;
        }
        cpu.advance(8)?;
        assert_eq!(whole.try_system()?, split.try_system()?);
        assert_eq!(whole.try_sample()?, split.try_sample()?);
        assert_eq!(whole.try_statistics()?, split.try_statistics()?);
        let (a, b) = (whole.try_system()?, cpu.try_system()?);
        assert_eq!(a.ids, b.ids);
        let error = |x: &[[f64; 3]], y: &[[f64; 3]]| {
            assert_eq!(x.len(), y.len());
            x.iter()
                .flatten()
                .zip(y.iter().flatten())
                .map(|(&i, &j)| {
                    let d = (i - j).abs();
                    assert!(d.is_finite());
                    d
                })
                .fold(0., f64::max)
        };
        let (p, v) = (
            error(&a.positions, &b.positions),
            error(&a.velocities, &b.velocities),
        );
        let dk = a.kinetic_energy() - b.kinetic_energy();
        println!(
            "{name},8,0.25,{},{p},{v},{dk},{}",
            a.ids.len(),
            whole.try_statistics()?.neighbor_builds
        );
        assert!(p <= limit && v <= limit);
    }
    Ok(())
}

// The argon control is a positive diagonal box wider than two cutoffs.
// Independent nearest translations thus suffice, even when the Verlet
// shell itself includes two images.
fn active(system: &System, cutoff: f64) -> i64 {
    let v = system.cell.vectors();
    for (i, row) in v.iter().enumerate() {
        for (j, &x) in row.iter().enumerate() {
            assert!(if i == j { x > 2. * cutoff } else { x == 0. });
        }
    }
    let mut count = 0;
    for (i, a) in system.positions.iter().enumerate() {
        for b in &system.positions[..i] {
            let mut r2 = 0.;
            for q in 0..3 {
                let l = v[q][q];
                let d = b[q] - a[q];
                r2 += (d - l * (d / l).round()).powi(2);
            }
            count += i64::from(r2 < cutoff * cutoff);
        }
    }
    count
}

fn drift(team: Team, system: &System, model: Potential) -> Result<()> {
    let (law, temperature, jump) = match &model {
        Potential::LennardJones {
            epsilon,
            sigma,
            cutoff,
        } => {
            let x = (sigma / cutoff).powi(6);
            ("lj", 60., Some((*cutoff, 4. * epsilon * x * (x - 1.))))
        }
        Potential::Morse {
            depth,
            alpha,
            equilibrium,
            cutoff,
        } => {
            let x = (alpha * (equilibrium - cutoff)).exp();
            ("morse", 60., Some((*cutoff, depth * x * (x - 2.))))
        }
        Potential::Nep4(_) => ("nep", 300., None),
    };
    let n = system.ids.len();
    let pairs = jump.map_or(0, |(rc, _)| active(system, rc));
    for scale in [1, 2, 4] {
        let dt = 1. / scale as f64;
        let steps = 500 * scale;
        let settings = Settings {
            backend: team.backend,
            workers: team.workers,
            dt,
            sampling: Sampling::Energy(1),
            ..Settings::default()
        };
        let mut sim = start(
            system.clone(),
            model.clone(),
            settings,
            None,
            Some((temperature, 4815)),
        )?;
        let energy = sim.try_sample()?.unwrap().total_energy().unwrap();
        let mut previous = pairs;
        let mut changes = 0;
        let mut raw = 0_f64;
        let mut peak = 0_f64;
        let mut squares = 0.;
        let mut slope = 0.;
        let mut last = 0.;
        let mut seen = 0;
        let mut observe = |sample: Sample, current: i64| {
            seen += 1;
            assert_eq!(sample.step, seen);
            let d = sample.total_energy().unwrap() - energy;
            let correction = (current - pairs) as f64 * jump.map_or(0., |(_, u)| u);
            raw = raw.max(d.abs() * 1e3 / n as f64);
            last = (d - correction) * 1e3 / n as f64;
            peak = peak.max(last.abs());
            squares += last * last;
            slope += (seen as f64 - 0.5 * steps as f64) * last;
            changes += (current - previous).abs();
            previous = current;
        };
        if let Some((cutoff, _)) = jump {
            sim.run(steps, |f| observe(f.sample, active(f.system, cutoff)))?;
            assert!(changes > 0);
        } else {
            sim.run_samples(steps, |s| observe(s, 0))?;
        }
        assert_eq!(seen, steps);
        let stats = sim.try_statistics()?;
        assert_eq!(stats.force_evaluations, steps + 1);
        let count = steps as f64;
        // Include t=0 with zero residual in the centered regression.
        slope *= 12000. / (dt * count * (count + 1.) * (count + 2.));
        let rms = (squares / count).sqrt();
        assert!(slope.is_finite() && rms.is_finite());
        println!(
            "{law},{n},{dt},{steps},{},{changes},{raw},{peak},{rms},{last},{slope}",
            stats.neighbor_builds
        );
    }
    Ok(())
}

#[derive(Default)]
struct Moments {
    n: usize,
    sum: f64,
    squares: f64,
}

impl Moments {
    fn add(&mut self, t: f64) {
        assert!(t.is_finite() && t > 0.);
        self.n += 1;
        self.sum += t;
        self.squares += t * t;
    }
    fn report(&self, key: &str, target: f64, width: f64) -> (f64, f64) {
        let mean = self.sum / self.n as f64;
        let sd = (self.squares / self.n as f64 - mean.powi(2)).sqrt();
        assert!(sd.is_finite());
        println!("{key},{},{mean},{sd},{target},{width}", self.n);
        (mean, sd)
    }
}

fn distribution(team: Team, s: System, model: Nep4, target: f64, dt: u64) -> Result<()> {
    let n = s.ids.len();
    let width = target * (2. / (3. * n as f64)).sqrt();
    if dt == 0 || 10 % dt != 0 {
        return Err("select a positive integer timestep dividing 10 fs".into());
    }
    let stride = 10 / dt;
    assert_eq!(stride * dt, 10);
    println!("ensemble,atoms,dt_fs,seed,block,samples,mean_K,sd_K,target_K,canonical_sd_K");
    for k in 0..2 {
        let mut pooled = Moments::default();
        for seed in [4815, 72017, 876403] {
            let (name, ensemble) = baths(target, 507 + seed)[k];
            let settings = Settings {
                backend: team.backend,
                workers: team.workers,
                dt: dt as f64,
                ensemble,
                sampling: Sampling::Kinetic(stride),
                ..Settings::default()
            };
            let mut sim = start(
                s.clone(),
                model.clone(),
                settings,
                None,
                Some((target, seed)),
            )?;
            sim.advance(2000 * stride)?;
            let mut run = Moments::default();
            for block in 1..=10 {
                let mut part = Moments::default();
                sim.run_samples(1000 * stride, |sample| {
                    assert_eq!(sample.step, (2001 + run.n as u64) * stride);
                    assert_eq!(sample.target_temperature, Some(target));
                    for m in [&mut part, &mut run, &mut pooled] {
                        m.add(sample.temperature);
                    }
                })?;
                assert_eq!(part.n, 1000);
                part.report(&format!("{name},{n},{dt},{seed},{block}"), target, width);
            }
            assert_eq!(sim.try_statistics()?.force_evaluations, 1 + 12000 * stride);
            run.report(&format!("{name},{n},{dt},{seed},all"), target, width);
        }
        let name = baths(target, 0)[k].0;
        let (m, sd) = pooled.report(&format!("{name},{n},{dt},all,all"), target, width);
        assert!((m / target - 1.).abs() < 0.015 && (sd / width - 1.).abs() < 0.2);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    // CPU controls are always separate, explicit invocations. A CUDA
    // invocation must use the requested devices or fail immediately.
    let (team, args) = match args.as_slice() {
        [option, name, n, rest @ ..] if option == "--control" => {
            let backend = match name.as_str() {
                "portable" => Backend::Portable,
                "avx512" => Backend::Avx512,
                _ => return Err("select portable or avx512 for a CPU control".into()),
            };
            (
                Team {
                    backend,
                    workers: n.parse()?,
                },
                rest,
            )
        }
        rest => {
            let backend = validation_backend::required_cuda().ok_or("set RMD_CUDA_REQUIRED")?;
            (
                Team {
                    backend,
                    workers: 1,
                },
                rest,
            )
        }
    };
    eprintln!("{:?} with {} worker(s)", team.backend, team.workers);
    let header = "law,atoms,dt_fs,steps,rebuilds,net_pair_changes,raw_peak_meV,peak_meV,rms_meV,end_meV,slope_meV_ps";
    match args {
        [kind, limits, fit, xyz] if kind == "short" => {
            let limit = match limits.as_str() {
                "fp64" => 1e-9,
                "mixed" if matches!(team.backend, Backend::Cuda(_)) => 5e-6,
                _ => return Err("specify fp64 or mixed bounds".into()),
            };
            short(team, System::read_xyz(xyz)?, Nep4::read(fit)?, limit)
        }
        [kind, fit, xyz] if kind == "drift" => {
            println!("{header}");
            drift(team, &System::read_xyz(xyz)?, Nep4::read(fit)?.into())
        }
        [kind, xyz] if kind == "pairs" => {
            let s = System::read_xyz(xyz)?;
            println!("{header}");
            drift(
                team,
                &s,
                Potential::LennardJones {
                    epsilon: 0.01032,
                    sigma: 3.405,
                    cutoff: 7.6,
                },
            )?;
            drift(
                team,
                &s,
                Potential::Morse {
                    depth: 0.0097,
                    alpha: 1.75,
                    equilibrium: 3.72,
                    cutoff: 6.4,
                },
            )
        }
        [kind, fit, xyz, temp, dt] if kind == "bath" => distribution(
            team,
            System::read_xyz(xyz)?,
            Nep4::read(fit)?,
            temp.parse()?,
            dt.parse()?,
        ),
        _ => Err(
            "expected short fp64|mixed FIT XYZ, drift FIT XYZ, pairs XYZ, or bath FIT XYZ K DT"
                .into(),
        ),
    }
}
