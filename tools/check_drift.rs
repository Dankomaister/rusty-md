//! NVE or four-link NHC timestep refinement from Maxwell velocities or a stored state.
//! The base step defaults to 1 fs. --near-jump always refines in NVE.
//! Compile with rustc as described in docs/VALIDATION.md.
mod validation_backend;
use rusty_md::{Ensemble, Nep4, Sample, Sampling, Settings, Simulation, System};
use std::path::Path;

// Locate one coarse integration event in physical time. Rebuild the
// initial state two steps before it and use exactly that state for
// all refinements, so a change in the earlier trajectory cannot move
// the event out of the comparison window.
fn near_jump(
    system: &System,
    model: &Nep4,
    settings: Settings,
    search: u64,
) -> Result<System, Box<dyn std::error::Error>> {
    if search == 0 || search == u64::MAX {
        return Err("invalid search interval".into());
    }
    let fresh = || Simulation::new(system.clone(), model.clone(), settings);
    let mut md = fresh()?;
    let mut last = hamiltonian(&md.sample().unwrap(), settings.ensemble);
    let mut largest = (0., 1u64);
    md.run(search, |frame| {
        let now = hamiltonian(&frame.sample, settings.ensemble);
        let delta = (now - last).abs();
        assert!(delta.is_finite());
        if delta > largest.0 {
            largest = (delta, frame.sample.step);
        }
        last = now;
    })?;
    let step = largest.1.saturating_sub(2);
    let mut replay = fresh()?;
    replay.advance(step)?;
    let backend = settings.backend;
    println!(
        "{backend:?} peak |ΔH| over one step {:.9} eV at {} fs (step {}), restarting in NVE at {} fs",
        largest.0,
        settings.dt * largest.1 as f64,
        largest.1,
        settings.dt * step as f64
    );
    Ok(replay.system().clone())
}

// Include chain terms at the same instant as position and velocity.
fn hamiltonian(sample: &Sample, ensemble: Ensemble) -> f64 {
    let extra = match ensemble {
        Ensemble::Nve => 0.,
        Ensemble::NoseHoover { .. } => sample.bath_energy.expect("missing NHC bath energy"),
        _ => unreachable!("only NVE and NHC conserve an energy here"),
    };
    sample.total_energy().unwrap() + extra
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [directory, initial, duration, halvings, options @ ..] = args.as_slice() else {
        return Err(
            "usage: check-drift MODEL_DIR (KELVIN|xyz:SNAPSHOT) BASE_STEPS HALVINGS [--dt FS] [--skin A] [--workers N] [--nhc K:TAU_FS] [--near-jump SEARCH_STEPS]".into(),
        );
    };
    let mut defaults = Settings {
        sampling: Sampling::Energy(1),
        ..Default::default()
    };
    let mut search = None;
    for pair in options.chunks(2) {
        let [flag, value] = pair else {
            return Err("missing option value".into());
        };
        match flag.as_str() {
            "--dt" => defaults.dt = value.parse()?,
            "--skin" => defaults.skin = value.parse()?,
            "--workers" => defaults.workers = value.parse()?,
            "--near-jump" => search = Some(value.parse()?),
            "--nhc" => {
                let (t, tau) = value.split_once(':').ok_or("expected K:TAU_FS")?;
                defaults.ensemble = Ensemble::NoseHoover {
                    temperature: t.parse()?,
                    tau: tau.parse()?,
                };
            }
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let folder = Path::new(directory);
    let model = Nep4::read(folder.join("nep.txt"))?;
    let (system, thermal) = if let Some(path) = initial.strip_prefix("xyz:") {
        (System::read_xyz(path)?, None)
    } else {
        (
            System::read_xyz(folder.join("model.xyz"))?,
            Some((initial.parse()?, 4815)),
        )
    };
    let n = system.positions.len() as f64;
    let base_steps: u64 = duration.parse()?;
    let fs = defaults.dt * base_steps as f64;
    let levels: u32 = halvings.parse()?;
    let longest = 1_u64
        .checked_shl(levels)
        .and_then(|scale| base_steps.checked_mul(scale));
    if !fs.is_finite() || fs <= 0. || longest.is_none_or(|steps| steps == u64::MAX) {
        return Err("invalid duration or subdivision count".into());
    }
    for backend in validation_backend::backends() {
        let mut settings = Settings {
            backend,
            workers: validation_backend::workers(backend, defaults.workers),
            ..defaults
        };
        // A restart holds only positions and velocities. When the search
        // used the extended energy, isolate the atomic motion for refinement.
        let restart;
        let initial = if let Some(search) = search {
            let seeded =
                validation_backend::start(system.clone(), model.clone(), settings, None, thermal)?;
            restart = near_jump(seeded.system(), &model, settings, search)?;
            settings.ensemble = Ensemble::Nve;
            &restart
        } else {
            &system
        };
        for level in 0..=levels {
            let split = 1_u64 << level;
            let steps = base_steps * split;
            let dt = settings.dt / split as f64;
            let mut md = validation_backend::start(
                initial.clone(),
                model.clone(),
                Settings { dt, ..settings },
                None,
                if search.is_some() { None } else { thermal },
            )?;
            let initial_sample = md.sample().unwrap();
            let start = hamiltonian(&initial_sample, settings.ensemble);
            let mut peak_temp = initial_sample.temperature;
            let mut peak = [0.0_f64; 2];
            let mut squares = 0.;
            let mut seen = 0;
            md.run(steps, |frame| {
                let err = (hamiltonian(&frame.sample, settings.ensemble) - start) / n * 1e3;
                peak_temp = peak_temp.max(frame.sample.temperature);
                if frame.sample.time <= 100. {
                    peak[0] = peak[0].max(err.abs());
                }
                peak[1] = peak[1].max(err.abs());
                squares += err * err;
                seen += 1;
            })?;
            let rms = (squares / steps as f64).sqrt();
            assert!(rms.is_finite());
            assert_eq!(seen, steps);
            assert_eq!(md.statistics().force_evaluations, steps + 1);
            println!(
                "{directory} {backend:?} {dt} fs peak |ΔH| in meV/atom through {} and {fs} fs {peak:.6?} RMS {rms:.7} peak T={peak_temp:.6} K final K={:.12} eV",
                fs.min(100.),
                md.system().kinetic_energy()
            );
        }
    }
    Ok(())
}
