//! Check moving benchmark configurations against NEP_CPU and LAMMPS.
//! Compile with rustc as described in docs/VALIDATION.md. The external
//! reference executable is a separate process, never linked into Rust.
//! RMD_SAVE_FAILED captures a snapshot for each finite tolerance failure
//! and checks the remaining frames before returning a nonzero exit status.
//! RMD_COUNT_FAILED reports counts for a long replay without saving states.
//! --capture replays the benchmark schedule for tools/cuda_replay.py.
mod capture_frames;
mod validation_backend;
use rusty_md::{
    Backend, Cell, Ensemble, KB, MASS_VELOCITY_TO_EV, Nep4, Potential, Sampling, Settings,
    Simulation, System,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

enum Oracle {
    Nep(PathBuf),
    Pair(String),
}

struct Failures {
    collect: bool,
    save: bool,
    frames: u64,
    components: u64,
}

#[derive(Default, Clone, Copy)]
struct ErrorPeaks {
    absolute: [f64; 3],
    fraction: [f64; 3],
    components: u64,
}

impl Oracle {
    fn check(
        &self,
        program: &Path,
        work: &Path,
        md: &Simulation,
        peak: &mut ErrorPeaks,
        failures: &mut Failures,
    ) -> Result<()> {
        let xyz = work.join("state.xyz");
        let file = work.join("oracle.ref");
        let mut buffer = Vec::new();
        md.system().write_xyz(&mut buffer)?;
        fs::write(&xyz, buffer)?;
        let mut command = match self {
            Self::Pair(parameters) => {
                let mut lmp = Command::new("python3");
                lmp.arg(program).arg(parameters);
                lmp
            }
            Self::Nep(path) => {
                let mut nep = Command::new(program);
                nep.arg(path);
                nep
            }
        };
        let status = command.args([&xyz, &file]).status()?;
        if !status.success() {
            return Err(format!("reference exited with {status}").into());
        }
        let text = fs::read_to_string(&file)?;
        fs::remove_file(file)?;
        let mut reference = text.split_whitespace();
        let sample = md.sample().unwrap();
        let values = std::iter::once(sample.potential.unwrap())
            .chain(sample.virial.unwrap().into_iter().flatten())
            .chain(md.forces().iter().flatten().copied());
        let mut failed = false;
        for (i, x) in values.enumerate() {
            let y = reference.next().ok_or("short reference")?.parse::<f64>()?;
            let delta = (x - y).abs();
            let k = if i == 0 {
                0
            } else if i < 10 {
                1
            } else {
                2
            };
            let (abs, rel) = match (self, i < 10) {
                (Self::Pair(_), true) => (5e-13, 5e-13),
                (Self::Pair(_), false) => (2e-13, 2e-13),
                (Self::Nep(_), true) => (1e-8, 1e-10),
                (Self::Nep(_), false) => (1e-9, 1e-10),
            };
            let limit = abs + rel * y.abs();
            let finite = x.is_finite() && y.is_finite();
            if !finite || delta > limit {
                let step = md.step();
                if !finite || !failures.collect {
                    return Err(format!("step {step}, component {i}: {x} vs {y}").into());
                }
                failures.components += 1;
                if !failed {
                    failures.frames += 1;
                }
                if failures.save {
                    let path = work.join(format!("failed-{}.xyz", failures.frames));
                    if !failed {
                        fs::copy(&xyz, &path)?;
                    }
                    eprintln!(
                        "mismatch {} step {step} component {i} computed {x:e} reference {y:e} limit {limit:e}",
                        path.display()
                    );
                }
                failed = true;
            }
            // The component with the largest absolute discrepancy can
            // differ from the one nearest its combined error limit.
            peak.components += 1;
            peak.fraction[k] = peak.fraction[k].max(delta / limit);
            if delta > peak.absolute[k] {
                peak.absolute[k] = delta;
                // Large forces may need the relative part of the tolerance.
                // Keep diagnostics off stdout, which is read by the suite.
                if delta > abs && std::env::var_os("RMD_REFERENCE_PEAKS").is_some() {
                    eprintln!(
                        "step {}, component {i}, computed {x:e}, reference {y:e}, \
                         absolute error {delta:e}, limit {limit:e}",
                        md.step()
                    );
                }
            }
        }
        assert!(reference.next().is_none());
        Ok(())
    }
}

fn compare_replay(ordinary: &Simulation, replay: &Simulation, steps: u64) {
    assert_eq!(ordinary.system(), replay.system());
    assert_eq!(ordinary.forces(), replay.forces());
    let a = ordinary.statistics();
    let b = replay.statistics();
    assert_eq!(a.neighbor_builds, b.neighbor_builds);
    assert_eq!(a.buffered_entries, b.buffered_entries);
    assert_eq!(a.active_workers, b.active_workers);
    for sim in [ordinary, replay] {
        assert_eq!(sim.step(), steps);
        assert_eq!(sim.statistics().force_evaluations, steps + 1);
    }
}

/// The same input and seeding convention as the trajectory benchmark.
struct Replay {
    model: String,
    parameters: String,
    tile: [usize; 3],
    temperature: f64,
    warmup: u64,
    steps: u64,
    settings: Settings,
}

impl Replay {
    fn study(fields: &[String]) -> Result<Self> {
        let (dt, fields) = match fields {
            [flag, value, rest @ ..] if flag == "--dt" => (value.parse()?, rest),
            _ => (1., fields),
        };
        let (sampling, fields) = match fields {
            [flag, value, rest @ ..] if flag == "--output" => {
                let mode = match value.as_str() {
                    "0" => Sampling::None,
                    s if s.starts_with("full:") => Sampling::Full(s[5..].parse()?),
                    s => Sampling::Energy(s.parse()?),
                };
                (mode, rest)
            }
            _ => (Sampling::Energy(100), fields),
        };
        let [
            model,
            tile,
            control,
            skin,
            workers,
            warmup,
            steps,
            rest @ ..,
        ] = fields
        else {
            return Err("expected MODEL TILE ENSEMBLE SKIN WORKERS WARMUP STEPS [PARAMS]".into());
        };
        let law = model.split_once(':').ok_or("expected potential:name")?.0;
        let default = match law {
            "lj" => "0.01032:3.405:8.5",
            "morse" => "0.0108:1.55:3.8:8.5",
            "nep" | "extra" | "gas" => "",
            _ => return Err("unsupported force model".into()),
        };
        let parameters = match rest {
            [] => default.into(),
            [value] if !default.is_empty() => value.clone(),
            _ => return Err("unexpected parameters".into()),
        };
        let mut tokens = control.split(':');
        let method = tokens.next().unwrap();
        let mut read = |default| tokens.next().map_or(Ok(default), str::parse::<f64>);
        let temperature = read(if default.is_empty() { 300. } else { 35. })?;
        let tau = read(100.)?;
        let initial = read(temperature)?;
        if tokens.next().is_some() {
            return Err("extra ensemble fields".into());
        }
        let ensemble = match method {
            "nve" => Ensemble::Nve,
            "nhc" => Ensemble::NoseHoover { temperature, tau },
            "svr" => Ensemble::Svr {
                temperature,
                tau,
                seed: 507,
            },
            _ => return Err("expected nve, nhc or svr".into()),
        };
        if ![temperature, tau, initial]
            .iter()
            .all(|&x| x.is_finite() && x > 0.)
        {
            return Err("invalid control field".into());
        }
        Ok(Self {
            model: model.clone(),
            parameters,
            tile: tile
                .split('x')
                .map(str::parse)
                .collect::<std::result::Result<Vec<_>, _>>()?
                .try_into()
                .map_err(|_| "expected replication like 1x2x1")?,
            temperature: initial,
            warmup: warmup.parse()?,
            steps: steps.parse()?,
            settings: Settings {
                dt,
                workers: workers.parse()?,
                skin: skin.parse()?,
                sampling,
                ensemble,
                ..Settings::default()
            },
        })
    }

    /// The reference executable must have enlarged work arrays for
    /// these cases. See tools/shape_cases.py --validate.
    fn shape(name: &str) -> Self {
        Self {
            model: format!("extra:{name}"),
            parameters: String::new(),
            tile: [1; 3],
            temperature: 40.,
            warmup: 50,
            steps: 600,
            settings: Settings {
                sampling: Sampling::Energy(100),
                ..Settings::default()
            },
        }
    }

    fn diagnostic(temperature: f64) -> Self {
        Self {
            model: "nep:FeC_set_5".into(),
            parameters: String::new(),
            tile: [1; 3],
            temperature,
            warmup: 1000,
            steps: 4000,
            settings: Settings {
                workers: 8,
                sampling: Sampling::Energy(100),
                ensemble: Ensemble::NoseHoover {
                    temperature,
                    tau: 100.,
                },
                ..Settings::default()
            },
        }
    }

    fn input(&self, kind: &str, name: &str) -> Result<(Potential, System, Oracle)> {
        if kind == "nep" || kind == "extra" {
            let source = Path::new("assets").join(kind).join(name);
            let fit = source.join("nep.txt");
            let law = Nep4::read(&fit)?;
            return Ok((
                law.into(),
                System::read_xyz(source.join("model.xyz"))?,
                Oracle::Nep(fit),
            ));
        }
        if kind == "gas" {
            // Simple cubic lattice moving together. Still pass the interacting
            // LJ law to LAMMPS so any close images would produce a signal.
            let n = name.parse::<u32>()? as usize;
            if n == 0 {
                return Err("empty gas".into());
            }
            let side = (n as f64).cbrt().ceil() as usize;
            let xyz = (0..n)
                .map(|i| [i % side, i / side % side, i / (side * side)].map(|x| 6. * x as f64))
                .collect();
            let cell = Cell::orthorhombic([6. * side as f64; 3])?;
            let state = System::new(cell, vec!["Ar"; n], xyz)?;
            let law = Potential::LennardJones {
                epsilon: 1.,
                sigma: 1.,
                cutoff: 2.,
            };
            return Ok((law, state, Oracle::Pair("lj:1:1:2".into())));
        }
        let params = self
            .parameters
            .split(':')
            .map(str::parse::<f64>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let law = match (kind, params.as_slice()) {
            ("lj", &[epsilon, sigma, cutoff]) => Potential::LennardJones {
                epsilon,
                sigma,
                cutoff,
            },
            ("morse", &[depth, alpha, equilibrium, cutoff]) => Potential::Morse {
                depth,
                alpha,
                equilibrium,
                cutoff,
            },
            _ => return Err("invalid pair parameters".into()),
        };
        let system = System::read_xyz(format!("assets/models/{name}.xyz"))?;
        Ok((
            law,
            system,
            Oracle::Pair(format!("{kind}:{}", self.parameters)),
        ))
    }

    fn run(
        &self,
        program: &Path,
        work: &Path,
        backend: Backend,
        diagnostic: bool,
        failures: &mut Failures,
    ) -> Result<()> {
        let (kind, name) = self
            .model
            .split_once(':')
            .ok_or("expected potential:name")?;
        let (potential, initial, oracle) = self.input(kind, name)?;
        if std::env::var_os("RMD_REFERENCE_PEAKS").is_some() {
            eprintln!("checking {} on {backend:?}", self.model);
        }
        let mut state = initial;
        if kind == "gas" {
            let speed =
                (3. * KB * self.temperature / (state.masses[0] * MASS_VELOCITY_TO_EV)).sqrt();
            state.velocities.fill([speed, 0., 0.]);
        }
        let create = |sampling| {
            validation_backend::start(
                state.clone(),
                potential.clone(),
                Settings {
                    backend,
                    sampling,
                    ..self.settings
                },
                Some(self.tile),
                (kind != "gas").then_some((self.temperature, 4815)),
            )
        };
        let length = self
            .warmup
            .checked_add(self.steps)
            .ok_or("too many steps")?;
        let mut ordinary = create(self.settings.sampling)?;
        ordinary.advance(self.warmup)?;
        let warmup = ordinary.statistics().neighbor_builds;
        ordinary.advance(self.steps)?;
        let mut md = create(Sampling::Full(1))?;
        let mut peak = [ErrorPeaks::default(); 2];
        let mut count = [0u64; 2];
        let every_frame = std::env::var_os("RMD_FRAME_SWEEP").is_some();

        // The FeC diagnostic counts reuse and rebuild frames separately
        // in the timed interval. General checks also cover the warmup.
        let first = if diagnostic {
            md.advance(self.warmup)?;
            self.warmup + 1
        } else {
            0
        };
        let previous = (failures.frames, failures.components);
        let mut previous_build = false;
        for step in first..=length {
            let before = md.statistics().neighbor_builds;
            if step != 0 {
                md.advance(1)?;
            }
            let rebuilt = md.statistics().neighbor_builds != before;
            if kind == "gas" {
                assert_eq!(md.statistics().buffered_entries, 0);
                assert_eq!(md.sample().unwrap().potential, Some(0.));
                assert_eq!(md.sample().unwrap().virial, Some([[0.; 3]; 3]));
                assert!(md.forces().iter().all(|&f| f == [0.; 3]));
            }
            let sample = if diagnostic {
                previous_build || step.is_multiple_of(37)
            } else {
                step == 1 || step.is_multiple_of(25)
            };
            if every_frame || rebuilt || sample || step == length {
                let i = usize::from(diagnostic && rebuilt);
                oracle.check(program, work, &md, &mut peak[i], failures)?;
                count[i] += 1;
            }
            previous_build = rebuilt;
        }
        compare_replay(&ordinary, &md, length);
        if failures.frames != previous.0 {
            eprintln!(
                "{name} {backend:?} outside tolerance on {} frames, {} components",
                failures.frames - previous.0,
                failures.components - previous.1
            );
        }
        if every_frame {
            assert_eq!(count.iter().sum::<u64>(), length - first + 1);
        }
        if std::env::var_os("RMD_REFERENCE_PEAKS").is_some() {
            for (i, &frames) in count.iter().enumerate() {
                if frames == 0 {
                    continue;
                }
                let phase = if diagnostic {
                    ["reuse", "rebuild"][i]
                } else {
                    "all"
                };
                let [u, w, f] = peak[i].fraction;
                let components = peak[i].components;
                assert_eq!(
                    components,
                    frames * (10 + 3 * md.system().positions.len() as u64)
                );
                eprintln!(
                    "reference {} {backend:?} {phase} frames={frames} components={components} \
                     fractions={u:e},{w:e},{f:e}",
                    self.model
                );
            }
        }
        if diagnostic {
            assert_eq!(count[1], md.statistics().neighbor_builds - warmup);
            for (i, kind) in ["reuse", "rebuild"].iter().enumerate() {
                let [u, w, f] = peak[i].absolute;
                let t = self.temperature;
                println!(
                    "{backend:?} {t} K {kind} ×{} max dU={u:.3e} dW={w:.3e} dF={f:.3e}",
                    count[i]
                );
            }
            return Ok(());
        }
        let stats = md.statistics();
        let [u, w, f] = peak[0].absolute;
        let count = count[0];
        let k = md.kinetic_energy()?;
        let totals = if std::env::var_os("RMD_COUNT_FAILED").is_some() {
            format!(
                " failed_frames={} failed_components={}",
                failures.frames - previous.0,
                failures.components - previous.1
            )
        } else {
            String::new()
        };
        println!(
            "{name} {backend:?} {count} frames dU={u:.3e} dW={w:.3e} dF={f:.3e} K={k:.12} builds={} entries={} active={}{totals}",
            stats.neighbor_builds - warmup,
            stats.buffered_entries,
            stats.active_workers
        );
        Ok(())
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let program = args
        .next()
        .unwrap_or_else(|| "target/reference/nep_reference".into());
    let fields = args
        .map(|x| x.into_string().map_err(|_| "invalid argument encoding"))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if let [flag, backend, rest @ ..] = fields.as_slice()
        && flag == "--capture"
    {
        return capture_frames::run(Path::new(&program), backend, Replay::study(rest)?);
    }
    let cases: Vec<Replay> = match fields.as_slice() {
        [] => vec![Replay::diagnostic(300.), Replay::diagnostic(1300.)],
        [flag, rest @ ..] if flag == "--shapes" && !rest.is_empty() => rest.iter().map(|name| Replay::shape(name)).collect(),
        [flag, rest @ ..] if flag == "--study" => vec![Replay::study(rest)?],
        _ => return Err("usage: check-frames [REFERENCE [--shapes CASE ... | --study [--dt FS] [--output MODE] MODEL TILE ENSEMBLE SKIN WORKERS WARMUP STEPS [PARAMS]]]".into()),
    };
    let work = std::env::temp_dir().join(format!("rusty-md-frames-{}", std::process::id()));
    fs::create_dir(&work)?;
    let save = std::env::var_os("RMD_SAVE_FAILED").is_some();
    let mut failures = Failures {
        collect: save || std::env::var_os("RMD_COUNT_FAILED").is_some(),
        save,
        frames: 0,
        components: 0,
    };
    for backend in validation_backend::backends() {
        for case in &cases {
            case.run(
                Path::new(&program),
                &work,
                backend,
                fields.is_empty(),
                &mut failures,
            )?;
        }
    }
    if !save || failures.frames == 0 {
        fs::remove_dir_all(&work)?;
    }
    if failures.frames != 0 {
        let count = failures.frames;
        return Err(if save {
            format!("{count} failed frames saved under {}", work.display())
        } else {
            format!("{count} failed frames")
        }
        .into());
    }
    Ok(())
}
