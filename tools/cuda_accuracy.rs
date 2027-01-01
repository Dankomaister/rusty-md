//! Untimed matched-coordinate checks. The independent executable receives
//! exactly the coordinates downloaded at the observation, even after edits.
mod validation_backend;
use rusty_md::{Atom, Backend, Cell, Edit, Ensemble, Nep4, Sampling, Settings, Simulation, System};
use std::borrow::Cow;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn values(md: &Simulation) -> Result<Vec<f64>> {
    let obs = md.try_sample()?.ok_or("missing observation")?;
    Ok(std::iter::once(obs.potential.ok_or("missing energy")?)
        .chain(obs.virial.ok_or("missing virial")?.into_iter().flatten())
        .chain(md.try_forces()?.iter().flatten().copied())
        .collect())
}

struct Reference {
    binary: PathBuf,
    model: PathBuf,
    scratch: PathBuf,
    mixed: bool,
    derivatives: bool,
    cutoff: f64,
}

impl Drop for Reference {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.scratch);
    }
}

impl Reference {
    // NEP_CPU sizes its linked-cell array by volume. For a huge isolated
    // orthogonal box, prove that all nonzero translations are out of range
    // in both cells before shrinking only the independent evaluator's box.
    // Do not wrap, recenter or round the coordinates.
    fn oracle_cell<'a>(&self, state: &'a System) -> Result<Cow<'a, System>> {
        let vectors = state.cell.vectors();
        if vectors.iter().flatten().all(|x| x.abs() <= 4096.) {
            return Ok(Cow::Borrowed(state));
        }
        let mut extent = 0_f64;
        for (i, row) in vectors.iter().enumerate() {
            if row.iter().enumerate().any(|(j, &x)| i != j && x != 0.) {
                return Err("cannot reduce a large skew cell".into());
            }
            let mut hi = f64::NEG_INFINITY;
            let mut lo = f64::INFINITY;
            for x in &state.positions {
                hi = hi.max(x[i]);
                lo = lo.min(x[i]);
            }
            extent = extent.max(hi - lo);
        }
        let side = (extent + 4. * self.cutoff).ceil().max(128.);
        if (0..3).any(|i| vectors[i][i] < side) || side > 4096. {
            return Err("the isolated reference cell would lose an image or be too large".into());
        }
        let mut copy = state.clone();
        copy.cell = Cell::orthorhombic([side; 3])?;
        Ok(Cow::Owned(copy))
    }

    fn independent(&self, system: &System) -> Result<Vec<f64>> {
        let xyz = self.scratch.join("state.xyz");
        let out = self.scratch.join("state.ref");
        self.oracle_cell(system)?
            .write_xyz(fs::File::create(&xyz)?)?;
        let result = Command::new(&self.binary)
            .args([&self.model, &xyz, &out])
            .env("OMP_NUM_THREADS", "1")
            .output()?;
        if !result.status.success() {
            return Err(format!("NEP_CPU exited with {result:?}").into());
        }
        let text = fs::read_to_string(&out)?;
        fs::remove_file(out)?;
        Ok(text
            .split_whitespace()
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?)
    }

    // Centred sixth-order differences of independent FP64 energies.
    // Use this only on a small, smooth fixture away from cutoff crossings.
    // The CUDA forces and virial retain their analytic component bounds.
    fn differences(&self, state: &System, energy: f64) -> Result<Vec<f64>> {
        let mut out = vec![energy];
        for k in 0..9 + 3 * state.ids.len() {
            let h = if k < 9 { 1. / 2048. } else { 1. / 1024. };
            let at = |scale: f64| -> Result<f64> {
                let delta = scale * h;
                let mut s = state.clone();
                if k < 9 {
                    // W[a,b] = -dU/d strain[b,a]. Transform each lattice
                    // vector by the same map as each Cartesian position.
                    let mut cell = s.cell.vectors();
                    for x in s.positions.iter_mut().chain(&mut cell) {
                        x[k % 3] += delta * x[k / 3];
                    }
                    s.cell = Cell::new(cell)?;
                } else {
                    s.positions[(k - 9) / 3][k % 3] += delta;
                }
                Ok(self.independent(&s)?[0])
            };
            let diff = |a: f64| -> Result<f64> { Ok(at(-a)? - at(a)?) };
            out.push((45. * diff(1.)? - 9. * diff(2.)? + diff(3.)?) / (60. * h));
        }
        Ok(out)
    }

    fn check(&self, gpu: &Simulation, model: &Nep4, stage: &str) -> Result<usize> {
        let state = gpu.try_system()?;
        let n = state.ids.len();
        let cpu = Simulation::new(
            state.clone(),
            model.clone(),
            Settings {
                backend: Backend::Portable,
                skin: 0.,
                sampling: Sampling::Full(1),
                ..Settings::default()
            },
        )?;
        let portable = values(&cpu)?;
        let independent = self.independent(state)?;
        let observed = values(gpu)?;
        assert_eq!(independent.len(), 10 + n * 3);
        let oracle_peak = independent[10..]
            .chunks_exact(3)
            .map(|f| f[0].hypot(f[1]).hypot(f[2]))
            .fold(0., f64::max);
        let mut violations = 0;
        let mut checks = vec![
            ("portable-oracle", &portable, &independent, false),
            ("cuda-portable", &observed, &portable, self.mixed),
            ("cuda-oracle", &observed, &independent, self.mixed),
        ];
        let fd;
        if self.derivatives && stage == "initial" {
            fd = self.differences(state, independent[0])?;
            checks.push(("oracle-fd", &independent, &fd, false));
            checks.push(("cuda-fd", &observed, &fd, self.mixed));
        }
        for (pair, x, y, mixed) in checks {
            let mut max = [0_f64; 3];
            let mut fraction = max;
            let mut signed = max;
            let mut rms = max;
            let mut count = [0; 3];
            let mut bad = 0;
            assert_eq!(x.len(), y.len());
            for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
                let k = if i == 0 {
                    0
                } else if i < 10 {
                    1
                } else {
                    2
                };
                let (abs, rel) = match (mixed, k) {
                    (false, 0 | 1) => (1e-8, 1e-10),
                    (false, _) => (1e-9, 1e-10),
                    (true, 0) => (2e-6 * n as f64, 2e-6),
                    (true, 1) => (1e-5 * n as f64, 1e-5),
                    (true, _) => (1e-4, 2e-5),
                };
                let error = a - b;
                let limit = abs + rel * b.abs();
                if !error.is_finite() || !limit.is_finite() {
                    return Err(format!("nonfinite {pair} component {i}, {a} versus {b}").into());
                }
                bad += usize::from(error.abs() > limit);
                count[k] += 1;
                signed[k] += error;
                rms[k] = rms[k].hypot(error);
                max[k] = max[k].max(error.abs());
                fraction[k] = fraction[k].max(error.abs() / limit);
            }
            print!(
                "{stage},{},{n},{},{pair},{bad}",
                gpu.step(),
                gpu.try_statistics()?.neighbor_builds
            );
            for k in 0..3 {
                let m = f64::from(count[k]);
                print!(
                    ",{},{},{},{}",
                    max[k],
                    fraction[k],
                    signed[k] / m,
                    rms[k] / m.sqrt()
                );
            }
            println!(",{},{oracle_peak}", independent[0]);
            violations += bad;
        }
        Ok(violations)
    }
}

/// Exercise both reverse-slot lifetimes through edits, matching the
/// partition regression. Check each integration at its own coordinates.
/// Differences between the two integrations are diagnostic only.
fn list_edits(oracle: &Reference, fit: &Nep4, xyz: &str, backend: Backend) -> Result<()> {
    let system = System::read_xyz(xyz)?;
    let start = |skin| {
        validation_backend::start(
            system.clone(),
            fit.clone(),
            Settings {
                backend,
                skin,
                dt: 0.01,
                sampling: Sampling::Full(1),
                ..Settings::default()
            },
            None,
            Some((110., 123)),
        )
    };
    let mut buffered = start(0.6)?;
    let mut rebuilt = start(0.)?;
    let state = buffered.try_system()?;
    if state.ids.len() < 2 {
        return Err("list edits require at least two atoms".into());
    }
    let i = state.ids.len() / 2;
    let id = state.ids[i];
    let atom = Atom {
        species: state.species[i].clone(),
        mass: state.masses[i],
        position: state.positions[i],
        velocity: state.velocities[i],
    };
    eprintln!("stage,step,buffered_builds,rebuilt_builds,du,dw,df,dx,dv");
    let check = |tag: &str, a: &Simulation, b: &Simulation| -> Result<usize> {
        let bad = oracle.check(a, fit, &format!("{tag}-buffered"))?
            + oracle.check(b, fit, &format!("{tag}-rebuilt"))?;
        let (s, t) = (a.try_system()?, b.try_system()?);
        assert_eq!(a.step(), b.step());
        assert_eq!(s.ids, t.ids);
        assert_eq!(s.species, t.species);
        let (x, y) = (values(a)?, values(b)?);
        let peak = |p: &[f64], q: &[f64]| {
            assert_eq!(p.len(), q.len());
            p.iter()
                .zip(q)
                .map(|(u, v)| (u - v).abs())
                .fold(0., f64::max)
        };
        let du = (x[0] - y[0]).abs();
        let dw = peak(&x[1..10], &y[1..10]);
        let df = peak(&x[10..], &y[10..]);
        let dx = peak(s.positions.as_flattened(), t.positions.as_flattened());
        let dv = peak(s.velocities.as_flattened(), t.velocities.as_flattened());
        eprintln!(
            "{tag},{},{},{},{du},{dw},{df},{dx},{dv}",
            a.step(),
            a.try_statistics()?.neighbor_builds,
            b.try_statistics()?.neighbor_builds
        );
        Ok(bad)
    };
    let mut bad = check("initial", &buffered, &rebuilt)?;
    buffered.advance(1)?;
    assert_eq!(buffered.trial(Edit::Delete(id), |_| false)?, None);
    buffered.advance(2)?;
    rebuilt.advance(3)?;
    bad += check("moving", &buffered, &rebuilt)?;
    assert!(buffered.try_statistics()?.neighbor_builds < rebuilt.try_statistics()?.neighbor_builds);
    buffered.delete(id)?;
    rebuilt.delete(id)?;
    bad += check("delete", &buffered, &rebuilt)?;
    buffered.advance(1)?;
    rebuilt.advance(1)?;
    bad += check("moving-deleted", &buffered, &rebuilt)?;
    let fresh = buffered.insert(atom.clone())?;
    assert_ne!(fresh, id);
    assert_eq!(fresh, rebuilt.insert(atom)?);
    bad += check("restore", &buffered, &rebuilt)?;
    buffered.advance(3)?;
    rebuilt.advance(3)?;
    bad += check("final", &buffered, &rebuilt)?;
    if bad != 0 {
        return Err(format!("{bad} components outside the declared limits").into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    const USAGE: &str = "expected NEP_CPU fp64|mixed MODEL followed by --list-edits XYZ, --snapshots LIST or XYZ nve|nhc|svr TEMPERATURE TAU DT SKIN STEPS SEED [--derivatives | --tile XxYxZ]";
    let [reference, policy, model, run @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let mixed = match policy.as_str() {
        "fp64" => false,
        "mixed" => true,
        _ => return Err("unknown policy".into()),
    };
    let backend = validation_backend::required_cuda().ok_or("set RMD_CUDA_REQUIRED")?;
    let fit = Nep4::read(model)?;
    let scratch = std::env::temp_dir().join(format!("rmd-accuracy-{}", std::process::id()));
    fs::create_dir(&scratch)?;
    let mut oracle = Reference {
        binary: reference.into(),
        model: model.into(),
        scratch,
        mixed,
        derivatives: false,
        cutoff: fit
            .cutoffs()
            .iter()
            .flatten()
            .copied()
            .fold(fit.zbl().map_or(0., |r| r[1]), f64::max),
    };
    println!(
        "stage,step,atoms,builds,comparison,violations,u_abs,u_limit,u_mean,u_rms,w_abs,w_limit,w_mean,w_rms,f_abs,f_limit,f_mean,f_rms,oracle_U,oracle_peak"
    );
    if let [flag, xyz] = run
        && flag == "--list-edits"
    {
        return list_edits(&oracle, &fit, xyz, backend);
    }
    if let [flag, list] = run
        && flag == "--snapshots"
    {
        // Keep the module loaded across independent initializations.
        // Each line names one system, each stage is its one-based line number.
        let inputs = fs::read_to_string(list)?;
        if inputs.trim().is_empty() {
            return Err("empty snapshot list".into());
        }
        let mut bad = 0;
        for (i, path) in inputs.lines().enumerate() {
            let md = validation_backend::start(
                System::read_xyz(path)?,
                fit.clone(),
                Settings {
                    backend,
                    dt: 0.01,
                    skin: 0.6,
                    sampling: Sampling::Full(1),
                    ..Settings::default()
                },
                None,
                None,
            )?;
            bad += oracle.check(&md, &fit, &(i + 1).to_string())?;
        }
        if bad != 0 {
            return Err(format!("{bad} components outside the declared limits").into());
        }
        return Ok(());
    }
    let [
        input,
        mode,
        temperature,
        tau,
        dt,
        skin,
        steps,
        seed,
        flags @ ..,
    ] = run
    else {
        return Err(USAGE.into());
    };
    let repeats = match flags {
        [] => None,
        [flag] if flag == "--derivatives" => {
            oracle.derivatives = true;
            None
        }
        [flag, tile] if flag == "--tile" => Some(
            tile.split('x')
                .map(str::parse)
                .collect::<std::result::Result<Vec<_>, _>>()?
                .try_into()
                .map_err(|_| USAGE)?,
        ),
        _ => return Err(USAGE.into()),
    };
    let system = System::read_xyz(Path::new(input))?;
    let temperature = temperature.parse()?;
    let tau = tau.parse()?;
    let ensemble = match mode.as_str() {
        "nve" => Ensemble::Nve,
        "nhc" => Ensemble::NoseHoover { temperature, tau },
        "svr" => Ensemble::Svr {
            temperature,
            tau,
            seed: 507,
        },
        _ => return Err("unknown ensemble".into()),
    };
    let mut md = validation_backend::start(
        system,
        fit.clone(),
        Settings {
            backend,
            dt: dt.parse()?,
            skin: skin.parse()?,
            ensemble,
            sampling: Sampling::Full(1),
            ..Settings::default()
        },
        repeats,
        if seed == "keep" {
            None
        } else {
            Some((temperature, seed.parse()?))
        },
    )?;
    let mut bad = oracle.check(&md, &fit, "initial")?;
    let steps: u64 = steps.parse()?;
    while md.step() < steps {
        md.advance((md.step() + 1).min(steps - md.step()))?;
        bad += oracle.check(&md, &fit, "moving")?;
    }
    let s = md.try_system()?;
    if s.ids.len() > 1 {
        let i = s.ids.len() - 1;
        let old = s.ids[i];
        let atom = Atom {
            species: s.species[i].clone(),
            mass: s.masses[i],
            position: s.positions[i],
            velocity: s.velocities[i],
        };
        md.delete(old)?;
        bad += oracle.check(&md, &fit, "delete")?;
        assert_ne!(old, md.insert(atom)?);
        bad += oracle.check(&md, &fit, "restore")?;
    }
    if bad != 0 {
        return Err(format!("{bad} components outside the declared limits").into());
    }
    Ok(())
}
