//! Untimed replication of a benchmark, including its initial warmup and
//! sample callbacks. Compare every callback to a full trajectory on the
//! same backend. Export matched states for independent force evaluation.
use super::{Backend, Path, Potential, Replay, Result, Sampling, Settings, Simulation, fs};
use std::io::{BufWriter, Write};

fn fields(md: &Simulation) -> Result<Vec<f64>> {
    let s = md.try_sample()?.ok_or("missing frame")?;
    Ok(std::iter::once(s.potential.ok_or("missing potential")?)
        .chain(s.virial.ok_or("missing virial")?.into_iter().flatten())
        .chain(md.try_forces()?.iter().flatten().copied())
        .collect())
}

fn export(dir: &Path, md: &Simulation, law: &Potential) -> Result<()> {
    let state = md.try_system()?;
    let path = dir.join(md.step().to_string());
    let mut xyz = BufWriter::new(fs::File::create_new(path.with_extension("xyz"))?);
    state.write_xyz(&mut xyz)?;
    xyz.flush()?;
    let cpu = Simulation::new(
        state.clone(),
        law.clone(),
        Settings {
            backend: Backend::Portable,
            skin: 0.,
            ..Settings::default()
        },
    )?;
    let mut out = BufWriter::new(fs::File::create_new(path.with_extension("csv"))?);
    let observed = fields(md)?;
    let control = fields(&cpu)?;
    assert_eq!(observed.len(), 10 + 3 * state.ids.len());
    assert_eq!(observed.len(), control.len());
    for (x, y) in observed.into_iter().zip(control) {
        writeln!(out, "{x},{y}")?;
    }
    out.flush()?;
    Ok(())
}

pub(super) fn run(dir: &Path, backend: &str, trial: Replay) -> Result<()> {
    let backend = match backend {
        "portable" => Backend::Portable,
        "avx512" => Backend::Avx512,
        "cuda" => super::validation_backend::required_cuda().ok_or("set RMD_CUDA_REQUIRED")?,
        _ => return Err("expected portable, avx512 or cuda".into()),
    };
    let (kind, name) = trial.model.split_once(':').ok_or("missing potential")?;
    if kind == "gas" {
        return Err("the trajectory benchmark replay needs a file input".into());
    }
    let (law, initial, _) = trial.input(kind, name)?;
    let create = |sampling| {
        super::validation_backend::start(
            initial.clone(),
            law.clone(),
            Settings {
                backend,
                sampling,
                ..trial.settings
            },
            Some(trial.tile),
            Some((trial.temperature, 4815)),
        )
    };
    let w = trial.warmup;
    let n = trial.steps;
    if n == 0 {
        return Err("expected a nonempty trajectory".into());
    }
    let end = w.checked_add(n).ok_or("too many steps")?;
    let mut ordinary = create(trial.settings.sampling)?;
    ordinary.advance(w)?;
    let before = ordinary.try_statistics()?.neighbor_builds;
    let mut samples = Vec::new();
    ordinary.run_samples(n, |s| samples.push(s))?;
    let stats = ordinary.try_statistics()?;
    let period = match trial.settings.sampling {
        Sampling::None => None,
        Sampling::Energy(k) | Sampling::Full(k) => Some(k),
        Sampling::Kinetic(_) => return Err("expected benchmark sampling".into()),
    };
    let expected = period.map_or(0, |k| end / k - w / k);
    assert_eq!(samples.len() as u64, expected);

    let mut full = create(Sampling::Full(1))?;
    let mut seen = 0;
    let mut frames = vec![0, 1, w, w + 1, w + n / 3, end - n / 3, end];
    frames.sort_unstable();
    frames.dedup();
    for &step in &frames {
        // Never allow a multi-step graph or callback batching on the
        // control run, even if the timed workload already used Full(1).
        while seen < step {
            full.advance(1)?;
            seen += 1;
            let mut s = full.try_sample()?.ok_or("missing control sample")?;
            assert_eq!(s.step, seen);
            if s.step > w
                && let Some(k) = period
                && s.step.is_multiple_of(k)
            {
                if matches!(trial.settings.sampling, Sampling::Energy(_)) {
                    s.virial = None;
                }
                let index = (s.step / k - w / k - 1) as usize;
                assert_eq!(samples[index], s);
            }
        }
        export(dir, &full, &law)?;
    }
    assert_eq!(seen, end);
    super::compare_replay(&ordinary, &full, end);
    println!("frames,samples,atoms,rebuilds,entries,active,final_kinetic");
    println!(
        "{},{},{},{},{},{},{:.12}",
        frames.len(),
        expected,
        ordinary.try_system()?.ids.len(),
        stats.neighbor_builds - before,
        stats.buffered_entries,
        stats.active_workers,
        ordinary.kinetic_energy()?
    );
    Ok(())
}
