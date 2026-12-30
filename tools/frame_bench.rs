//! Measure completed steps with full-frame or scalar-only callbacks.
//! Both modes request identical energies and all nine virial components.
mod bench_backend;
use rusty_md::{
    Ensemble, Initialization, Nep4, Potential, Sampling, Simulation, SimulationSpec, System,
};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [device, workers, family, source, kind, period, warmup, steps] = &args[..] else {
        return Err("usage: frame-bench portable|avx512|cuda:IDS WORKERS lj|nep PATH frame|sample PERIOD WARMUP STEPS".into());
    };
    let backend = bench_backend::parse(device);
    let workers = workers.parse()?;
    let period: u64 = period.parse()?;
    let warmup: u64 = warmup.parse()?;
    let steps: u64 = steps.parse()?;
    if period == 0 || warmup < period || steps < period {
        return Err("both warmup and measured steps must include a positive sample period".into());
    }
    let complete = match kind.as_str() {
        "frame" => true,
        "sample" => false,
        _ => return Err("expected frame or sample".into()),
    };
    let start = Instant::now();
    let (system, potential, temperature) = match family.as_str() {
        "lj" => (
            System::read_xyz(source)?,
            Potential::LennardJones {
                epsilon: 0.01032,
                sigma: 3.405,
                cutoff: 8.5,
            },
            35.,
        ),
        "nep" => {
            let path = Path::new(source);
            (
                System::read_xyz(path.join("model.xyz"))?,
                Nep4::read(path.join("nep.txt"))?.into(),
                110.,
            )
        }
        _ => return Err("expected lj with an Ar XYZ file or nep with a model directory".into()),
    };
    let atoms = system.positions.len();
    let dt = 0.25;
    let mut md = SimulationSpec {
        system,
        potential,
        dt,
        skin: 0.6,
        ensemble: Ensemble::Svr {
            temperature,
            tau: 100.,
            seed: 507,
        },
    }
    .start_with(
        backend,
        workers,
        Sampling::Full(period),
        Initialization {
            thermal: Some((temperature, 4815)),
            repeats: None,
        },
    )?;
    let setup = start.elapsed().as_secs_f64() * 1e6;
    let run = |md: &mut Simulation, n| -> rusty_md::Result<u64> {
        let mut count = 0;
        if complete {
            md.run(n, |frame| {
                black_box(frame);
                count += 1;
            })?;
        } else {
            md.run_samples(n, |sample| {
                black_box(sample);
                count += 1;
            })?;
        }
        Ok(count)
    };
    let start = Instant::now();
    let first = run(&mut md, warmup)?;
    let first_run = start.elapsed().as_secs_f64() * 1e6;
    assert_eq!(first, warmup / period);
    let before = md.try_statistics()?;
    let start = Instant::now();
    let samples = run(&mut md, steps)?;
    let us_step = start.elapsed().as_secs_f64() * 1e6 / steps as f64;
    assert_eq!(samples, md.step() / period - first);
    assert_eq!(md.step(), warmup + steps);
    let kinetic = md.kinetic_energy()?.to_bits();
    let after = md.try_statistics()?;
    assert_eq!(after.force_evaluations - before.force_evaluations, steps);
    let builds = after.neighbor_builds - before.neighbor_builds;
    let active = after.active_workers;
    let normalized = 86.4 / us_step;
    let rate = normalized * dt;
    println!(
        "backend,workers,active,atoms,mode,period,warmup,steps,dt_fs,samples,rebuilds,kinetic_bits,setup_us,first_run_us,us_step,us_day,us_day_1fs"
    );
    println!(
        "\"{backend:?}\",{workers},{active},{atoms},{kind},{period},{warmup},{steps},{dt},{samples},{builds},{kinetic},{setup},{first_run},{us_step},{rate},{normalized}"
    );
    Ok(())
}
