//! Repeated end-to-end fixed-length trajectories with identical initial
//! conditions. An external driver may constrain affinity for the full team.
#[cfg(feature = "profile-workers")]
mod bench_trace;
use rusty_md::{
    Backend, Cell, Ensemble, Initialization, KB, MASS_VELOCITY_TO_EV, Nep4, Potential, Sampling,
    SimulationSpec, System,
};
use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

const USAGE:&str="Usage: rmd-bench LAW:NAME BACKEND WORKERS STEPS [REPEATS=5] [WARMUP=20] [ENSEMBLE=nve] [SKIN=0.6] [OUTPUT=100] [TILE=1x1x1] [PAIR]
  LAW:NAME    lj:orthorhombic/Ar_500 | morse:triclinic/Ar_108 | nep:FeC_set_5 | extra:GaAs | gas:3000
  BACKEND     portable | avx512 | cuda | cuda:0,1 (one host worker)
  ENSEMBLE    nve | nhc | svr with optional :temperature[:tau[:initial_temperature]]
              Temperatures in K, tau in fs. Default tau 100, both temperatures
              35 for argon pairs or 300 for NEP and the force-free gas.
              E.g. nhc:1300:100 or nhc:300:10:75. Maxwell seed 4815 except
              gas:N, which uses N identical Ar velocities along x.
  OUTPUT      energy interval, 0 to disable or e.g. full:10 for virials
  TILE        positive repeats of the XYZ cell
  PAIR        LJ epsilon:sigma:cutoff (default 0.01032:3.405:8.5)
              Morse depth:alpha:equilibrium:cutoff (default 0.0108:1.55:3.8:8.5)
Set RMD_INPUTS to a corpus directory, e.g. tests/fixtures/synthetic (default assets).
Optional RMD_DT_FS sets the physical timestep in fs (default 1).
RMD_COSTS=1 also reports setup, first warmup, timestep and normalized rate.
RMD_REBUILD_STEPS=path writes one-based list rebuild steps from a separate
diagnostic replay (one repetition including warmup, no timing output).
Optional RMD_CPUS=0,1,2,... pins one Linux thread per CPU before warmup.
Optional RMD_INITIAL_XYZ=path creates a new file with the exact starting state.
RMD_TRACE=path with --features profile-workers times CPU assignments and rebuild phases.
Use --features profile to include NEP site timings and packet counts.
One CSV row for each repetition. Setup, initial force and warmup are excluded.";

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    if !(4..=11).contains(&args.len()) {
        return Err(USAGE.into());
    }
    let arg = |k: usize, default: &'static str| args.get(k).map_or(default, String::as_str);
    let case = &args[0];
    let (law, name) = case.split_once(':').ok_or(USAGE)?;
    let backend = match args[1].as_str() {
        "portable" => Backend::Portable,
        "avx512" => Backend::Avx512,
        "cuda" => Backend::cuda(&[0])?,
        value if value.starts_with("cuda:") => Backend::Cuda(value[5..].parse()?),
        _ => return Err(USAGE.into()),
    };
    #[cfg(feature = "cuda")]
    if matches!(backend, Backend::Cuda(_)) && std::env::var_os("RMD_TRACE").is_some() {
        return Err(
            "RMD_TRACE records CPU worker timings. Use tools/cuda-trace.sh for CUDA".into(),
        );
    }
    let workers = args[2].parse()?;
    let steps: u64 = args[3].parse()?;
    let repeats: usize = arg(4, "5").parse()?;
    let warmup = arg(5, "20").parse()?;
    let control = arg(6, "nve");
    let skin = arg(7, "0.6").parse()?;
    let output = arg(8, "100");
    let tile = arg(9, "1x1x1");
    let reps: [usize; 3] = tile
        .split('x')
        .map(str::parse)
        .collect::<std::result::Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| USAGE)?;
    if steps == 0 || repeats == 0 {
        return Err("steps and repeats must be positive".into());
    }
    let pair = arg(
        10,
        match law {
            "lj" => "0.01032:3.405:8.5",
            "morse" => "0.0108:1.55:3.8:8.5",
            _ => "",
        },
    );
    let params = pair
        .split_terminator(':')
        .map(str::parse::<f64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let root = std::env::var("RMD_INPUTS").unwrap_or_else(|_| "assets".into());
    let (file, potential, default_t) = match (law, params.as_slice()) {
        ("lj", &[epsilon, sigma, cutoff]) => (
            format!("{root}/models/{name}.xyz"),
            Potential::LennardJones {
                epsilon,
                sigma,
                cutoff,
            },
            35.,
        ),
        ("morse", &[depth, alpha, equilibrium, cutoff]) => (
            format!("{root}/models/{name}.xyz"),
            Potential::Morse {
                depth,
                alpha,
                equilibrium,
                cutoff,
            },
            35.,
        ),
        ("nep" | "extra", []) => (
            format!("{root}/{law}/{name}/model.xyz"),
            Nep4::read(format!("{root}/{law}/{name}/nep.txt"))?.into(),
            300.,
        ),
        ("gas", []) => (
            String::new(),
            Potential::LennardJones {
                epsilon: 1.,
                sigma: 1.,
                cutoff: 2.,
            },
            300.,
        ),
        _ => return Err(USAGE.into()),
    };
    let mut fields = control.split(':');
    let method = fields.next().ok_or(USAGE)?;
    let mut next = |default: f64| fields.next().map_or(Ok(default), str::parse::<f64>);
    let temperature = next(default_t)?;
    let tau = next(100.)?;
    let initial_t = next(temperature)?;
    if fields.next().is_some()
        || ![temperature, tau, initial_t]
            .into_iter()
            .all(|v| v.is_finite() && v > 0.)
    {
        return Err(USAGE.into());
    }
    let ensemble = match method {
        "nve" => Ensemble::Nve,
        "nhc" => Ensemble::NoseHoover { temperature, tau },
        "svr" => Ensemble::Svr {
            temperature,
            tau,
            seed: 507,
        },
        _ => return Err(USAGE.into()),
    };
    let sampling = match output {
        "0" => Sampling::None,
        s if s.starts_with("full:") => Sampling::Full(s[5..].parse()?),
        _ => Sampling::Energy(output.parse()?),
    };
    let dt = std::env::var("RMD_DT_FS").map_or(Ok(1.), |v| v.parse::<f64>())?;
    let costs = std::env::var_os("RMD_COSTS").is_some();
    let initialization = Initialization {
        repeats: Some(reps),
        thermal: (law != "gas").then_some((initial_t, 4815)),
    };
    let system = if law == "gas" {
        // With identical velocities no two sites move closer, even under
        // global rescaling. This is the force-free thermostat diagnostic.
        let n = name.parse::<usize>()?;
        if n == 0 || n > u32::MAX as usize {
            return Err(USAGE.into());
        }
        let side = (n as f64).cbrt().ceil() as usize;
        let positions = (0..n)
            .map(|i| [i % side, i / side % side, i / side / side].map(|x| 6. * x as f64))
            .collect();
        let mut gas = System::new(
            Cell::orthorhombic([6. * side as f64; 3])?,
            vec!["Ar"; n],
            positions,
        )?;
        let speed = (3. * KB * initial_t / (gas.masses[0] * MASS_VELOCITY_TO_EV)).sqrt();
        gas.velocities.fill([speed, 0., 0.]);
        gas
    } else {
        System::read_xyz(file)?
    };
    let initial_path = std::env::var_os("RMD_INITIAL_XYZ");
    let gated = std::env::var_os("RMD_COUNTER_GATE").is_some();
    let atoms = reps
        .iter()
        .try_fold(system.ids.len(), |n, k| n.checked_mul(*k))
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or("invalid replication factors")?;
    let spec = SimulationSpec {
        system,
        potential,
        dt,
        skin,
        ensemble,
    };
    if let Some(path) = std::env::var_os("RMD_REBUILD_STEPS") {
        use std::io::{BufWriter, Write};
        if repeats != 1 || initial_path.is_some() || gated {
            return Err(
                "rebuild replay needs one repeat without RMD_INITIAL_XYZ or RMD_COUNTER_GATE"
                    .into(),
            );
        }
        let total = steps.checked_add(warmup).ok_or("replay length overflow")?;
        let mut sim = spec.start_with(backend, workers, sampling, initialization)?;
        let mut file = BufWriter::new(std::fs::File::create_new(path)?);
        let mut builds = sim.try_statistics()?.neighbor_builds;
        for step in 1..=total {
            sim.advance(1)?;
            let n = sim.try_statistics()?.neighbor_builds;
            if n != builds {
                assert_eq!(n, builds + 1);
                writeln!(file, "{step}")?;
                builds = n;
            }
        }
        file.flush()?;
        eprintln!(
            "diagnostic {total} steps, {} rebuilds after setup, final kinetic {:.12}",
            builds - 1,
            sim.kinetic_energy()?
        );
        return Ok(());
    }
    let mut times = Vec::new();
    let cpus = std::env::var("RMD_CPUS").ok();
    let ids = cpus
        .as_deref()
        .map(|list| parse_cpus(list, workers))
        .transpose()?;
    let extra = if costs {
        ",dt_fs,us_day_1fs,setup_us,first_run_us"
    } else {
        ""
    };
    println!(
        "case,tile,atoms,backend,workers,active,ensemble,skin,output,warmup,steps,rep,us_step,us_day,rebuilds,entries,final_kinetic,pair{extra}"
    );
    #[cfg(feature = "profile-workers")]
    let mut trace = bench_trace::Trace::from_env(steps, workers.min(atoms))?;
    for rep in 1..=repeats {
        // Each repeat should create its workers with the same broad
        // affinity. The previous repeat pinned the caller to one core.
        if let Some(list) = &cpus {
            set_affinity(std::process::id(), list)?;
        }
        let start = Instant::now();
        let mut sim = spec
            .clone()
            .start_with(backend, workers, sampling, initialization)?;
        let setup_us = start.elapsed().as_secs_f64() * 1e6;
        if rep == 1
            && let Some(path) = &initial_path
        {
            use std::io::{BufWriter, Write};
            let mut output = BufWriter::new(std::fs::File::create_new(path)?);
            sim.try_system()?.write_xyz(&mut output)?;
            output.flush()?;
        }
        if let Some(ids) = &ids
            && !matches!(backend, Backend::Cuda(_))
        {
            pin(ids)?;
        }
        let start = Instant::now();
        sim.advance(warmup)?;
        let first_run_us = start.elapsed().as_secs_f64() * 1e6;
        let before = sim.statistics();
        if gated {
            counter_gate("ready")?;
        }
        let start = Instant::now();
        #[cfg(feature = "profile-workers")]
        let tracing = trace.is_some();
        #[cfg(not(feature = "profile-workers"))]
        let tracing = false;
        if tracing {
            #[cfg(feature = "profile-workers")]
            if let Some(t) = trace.as_mut() {
                t.record(&mut sim)?;
            }
        } else {
            sim.run_samples(steps, |sample| {
                black_box(sample);
            })?;
        }
        let t = start.elapsed().as_secs_f64() * 1e6 / steps as f64;
        if gated {
            counter_gate("done")?;
        }
        #[cfg(feature = "profile-workers")]
        if let Some(t) = trace.as_mut() {
            t.save(rep, before)?;
        }
        let stats = sim.statistics();
        #[cfg(feature = "profile-workers")]
        if !matches!(backend, Backend::Cuda(_)) {
            let a = stats.profile;
            let b = before.profile;
            let factor = 1e6 / steps as f64;
            let time = |t: std::time::Duration| t.as_secs_f64() * factor;
            let rebuild = time(a.rebuild - b.rebuild);
            let pack = time(a.refresh - b.refresh);
            let compute = time(a.compute - b.compute);
            let reduce = time(a.reduce - b.reduce);
            let rest = t - rebuild - pack - compute - reduce;
            let mean = time(a.worker_mean - b.worker_mean);
            let longest = time(a.worker_longest - b.worker_longest);
            eprintln!(
                "  µs/step list {rebuild:.2}, pack {pack:.2}, force {compute:.2} (worker mean {mean:.2}, longest {longest:.2}), merge {reduce:.2}, rest {rest:.2}"
            );
            #[cfg(feature = "profile")]
            eprintln!(
                "  NEP worker µs summed per step, descriptors {:.2}, invariants {:.2}, NN {:.2}, reverse {:.2}",
                time(a.forward - b.forward),
                time(a.invariants - b.invariants),
                time(a.network - b.network),
                time(a.backward - b.backward)
            );
        }
        let k = black_box(sim.kinetic_energy()?);
        assert_eq!(stats.force_evaluations - before.force_evaluations, steps);
        assert!(k.is_finite());
        let extra = if costs {
            format!(",{dt},{:.8},{setup_us:.2},{first_run_us:.2}", 86.4 / t)
        } else {
            String::new()
        };
        let name = match backend {
            Backend::Cuda(_) => format!("\"{backend:?}\""),
            _ => format!("{backend:?}"),
        };
        println!(
            "{case},{tile},{atoms},{name},{workers},{},{control},{skin},{output},{warmup},{steps},{rep},{t:.6},{:.8},{},{},{k:.12},{pair}{extra}",
            stats.active_workers,
            86.4 * dt / t,
            stats.neighbor_builds - before.neighbor_builds,
            stats.buffered_entries
        );
        times.push(t);
    }
    let median = |v: &mut [f64]| {
        v.sort_by(f64::total_cmp);
        0.5 * (v[v.len() / 2] + v[(v.len() - 1) / 2])
    };
    let med = median(&mut times);
    let mut dev: Vec<_> = times.iter().map(|t| (t - med).abs()).collect();
    let mad = median(&mut dev);
    eprintln!(
        "{case} {atoms} atoms {backend:?} ×{workers} {control} {steps} steps ×{repeats}: {med:.3} µs/step (MAD {mad:.3}), {:.6} µs/day",
        86.4 * dt / med
    );
    Ok(())
}

// Benchmark-only placement, never performed for library clients. This
// process has just the main thread and its current simulation team.
fn parse_cpus(cpus: &str, workers: usize) -> Result<Vec<u32>> {
    let ids = cpus
        .split(',')
        .map(str::parse::<u32>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if ids.len() != workers || ids.iter().enumerate().any(|(i, id)| ids[..i].contains(id)) {
        return Err("RMD_CPUS must list one distinct CPU per worker".into());
    }
    Ok(ids)
}

fn pin(ids: &[u32]) -> Result<()> {
    // On repeated in-process trials, /proc can still list an exiting
    // task briefly after the previous team's joins. Wait for a complete,
    // unambiguous set of TIDs before pinning, outside the measured window.
    let start = Instant::now();
    let pid = std::process::id();
    let mut tasks = vec![0; ids.len()];
    loop {
        // Kernel TIDs need not identify workers in creation order.
        // Match the explicit names assigned by Team::new, with the caller
        // in slot zero. Threads can briefly inherit the executable name.
        tasks.fill(0);
        tasks[0] = pid;
        let mut count = 0;
        for entry in std::fs::read_dir("/proc/self/task")? {
            let entry = entry?;
            let tid: u32 = entry.file_name().to_string_lossy().parse()?;
            count += 1;
            if tid == pid {
                continue;
            }
            let Ok(name) = std::fs::read_to_string(entry.path().join("comm")) else {
                continue;
            };
            if let Some(index) = name
                .trim_end()
                .strip_prefix("rusty-md-")
                .and_then(|id| id.parse::<usize>().ok())
                .filter(|&i| i > 0 && i < tasks.len())
            {
                tasks[index] = tid;
            }
        }
        if count == ids.len() && !tasks.contains(&0) {
            break;
        }
        if start.elapsed() >= std::time::Duration::from_secs(1) {
            return Err(format!(
                "cannot identify workers for PID {pid}, found {count} tasks {tasks:?}"
            )
            .into());
        }
        std::thread::yield_now();
    }
    for (tid, cpu) in tasks.into_iter().zip(ids) {
        set_affinity(tid, &cpu.to_string())?;
    }
    Ok(())
}

fn set_affinity(tid: u32, list: &str) -> Result<()> {
    let result = std::process::Command::new("taskset")
        .args(["-cp", list, &tid.to_string()])
        .output()?;
    if !result.status.success() {
        return Err(String::from_utf8_lossy(&result.stderr).into_owned().into());
    }
    Ok(())
}

// Optional rendezvous with the independent Linux counter reader. Both
// handshakes are outside the timed interval, while team TIDs are live.
fn counter_gate(label: &str) -> Result<()> {
    use std::io::Read;
    eprintln!("rmd-counter {label}");
    let mut go = [0u8];
    std::io::stdin().read_exact(&mut go)?;
    if go != [1] {
        return Err("invalid counter handshake".into());
    }
    Ok(())
}
