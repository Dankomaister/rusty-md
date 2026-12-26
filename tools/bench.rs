//! Repeated end-to-end fixed-length trajectories with identical initial
//! conditions. An external driver may constrain affinity for the full team.
#[cfg(feature = "profile-workers")]
mod bench_trace;
use rusty_md::{
    Backend, Cell, Ensemble, KB, MASS_VELOCITY_TO_EV, Nep4, Potential, Sampling, Settings,
    Simulation, System,
};
use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

const USAGE:&str="Usage: rmd-bench LAW:NAME BACKEND WORKERS STEPS [REPEATS=5] [WARMUP=20] [ENSEMBLE=nve] [SKIN=0.6] [OUTPUT=100] [TILE=1x1x1] [PAIR]
  LAW:NAME    lj:orthorhombic/Ar_500 | morse:triclinic/Ar_108 | nep:FeC_set_5 | extra:GaAs | gas:3000
  BACKEND     portable | avx512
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
Optional RMD_CPUS=0,1,2,... pins one Linux thread per CPU before warmup.
Optional RMD_INITIAL_XYZ=path creates a new file with the exact starting state.
RMD_TRACE=path with --features profile-workers times assignments and rebuild phases.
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
        _ => return Err(USAGE.into()),
    };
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
    let options = Settings {
        dt: 1.,
        skin,
        workers,
        ensemble,
        backend,
        sampling,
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
        )?
        .replicate(reps)?;
        let speed = (3. * KB * initial_t / (gas.masses[0] * MASS_VELOCITY_TO_EV)).sqrt();
        gas.velocities.fill([speed, 0., 0.]);
        gas
    } else {
        let mut system = System::read_xyz(file)?.replicate(reps)?;
        system.thermalize(initial_t, 4815)?;
        system
    };
    if let Some(path) = std::env::var_os("RMD_INITIAL_XYZ") {
        use std::io::{BufWriter, Write};
        let mut output = BufWriter::new(std::fs::File::create_new(path)?);
        system.write_xyz(&mut output)?;
        output.flush()?;
    }
    let gated = std::env::var_os("RMD_COUNTER_GATE").is_some();
    let atoms = system.positions.len();
    let mut times = Vec::new();
    let cpus = std::env::var("RMD_CPUS").ok();
    let ids = cpus
        .as_deref()
        .map(|list| parse_cpus(list, workers))
        .transpose()?;
    println!(
        "case,tile,atoms,backend,workers,active,ensemble,skin,output,warmup,steps,rep,us_step,us_day,rebuilds,entries,final_kinetic,pair"
    );
    #[cfg(feature = "profile-workers")]
    let mut trace = bench_trace::Trace::from_env(steps, workers.min(atoms))?;
    for rep in 1..=repeats {
        // Each repeat should create its workers with the same broad
        // affinity. The previous repeat pinned the caller to one core.
        if let Some(list) = &cpus {
            set_affinity(std::process::id(), list)?;
        }
        let mut sim = Simulation::new(system.clone(), potential.clone(), options)?;
        if let Some(ids) = &ids {
            pin(ids)?;
        }
        sim.advance(warmup)?;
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
            sim.run(steps, |frame| {
                black_box(frame.sample);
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
        {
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
        let k = black_box(sim.system().kinetic_energy());
        assert_eq!(stats.force_evaluations - before.force_evaluations, steps);
        assert!(k.is_finite());
        println!(
            "{case},{tile},{atoms},{backend:?},{workers},{},{control},{skin},{output},{warmup},{steps},{rep},{t:.6},{:.8},{},{},{k:.12},{pair}",
            stats.active_workers,
            86.4 / t,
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
        86.4 / med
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
