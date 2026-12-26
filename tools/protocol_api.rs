//! Bare controls for the CLI timings. Compile from this source against each release rlib.
use rusty_md::{Backend, Ensemble, Nep4, Sampling, Settings, Simulation, System};
use std::time::Instant;

fn main() -> rusty_md::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [backend, workers, xyz, model, dt, thermostat, steps] = &args[..] else {
        panic!("expected portable|avx512 WORKERS XYZ MODEL DT nhc|svr STEPS")
    };
    let backend = match backend.as_str() {
        "portable" => Backend::Portable,
        "avx512" => Backend::Avx512,
        _ => panic!("expected portable or avx512"),
    };
    let temperature = 300.;
    let tau = 100.;
    let ensemble = match thermostat.as_str() {
        "svr" => Ensemble::Svr {
            temperature,
            tau,
            seed: 507,
        },
        "nhc" => Ensemble::NoseHoover { temperature, tau },
        _ => panic!("expected nhc or svr"),
    };
    let steps = steps.parse().unwrap();
    let mut system = System::read_xyz(xyz)?;
    system.thermalize(temperature, 4815)?;
    let mut md = Simulation::new(
        system,
        Nep4::read(model)?,
        Settings {
            backend,
            workers: workers.parse().unwrap(),
            dt: dt.parse().unwrap(),
            ensemble,
            sampling: Sampling::Energy(steps),
            ..Settings::default()
        },
    )?;
    let start = Instant::now();
    md.advance(steps)?;
    let seconds = start.elapsed().as_secs_f64();
    let s = md.sample().unwrap();
    println!(
        "{} {} {} {} {} {} {}",
        s.step,
        md.system().ids.len(),
        s.total_energy().unwrap(),
        s.temperature,
        md.system().ids.last().unwrap(),
        md.system().positions[0][0],
        md.system().velocities[0][2]
    );
    println!("{seconds}");
    Ok(())
}
