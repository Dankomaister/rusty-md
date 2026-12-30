//! Backend selection for the standalone timing clients. The same source
//! also builds with the fixed CPU release library before the CUDA API.
use rusty_md::{Backend, Potential, Settings, Simulation, System};

pub fn parse(name: &str) -> Backend {
    match name {
        "portable" => Backend::Portable,
        "avx512" => Backend::Avx512,
        #[cfg(feature = "cuda")]
        "cuda" => Backend::cuda(&[0]).expect("device zero"),
        #[cfg(feature = "cuda")]
        s if s.starts_with("cuda:") => Backend::Cuda(s[5..].parse().expect("invalid GPU list")),
        _ => panic!("unavailable backend {name:?}, build CUDA drivers with tools/cuda-driver.sh"),
    }
}

#[allow(dead_code)]
pub fn thermal(
    system: System,
    potential: impl Into<Potential>,
    settings: Settings,
    temperature: f64,
    seed: u64,
) -> rusty_md::Result<Simulation> {
    #[cfg(feature = "cuda")]
    {
        rusty_md::SimulationSpec {
            system,
            potential: potential.into(),
            dt: settings.dt,
            skin: settings.skin,
            ensemble: settings.ensemble,
        }
        .start_with(
            settings.backend,
            settings.workers,
            settings.sampling,
            rusty_md::Initialization {
                repeats: None,
                thermal: Some((temperature, seed)),
            },
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut system = system;
        system.thermalize(temperature, seed)?;
        Simulation::new(system, potential, settings)
    }
}
