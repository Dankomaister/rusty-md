//! Shared by standalone reference drivers. A required GPU list always fails
//! on an unavailable device, even when both CPU implementations are present.
#![allow(dead_code)]
use rusty_md::Backend;

#[path = "../tests/common/hardware.rs"]
mod hardware;
#[allow(unused_imports)]
pub use hardware::{backends, required_cuda, workers_for as workers};

/// Shared inputs, including optional seeding, are passed directly to the
/// selected backend. Only validation code reads back the resulting frame.
pub fn start(
    system: rusty_md::System,
    potential: impl Into<rusty_md::Potential>,
    settings: rusty_md::Settings,
    repeats: Option<[usize; 3]>,
    thermal: Option<(f64, u64)>,
) -> rusty_md::Result<rusty_md::Simulation> {
    rusty_md::SimulationSpec {
        system,
        potential: potential.into(),
        dt: settings.dt,
        skin: settings.skin,
        ensemble: settings.ensemble,
    }
    .start_with(
        settings.backend,
        workers(settings.backend, settings.workers),
        settings.sampling,
        rusty_md::Initialization { repeats, thermal },
    )
}
