#![deny(missing_docs)]

//! Molecular dynamics for a single periodic trajectory.
//!
//! Units are Å, fs, amu, eV and K. All public Cartesian arrays use x, y, z
//! order. Cell vectors are rows. Positions are unwrapped throughout a run.
//!
//! # Example
//!
//! ```
//! use rusty_md::{Cell, Potential, Sampling, Settings, Simulation, System};
//!
//! # fn main() -> rusty_md::Result<()> {
//! let system = System::new(Cell::orthorhombic([24.; 3])?, ["Ar"; 2],
//!                          vec![[0.; 3], [4., 0., 0.]])?;
//! let law = Potential::LennardJones { epsilon: 0.01032, sigma: 3.405, cutoff: 8.5 };
//! let mut md = Simulation::new(system, law, Settings {
//!     sampling: Sampling::Energy(10),
//!     ..Settings::default()
//! })?;
//! let initial = md.sample().unwrap().total_energy().unwrap();
//! md.advance(7)?;
//! md.run(13, |frame| {
//!     println!("{} fs, ΔE = {} eV", frame.sample.time,
//!              frame.sample.total_energy().unwrap() - initial);
//! })?;
//! assert_eq!(md.statistics().force_evaluations, 21);
//! # Ok(())
//! # }
//! ```
// Timing instructions and counter storage disappear in ordinary builds.
macro_rules! start_clock {
    ($name:ident) => {
        #[cfg(feature = "profile-workers")]
        let $name = std::time::Instant::now();
    };
}
macro_rules! charge {
    ($counter:expr,$name:ident) => {
        #[cfg(feature = "profile-workers")]
        {
            $counter += $name.elapsed();
        }
    };
}

#[cfg(feature = "profile-workers")]
mod profile;
#[cfg(feature = "profile-workers")]
pub use profile::{Profile, WorkerProfile};
mod analysis;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(feature = "cuda")]
mod cuda;
pub use analysis::{Analysis, Measurement, Reading};
mod device;
pub use device::CudaDevices;
mod exact;
mod force;
mod geometry;
mod math;
mod pair;
#[cfg(target_arch = "x86_64")]
mod pair_avx512;
pub mod protocol;
pub use protocol::Protocol;
mod simulation;
pub mod spatial;
pub use simulation::{
    Atom, Backend, Edit, Frame, Initialization, Potential, Sample, Sampling, Settings, Simulation,
    SimulationSpec, Statistics, TargetInputs, TrialCondition,
};
mod neighbors;
mod nep;
pub use nep::{Dimensions, Nep4};
mod random;
mod reductions;
mod system;
mod team;
mod thermostat;
pub use thermostat::Ensemble;

pub use geometry::{Cell, Tensor, Vec3};
pub use system::{AtomId, System, atomic_mass, atomic_number};

/// Boltzmann constant in eV/K.
pub const KB: f64 = 1.380_649e-23 / 1.602_176_634e-19;
/// Multiply amu (Å/fs)² by this factor to obtain eV (2022 CODATA).
pub const MASS_VELOCITY_TO_EV: f64 = 1.660_539_068_92e-27 * 1.0e10 / 1.602_176_634e-19;

/// A setup, input, or numerical error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl std::fmt::Display for Error {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self(error.to_string())
    }
}

/// Result returned by fallible operations.
pub type Result<T> = std::result::Result<T, Error>;

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(Error(message.into()))
}
fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

#[cfg(test)]
#[path = "../tests/common/corpus.rs"]
mod corpus;

#[cfg(test)]
#[path = "../tests/common/hardware.rs"]
#[allow(dead_code)]
mod test_hardware;
