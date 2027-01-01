mod spec;
pub(crate) use spec::Need;
pub use spec::{Initialization, SimulationSpec};
mod edit;
mod temperature;
use crate::analysis::Histogram;
use crate::spatial::{Revision, SpatialState};
use crate::system::IdSource;
use crate::team::Team;
pub(crate) use edit::Decision;
pub use edit::{Atom, Edit, TrialCondition};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use temperature::Target;
pub use temperature::TargetInputs;
#[cfg(test)]
mod reversal;
#[cfg(target_arch = "x86_64")]
mod vector;
use crate::force::{Evaluator, Kernel, Output};
use crate::geometry::{add, dot, mul, sub};
use crate::pair::{Lj, Morse, Pair};
use crate::thermostat::{Control, Controller};
use crate::{
    Ensemble, Error, KB, MASS_VELOCITY_TO_EV, Result, System, Tensor, Vec3, invalid, positive,
};

/// Execution backend. The portable backend imposes no extra ISA requirements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    /// Portable Rust with no additional instruction set requirements.
    #[default]
    Portable,
    /// x86-64 with AVX-512 F, DQ and VL, AVX2, FMA, POPCNT and OS support.
    /// Unavailable platforms reject setup.
    Avx512,
    /// One NVIDIA GPU or a peer-connected set advancing one trajectory.
    Cuda(crate::CudaDevices),
}

/// The capability chosen for a trajectory, also carried into observation
/// and edit boundaries. Never probe the host again while running a protocol.
#[derive(Clone, Copy)]
pub(crate) enum Cpu {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Wide(crate::avx512::Avx512),
}

impl Cpu {
    pub(crate) fn new(backend: Backend) -> Result<Self> {
        match backend {
            Backend::Portable => Ok(Self::Portable),
            Backend::Cuda(_) => {
                backend.require_available()?;
                invalid("a CPU program cannot execute a CUDA selection")
            }
            #[cfg(target_arch = "x86_64")]
            Backend::Avx512 => crate::avx512::Avx512::detect()
                .map(Self::Wide)
                .ok_or_else(|| Error("AVX-512 unavailable on this CPU or OS".into())),
            #[cfg(not(target_arch = "x86_64"))]
            Backend::Avx512 => invalid("AVX-512 requires x86-64"),
        }
    }

    pub(crate) fn backend(self) -> Backend {
        match self {
            Self::Portable => Backend::Portable,
            #[cfg(target_arch = "x86_64")]
            Self::Wide(_) => Backend::Avx512,
        }
    }
}

/// Interaction model. Each pair law applies one parameter set to all pairs.
/// Both laws are truncated without shifting or tail corrections.
#[derive(Clone, Debug)]
pub enum Potential {
    /// A one-hidden-layer NEP4 model, optionally with universal ZBL.
    Nep4(crate::Nep4),
    /// 4 ε [(σ/r)¹² − (σ/r)⁶].
    LennardJones {
        /// Nonnegative well depth in eV.
        epsilon: f64,
        /// Positive zero-crossing distance in Å.
        sigma: f64,
        /// Positive truncation radius in Å, excluded from the interaction.
        cutoff: f64,
    },
    /// D [exp(−2α(r−r₀)) − 2 exp(−α(r−r₀))].
    Morse {
        /// Nonnegative well depth D in eV.
        depth: f64,
        /// Positive inverse length α in Å⁻¹.
        alpha: f64,
        /// Positive equilibrium separation r₀ in Å.
        equilibrium: f64,
        /// Positive truncation radius in Å, excluded from the interaction.
        cutoff: f64,
    },
}

impl From<crate::Nep4> for Potential {
    fn from(model: crate::Nep4) -> Self {
        Self::Nep4(model)
    }
}

/// Output at step 0 and positive absolute multiples of the given interval.
/// The initial sample is available via [Simulation::sample], and is never
/// sent to a run callback. Intermediate timesteps skip optional reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampling {
    /// Forces only, plus reductions required for thermostatting.
    None,
    /// Kinetic energy and temperature.
    Kinetic(u64),
    /// Kinetic quantities and potential energy.
    Energy(u64),
    /// Energy quantities and the total configurational virial.
    Full(u64),
}

/// Initial choices for one simulation. The default uses one portable worker,
/// NVE at 1 fs, a 0.6 Å skin and full output every step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Timestep in fs.
    pub dt: f64,
    /// Neighbor buffer in Å. Zero is allowed.
    pub skin: f64,
    /// Team size including the caller. A phase may use a subset.
    pub workers: usize,
    /// Execution backend. Use one host worker for CUDA.
    pub backend: Backend,
    /// Temperature control.
    pub ensemble: Ensemble,
    /// Absolute observation schedule.
    pub sampling: Sampling,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            dt: 1.,
            skin: 0.6,
            workers: 1,
            backend: Backend::Portable,
            ensemble: Ensemble::Nve,
            sampling: Sampling::Full(1),
        }
    }
}

/// Quantities at one completed step, after thermostat scaling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// Number of completed steps since setup.
    pub step: u64,
    /// Time in fs.
    pub time: f64,
    /// Total kinetic energy in eV.
    pub kinetic: f64,
    /// Temperature in K using 3N degrees of freedom.
    pub temperature: f64,
    /// Applied thermostat target in K, distinct from the measured
    /// temperature. None in NVE.
    pub target_temperature: Option<f64>,
    /// Total potential energy in eV when requested.
    pub potential: Option<f64>,
    /// Configurational virial in eV, `W[a,b] = −∂U/∂ε[b,a]`.
    pub virial: Option<Tensor>,
    /// Additional extended Hamiltonian terms (eV) for the Nosé–Hoover chain.
    pub bath_energy: Option<f64>,
}
impl Sample {
    fn level(&self) -> Need {
        if self.virial.is_some() {
            Need::Full
        } else if self.potential.is_some() {
            Need::Energy
        } else {
            Need::Kinetic
        }
    }

    /// Physical kinetic plus potential energy, excluding any thermostat.
    pub fn total_energy(&self) -> Option<f64> {
        self.potential.map(|u| u + self.kinetic)
    }
}

/// Read-only snapshot borrowed for the duration of a sampling callback.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    /// Quantities requested by the sampling schedule.
    pub sample: Sample,
    /// Unwrapped state at the same instant, in the original atom order.
    pub system: &'a System,
    /// Forces in eV/Å, in the original atom order.
    pub forces: &'a [Vec3],
}

/// Cumulative work counters including the initial evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Statistics {
    /// CPU timings from `profile-workers` or `profile`. Zero on CUDA.
    #[cfg(feature = "profile-workers")]
    pub profile: crate::Profile,
    /// Accepted particle insertions and deletions.
    pub particle_edits: u64,
    /// Initial force plus one per completed step and accepted particle edit.
    pub force_evaluations: u64,
    /// Force calls that also accumulated potential energy.
    pub energy_evaluations: u64,
    /// Force calls that also accumulated the configurational virial.
    pub virial_evaluations: u64,
    /// List builds, including the initial build during setup.
    pub neighbor_builds: u64,
    /// Number of entries in the latest list (half or full).
    pub buffered_entries: usize,
    /// Workers assigned to the force phase at the last build.
    pub active_workers: usize,
}

struct State {
    cpu: Cpu,
    trajectory: u64,
    results: u64,
    system: System,
    options: Settings,
    stats: Statistics,
    step: u64,
    output: Output,
    kinetic: f64,
    sample: Option<Sample>,
    half_kick: Vec<f64>,
}

// A single command can read membership without ever taking a sample.
// Cache the isolated force evaluation only for the life of that command.
pub(crate) struct Subset<'a> {
    mask: Option<std::sync::Arc<Vec<u8>>>,
    pub count: usize,
    pub group: &'a crate::spatial::Group,
    need: Need,
    sample: std::cell::Cell<Option<Sample>>,
}

impl Subset<'_> {
    pub fn mask(&self) -> &[u8] {
        self.mask
            .as_ref()
            .expect("host mask requested for a device selection")
    }
}

pub(crate) type Callback<'a> = dyn FnMut(Frame<'_>) + 'a;
// A spatial query may run at a public observation boundary, or while
// a prepared feedback program owns the evaluator. Both borrow the same
// persistent team, and only for the duration of a parallel query.
#[derive(Clone, Copy)]
pub(crate) enum Workers<'a> {
    Boundary(&'a Simulation),
    Feedback(&'a RefCell<Team>),
}

impl Workers<'_> {
    pub fn with<R>(self, f: impl FnOnce(&mut Team) -> R) -> R {
        match self {
            Self::Boundary(md) => f(&mut md.host().program.borrow().team().borrow_mut()),
            Self::Feedback(team) => f(&mut team.borrow_mut()),
        }
    }
}

trait Program: Send {
    fn team(&self) -> &RefCell<Team>;
    fn rdf(
        &self,
        state: SpatialState<'_>,
        histogram: &mut Histogram,
        mask: Option<&[u8]>,
    ) -> Result<()>;
    fn subsystem(&mut self, system: &System, need: Need) -> Result<Output>;
    fn switch(&mut self, s: &mut State, ensemble: Ensemble) -> Result<()>;
    fn edit(
        &mut self,
        candidate: &mut State,
        need: Need,
        decide: Option<Decision<'_>>,
    ) -> Result<bool>;
    #[cfg(test)]
    fn reverse_chain(&mut self) -> [[f64; 4]; 2];
    #[cfg(feature = "profile-workers")]
    fn worker_profiles(&self) -> &[crate::WorkerProfile];
    #[cfg(feature = "profile-workers")]
    fn last_wrapping_time(&self) -> std::time::Duration;
    fn run(
        &mut self,
        state: &mut State,
        target: u64,
        sampling: Sampling,
        observe: &mut Callback<'_>,
        temperature: Option<&Target>,
    ) -> Result<()>;
}

/// A prepared, stateful trajectory. Reuse it for consecutive run segments.
/// The worker team ends when the simulation is dropped.
pub struct Simulation {
    execution: Execution,
    failed: bool,
}

enum Execution {
    Host(Box<Host>),
    #[cfg(feature = "cuda")]
    Cuda(Box<crate::cuda::Resident>),
}

struct Host {
    state: State,
    // An isolated-group energy measurement borrows the regular trial
    // buffers through an immutable boundary. MD always has exclusive access.
    program: RefCell<Box<dyn Program>>,
    #[cfg(feature = "profile-workers")]
    profiles: Vec<crate::WorkerProfile>,
    temperature: Option<Target>,
    ids: IdSource,
    candidate: Option<Box<State>>,
}

impl Simulation {
    fn host(&self) -> &Host {
        match &self.execution {
            Execution::Host(h) => h,
            #[cfg(feature = "cuda")]
            Execution::Cuda(_) => unreachable!("CPU-only operation in a CUDA program"),
        }
    }

    fn host_mut(&mut self) -> &mut Host {
        match &mut self.execution {
            Execution::Host(h) => h,
            #[cfg(feature = "cuda")]
            Execution::Cuda(_) => unreachable!("CPU-only operation in a CUDA program"),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn gpu(&self) -> Option<&crate::cuda::Resident> {
        match &self.execution {
            Execution::Host(_) => None,
            Execution::Cuda(g) => Some(g),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn gpu_mut(&mut self) -> Option<&mut crate::cuda::Resident> {
        match &mut self.execution {
            Execution::Host(_) => None,
            Execution::Cuda(g) => Some(g),
        }
    }

    pub(crate) fn options(&self) -> Settings {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return g.options;
        }
        self.host().state.options
    }

    /// Validate inputs, select the specialized program, build the list and
    /// compute the initial force exactly once.
    pub fn new(system: System, potential: impl Into<Potential>, options: Settings) -> Result<Self> {
        SimulationSpec {
            system,
            potential: potential.into(),
            dt: options.dt,
            skin: options.skin,
            ensemble: options.ensemble,
        }
        .start(options.backend, options.workers, options.sampling)
    }

    fn build(
        mut system: System,
        potential: Potential,
        options: Settings,
        initial: Initialization,
    ) -> Result<Self> {
        if options.workers == 0 || options.workers > crate::team::MAX_WORKERS {
            return invalid("workers must be in 1..=1024");
        }
        if matches!(
            options.sampling,
            Sampling::Energy(0) | Sampling::Full(0) | Sampling::Kinetic(0)
        ) {
            return invalid("sampling interval must be nonzero");
        }
        #[cfg(feature = "cuda")]
        if let Backend::Cuda(devices) = options.backend {
            let device = crate::cuda::Resident::new(system, potential, options, devices, initial)?;
            return Ok(Self {
                execution: Execution::Cuda(Box::new(device)),
                failed: false,
            });
        }
        let cpu = Cpu::new(options.backend)?;
        initial.prepare(&mut system)?;
        let mut state = State::new(system, options, cpu);
        state.prepare()?;
        macro_rules! pair_program {
            ($law:expr) => {{
                let law = $law;
                #[cfg(target_arch = "x86_64")]
                if let Cpu::Wide(cpu) = cpu {
                    compile(&mut state, crate::pair_avx512::Wide(law, cpu))
                } else {
                    compile(&mut state, Pair(law))
                }
                #[cfg(not(target_arch = "x86_64"))]
                compile(&mut state, Pair(law))
            }};
        }
        let program = match potential {
            Potential::Nep4(model) => {
                let compiled = crate::nep::Prepared::new(&model, &state.system)?;
                #[cfg(target_arch = "x86_64")]
                if let Cpu::Wide(cpu) = cpu {
                    compile(&mut state, crate::nep::Wide::new(compiled, cpu))
                } else {
                    compile(&mut state, compiled.portable())
                }
                #[cfg(not(target_arch = "x86_64"))]
                compile(&mut state, compiled.portable())
            }
            Potential::LennardJones {
                epsilon,
                sigma,
                cutoff,
            } => pair_program!(Lj::new(epsilon, sigma, cutoff)?),
            Potential::Morse {
                depth,
                alpha,
                equilibrium,
                cutoff,
            } => pair_program!(Morse::new(depth, alpha, equilibrium, cutoff)?),
        }?;
        if !state.output.force.iter().flatten().all(|f| f.is_finite()) {
            return invalid("non-finite initial force; check for overlapping atoms");
        }
        Ok(Self {
            execution: Execution::Host(Box::new(Host {
                ids: IdSource::new(&state.system.ids),
                candidate: None,
                temperature: None,
                state,
                #[cfg(feature = "profile-workers")]
                profiles: program.worker_profiles().to_vec(),
                program: RefCell::new(program),
            })),
            failed: false,
        })
    }

    // A numerical error may occur after an in-place drift. Only completed
    // states may be used for measurements or additional physical work.
    pub(crate) fn require_valid(&self) -> Result<()> {
        if self.failed {
            return invalid("simulation stopped after a numerical error");
        }
        Ok(())
    }

    /// Select the ensemble for subsequent steps. No time passes and the
    /// physical state, cached forces, list history and schedules are retained.
    /// The chain starts at rest on entry or a change of coupling time. With
    /// unchanged coupling time an NHC target change preserves all four links.
    /// SVR draws are keyed by seed and absolute step, including on re-entry.
    /// This also cancels any previous ramp or temperature function.
    pub fn set_ensemble(&mut self, ensemble: Ensemble) -> Result<()> {
        self.require_valid()?;
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu_mut() {
            return g.switch(ensemble);
        }
        if ensemble != self.options().ensemble {
            let h = self.host_mut();
            h.program.get_mut().switch(&mut h.state, ensemble)?;
            // A live Rust resolver can read the sample's bath energy even
            // when switching thermostats leaves the target unchanged.
            self.published();
        }
        self.host_mut().temperature = None;
        Ok(())
    }

    /// Advance exactly `steps`, invoking the callback at scheduled absolute
    /// steps. A numerical failure invalidates further runs of this trajectory.
    pub fn run(&mut self, steps: u64, mut observe: impl FnMut(Frame<'_>)) -> Result<()> {
        self.execute_segment(steps, None, Some(&mut observe))
    }

    /// Deliver only scheduled scalar and tensor observations. On CUDA this
    /// leaves the system and force arrays resident even on callback steps.
    /// CUDA can queue a block of these observations. If the callback
    /// unwinds, the CUDA trajectory cannot be resumed.
    pub fn run_samples(&mut self, steps: u64, mut observe: impl FnMut(Sample)) -> Result<()> {
        #[cfg(feature = "cuda")]
        if self.gpu().is_some() {
            let target = self.checked_target(steps)?;
            // The device can already be past the callback, including
            // at a later failure. Never resume after an unwind here.
            self.failed = true;
            let result = self.gpu_mut().unwrap().run_samples(target, observe);
            self.failed = result.is_err();
            return result;
        }
        self.run(steps, |frame| observe(frame.sample))
    }

    /// Request total kinetic energy at the current step, independently of
    /// the output schedule. The reduction runs on the selected backend.
    pub fn kinetic_energy(&self) -> Result<f64> {
        self.require_valid()?;
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return g.kinetic();
        }
        Ok(self.system().kinetic_energy())
    }

    pub(crate) fn segment(&mut self, steps: u64, end: Option<Need>) -> Result<()> {
        self.execute_segment(steps, end, None)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn sampled_segment(
        &mut self,
        target: u64,
        need: Need,
        queue: &mut crate::cuda::Queue,
    ) -> Result<()> {
        self.require_valid()?;
        if !(target as f64 * self.options().dt).is_finite() {
            return invalid("trajectory time is not representable");
        }
        let result = self.gpu_mut().unwrap().advance_samples(target, need, queue);
        self.failed = result.is_err();
        result
    }

    fn checked_target(&self, steps: u64) -> Result<u64> {
        self.require_valid()?;
        let target = self
            .step()
            .checked_add(steps)
            .filter(|&t| t < u64::MAX)
            .ok_or_else(|| Error("step counter overflow".into()))?;
        if !(target as f64 * self.options().dt).is_finite() {
            return invalid("trajectory time is not representable");
        }
        Ok(target)
    }

    fn execute_segment(
        &mut self,
        steps: u64,
        end: Option<Need>,
        observe: Option<&mut Callback<'_>>,
    ) -> Result<()> {
        let target = self.checked_target(steps)?;
        // Protocol boundaries request a single observation. Its absolute
        // step is also an interval with no intervening multiples.
        let sampling = match end {
            None => self.options().sampling,
            Some(Need::Forces) => Sampling::None,
            Some(Need::Kinetic) => Sampling::Kinetic(target),
            Some(Need::Energy) => Sampling::Energy(target),
            Some(Need::Full) => Sampling::Full(target),
        };
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu_mut() {
            let result = g.run(target, sampling, observe);
            self.failed = result.is_err();
            return result;
        }
        let h = self.host_mut();
        let result = h.program.get_mut().run(
            &mut h.state,
            target,
            sampling,
            observe.unwrap_or(&mut |_| {}),
            h.temperature.as_ref(),
        );
        #[cfg(feature = "profile-workers")]
        self.update_profiles();
        self.failed = result.is_err();
        if self.failed {
            self.host_mut().state.sample = None;
        }
        result
    }
    /// Run without a callback. The configured sampling schedule is preserved.
    pub fn advance(&mut self, steps: u64) -> Result<()> {
        self.execute_segment(steps, None, None)
    }
    /// Completed steps since setup.
    pub fn step(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return g.step;
        }
        self.host().state.step
    }
    /// Elapsed physical time in fs.
    pub fn time(&self) -> f64 {
        self.step() as f64 * self.options().dt
    }
    /// Borrow the completed state for resolving geometry and groups. No
    /// observations or geometry are evaluated until explicitly requested.
    pub fn spatial(&self) -> Result<SpatialState<'_>> {
        self.require_valid()?;
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return Ok(SpatialState {
                source: crate::spatial::Source::Device(g),
                workers: Workers::Boundary(self),
                step: g.step,
                dt: g.options.dt,
                skin: g.options.skin,
                sample: None,
                target: None,
                builds: 0,
                evaluations: 0,
                revision: Revision {
                    trajectory: g.trajectory,
                    edits: g.edits,
                    step: g.step,
                    results: g.results,
                    observed: g.observed,
                    target: 0,
                },
            });
        }
        let state = &self.host().state;
        Ok(state.spatial(state.sample, Workers::Boundary(self)))
    }

    pub(crate) fn cpu(&self) -> Cpu {
        self.host().state.cpu
    }

    // Displacement origins follow IDs across edits. Reading this key does
    // not require constructing a spatial view or a thermodynamic sample.
    pub(crate) fn population_revision(&self) -> (u64, u64) {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return (g.trajectory, g.edits);
        }
        let s = &self.host().state;
        (s.trajectory, s.stats.particle_edits)
    }

    // A change in observables can drive a live region even at unchanged
    // step and population. No cache invalidation loop or work in Verlet.
    pub(crate) fn published(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu_mut() {
            g.results += 1;
            return;
        }
        self.host_mut().state.results += 1;
    }

    /// Current unwrapped system. After a numerical failure these arrays
    /// are available for diagnosis only and may contain a partial step.
    pub fn system(&self) -> &System {
        self.try_system().expect("reading the current system")
    }
    /// Request the full system explicitly, returning any device error.
    pub fn try_system(&self) -> Result<&System> {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return g.system();
        }
        Ok(&self.host().state.system)
    }
    /// Current forces in eV/Å.
    pub fn forces(&self) -> &[Vec3] {
        self.try_forces().expect("reading current forces")
    }
    /// Request current Cartesian forces, returning any device error.
    pub fn try_forces(&self) -> Result<&[Vec3]> {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return g.forces();
        }
        Ok(&self.host().state.output.force)
    }
    /// Sample at the current step, or None between scheduled outputs.
    pub fn sample(&self) -> Option<Sample> {
        self.try_sample().expect("reading the current observation")
    }
    /// Read just the scheduled observation without fetching atom arrays.
    pub fn try_sample(&self) -> Result<Option<Sample>> {
        if self.failed {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return g.sample();
        }
        Ok(self.host().state.sample)
    }
    pub(crate) fn rdf(&self, histogram: &mut Histogram, mask: Option<&[u8]>) -> Result<()> {
        self.host()
            .program
            .borrow()
            .rdf(self.spatial()?, histogram, mask)
    }

    /// Thermodynamic observables of the selected atoms in isolation in
    /// the original cell. Includes interactions only among selected atoms,
    /// using the same fitted model, worker team and trial buffers.
    pub fn group_sample(&self, group: &crate::spatial::Group) -> Result<Sample> {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            self.require_valid()?;
            return g.isolated(group, Need::Full);
        }
        self.subset_sample(&self.subset(group, Need::Full)?)
    }

    /// Maximum force magnitude at this boundary, in eV/Å.
    pub fn max_force(&self) -> Result<f64> {
        self.require_valid()?;
        let checked = |peak: f64| {
            if peak.is_finite() {
                Ok(peak)
            } else {
                invalid("maximum force magnitude is not representable")
            }
        };
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return checked(g.max_force()?);
        }
        checked(self.cpu().max_force(self.forces(), None))
    }

    /// Write one extended XYZ frame of the matching rows, including the
    /// current clock and stable IDs. An empty group writes a zero-row frame.
    pub fn write_group_xyz(
        &self,
        group: &crate::spatial::Group,
        out: impl std::io::Write,
    ) -> Result<()> {
        self.require_valid()?;
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return g
                .selected_system(group)?
                .write_frame(|| Ok(out), Some((self.step(), self.time())), None)
                .map(drop);
        }
        let mask = group.mask(self.spatial()?)?;
        self.system()
            .write_frame(|| Ok(out), Some((self.step(), self.time())), Some(&mask))
            .map(drop)
    }

    pub(crate) fn subset<'a>(
        &self,
        group: &'a crate::spatial::Group,
        need: Need,
    ) -> Result<Subset<'a>> {
        let view = self.spatial()?;
        #[cfg(feature = "cuda")]
        let mask = if self.gpu().is_some() {
            None
        } else {
            Some(group.mask(view)?)
        };
        #[cfg(not(feature = "cuda"))]
        let mask = Some(group.mask(view)?);
        Ok(Subset {
            mask,
            count: group.count(view)?,
            group,
            need,
            sample: std::cell::Cell::new(None),
        })
    }

    pub(crate) fn subset_sample(&self, scope: &Subset<'_>) -> Result<Sample> {
        if let Some(sample) = scope.sample.get() {
            return Ok(sample);
        }
        let (n, need) = (scope.count, scope.need);
        if n == 0 {
            return invalid("thermodynamic sample of an empty group");
        }
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            let sample = g.isolated(scope.group, need)?;
            scope.sample.set(Some(sample));
            return Ok(sample);
        }
        let mask = scope.mask();
        let kinetic = scope.group.kinetic(self.spatial()?)?;
        let mut sample = Sample {
            step: self.step(),
            time: self.time(),
            kinetic,
            temperature: kinetic / (1.5 * KB * n as f64),
            target_temperature: self.target_temperature(),
            potential: None,
            virial: None,
            bath_energy: None,
        };
        if need >= Need::Energy {
            if let Some(full) = self.sample().filter(|x| {
                n == mask.len()
                    && x.potential.is_some()
                    && (need < Need::Full || x.virial.is_some())
            }) {
                sample.potential = full.potential;
                sample.virial = full.virial;
            } else {
                // Only isolated interactions require a compact system.
                // Ordinary scalar, kinetic and XYZ reads use the mask.
                let system = self.system().selected(mask, n);
                let result = self.host().program.borrow_mut().subsystem(&system, need)?;
                sample.potential = Some(result.energy);
                sample.virial = (need == Need::Full).then_some(result.virial);
            }
        }
        scope.sample.set(Some(sample));
        Ok(sample)
    }

    /// Work counters covering all segments.
    pub fn statistics(&self) -> Statistics {
        self.try_statistics().expect("reading the work counters")
    }
    /// Request only the work counters, returning any device error.
    pub fn try_statistics(&self) -> Result<Statistics> {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return g.stats();
        }
        Ok(self.host().state.stats)
    }
    /// Force work by active CPU worker for the most recent evaluation.
    /// Empty for CUDA. Use GPU activity records to time device work.
    #[cfg(feature = "profile-workers")]
    pub fn worker_profiles(&self) -> &[crate::WorkerProfile] {
        #[cfg(feature = "cuda")]
        if self.gpu().is_some() {
            return &[];
        }
        &self.host().profiles
    }
    /// Time spent wrapping atoms and assigning home bins when building the
    /// current MD neighbor list. Included in [`crate::Profile::binning`].
    /// Zero for a direct Cartesian build or CUDA. Unchanged on list reuse.
    #[cfg(feature = "profile-workers")]
    pub fn last_wrapping_time(&self) -> std::time::Duration {
        #[cfg(feature = "cuda")]
        if self.gpu().is_some() {
            return std::time::Duration::ZERO;
        }
        self.host().program.borrow().last_wrapping_time()
    }
    #[cfg(feature = "profile-workers")]
    fn update_profiles(&mut self) {
        let host = self.host_mut();
        host.profiles.clear();
        host.profiles
            .extend_from_slice(host.program.get_mut().worker_profiles());
    }
    /// Effective run settings. Use [Self::try_settings] to handle a
    /// device error when reading a driven temperature.
    pub fn settings(&self) -> Settings {
        self.try_settings()
            .expect("reading the current thermostat target")
    }
    /// Request the effective settings. For a CUDA temperature program
    /// this reads just the target if it is not already cached.
    pub fn try_settings(&self) -> Result<Settings> {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return g.current_options();
        }
        Ok(self.options())
    }
}

fn compile<K: Kernel>(s: &mut State, kernel: K) -> Result<Box<dyn Program>> {
    let n = s.system.positions.len();
    let mut evaluator = Evaluator::new(kernel, &s.options, n)?;
    evaluator.rebuild(&s.system, &mut s.stats)?;
    let control = Controller::new(s.options.ensemble, s.options.dt, 3 * n, s.kinetic);
    let need = s.options.sampling.at(0);
    evaluator.observe(s, need, control.bath_energy())?;
    Ok(Box::new(Verlet { evaluator, control }))
}

struct Verlet<K: Kernel> {
    evaluator: Evaluator<K>,
    control: Controller,
}

impl<K: Kernel> Evaluator<K> {
    #[inline]
    fn force<const O: u8>(&mut self, s: &mut State, sample: bool) -> Result<()> {
        if self.list.has_contacts() {
            self.list.check_contacts(&s.system.positions)?;
        }
        if sample && O == 3 {
            self.evaluate::<true, true>(&s.system.positions, &mut s.output, &mut s.stats);
        } else if sample && O == 2 {
            self.evaluate::<true, false>(&s.system.positions, &mut s.output, &mut s.stats);
        } else {
            self.evaluate::<false, false>(&s.system.positions, &mut s.output, &mut s.stats);
        }
        Ok(())
    }
}

impl<K: Kernel> Program for Verlet<K> {
    fn team(&self) -> &RefCell<Team> {
        &self.evaluator.team
    }

    fn subsystem(&mut self, system: &System, need: Need) -> Result<Output> {
        let trial = self.evaluator.trial(system)?;
        let e = &mut *trial.evaluator;
        let mut stats = Statistics::default();
        e.rebuild(system, &mut stats)?;
        if e.list.has_contacts() {
            e.list.check_contacts(&system.positions)?;
        }
        let mut out = Output {
            force: vec![[0.; 3]; system.ids.len()],
            ..Output::default()
        };
        if need == Need::Full {
            e.evaluate::<true, true>(&system.positions, &mut out, &mut stats);
        } else {
            e.evaluate::<true, false>(&system.positions, &mut out, &mut stats);
        }
        if !out.energy.is_finite() || !out.virial.iter().flatten().all(|v| v.is_finite()) {
            return invalid("non-finite isolated subgroup observation");
        }
        Ok(out)
    }

    fn rdf(
        &self,
        state: SpatialState<'_>,
        histogram: &mut Histogram,
        mask: Option<&[u8]>,
    ) -> Result<()> {
        let e = &self.evaluator;
        histogram.sample(
            state,
            &mut e.team.borrow_mut(),
            &e.list,
            K::HALF,
            e.kernel.minimum(),
            mask,
        )
    }

    fn switch(&mut self, s: &mut State, ensemble: Ensemble) -> Result<()> {
        // A direct API call can follow an unsampled NVE step. Use exactly
        // the backend reduction a scheduled sample would have performed.
        let kinetic = if s.kinetic.is_nan() {
            s.kick::<K, true, false>(&self.evaluator.kernel)?
        } else {
            s.kinetic
        };
        let dt = s.options.dt;
        let df = 3 * s.system.ids.len();
        ensemble.validate(dt, kinetic, df)?;
        let mut next = self.control;
        match (&mut next, s.options.ensemble, ensemble) {
            (
                Controller::Chain(chain),
                Ensemble::NoseHoover { tau: old, .. },
                Ensemble::NoseHoover { temperature, tau },
            ) if old == tau => {
                chain.update(temperature, tau, dt, df, kinetic);
            }
            _ => next = Controller::new(ensemble, dt, df, kinetic),
        }
        let bath = next.bath_energy();
        if bath.is_some_and(|x| !x.is_finite()) {
            return invalid("non-finite chain energy on ensemble change");
        }
        if let Some(sample) = &mut s.sample {
            sample.bath_energy = bath;
            sample.target_temperature = ensemble.temperature();
        }
        s.kinetic = kinetic;
        s.options.ensemble = ensemble;
        self.control = next;
        Ok(())
    }

    fn edit(
        &mut self,
        candidate: &mut State,
        need: Need,
        decide: Option<Decision<'_>>,
    ) -> Result<bool> {
        self.try_change(candidate, need, decide)
    }
    #[cfg(test)]
    fn reverse_chain(&mut self) -> [[f64; 4]; 2] {
        let Controller::Chain(chain) = &mut self.control else {
            unreachable!()
        };
        chain.reverse_chain()
    }

    #[cfg(feature = "profile-workers")]
    fn worker_profiles(&self) -> &[crate::WorkerProfile] {
        &self.evaluator.workers
    }
    #[cfg(feature = "profile-workers")]
    fn last_wrapping_time(&self) -> std::time::Duration {
        self.evaluator.list.wrapping
    }

    fn run(
        &mut self,
        s: &mut State,
        target: u64,
        sampling: Sampling,
        observe: &mut Callback<'_>,
        temperature: Option<&Target>,
    ) -> Result<()> {
        let e = &mut self.evaluator;
        match (&mut self.control, temperature) {
            (Controller::Nve(t), _) => e.segment(t, s, target, sampling, observe),
            (Controller::Chain(t), None) => e.segment(t, s, target, sampling, observe),
            (Controller::Svr(t), None) => e.segment(t, s, target, sampling, observe),
            (Controller::Chain(t), Some(p)) => e.driven(t, s, target, sampling, observe, p),
            (Controller::Svr(t), Some(p)) => e.driven(t, s, target, sampling, observe, p),
        }
    }
}

impl<K: Kernel> Evaluator<K> {
    fn observe(&mut self, s: &mut State, need: Need, bath: Option<f64>) -> Result<()> {
        match need {
            Need::Full => self.force::<3>(s, true)?,
            Need::Energy => self.force::<2>(s, true)?,
            _ => self.force::<0>(s, false)?,
        }
        s.capture(need, bath)
    }

    fn segment<T: Control>(
        &mut self,
        t: &mut T,
        s: &mut State,
        target: u64,
        sampling: Sampling,
        observe: &mut Callback<'_>,
    ) -> Result<()> {
        match sampling {
            Sampling::None => self.integrate::<T, 0>(t, s, target, 1, observe),
            Sampling::Kinetic(n) => self.integrate::<T, 1>(t, s, target, n, observe),
            Sampling::Energy(n) => self.integrate::<T, 2>(t, s, target, n, observe),
            Sampling::Full(n) => self.integrate::<T, 3>(t, s, target, n, observe),
        }
    }

    fn integrate<T: Control, const O: u8>(
        &mut self,
        control: &mut T,
        s: &mut State,
        target: u64,
        interval: u64,
        observe: &mut Callback<'_>,
    ) -> Result<()> {
        while s.step < target {
            let step = s.step + 1;
            let sample = O != 0 && step.is_multiple_of(interval);
            self.verlet::<T, O>(control, s, step, sample)?;
            if sample {
                let sample = s.record::<O>(control.bath_energy())?;
                s.sample = Some(sample);
                observe(s.frame(sample));
            }
        }
        Ok(())
    }

    #[inline]
    fn verlet<T: Control, const O: u8>(
        &mut self,
        control: &mut T,
        s: &mut State,
        step: u64,
        sample: bool,
    ) -> Result<()> {
        let scale = control.before(s.kinetic);
        if T::BEFORE && !positive(scale) {
            return invalid("invalid initial thermostat scale during integration");
        }
        // Decide the two kicks independently. The drift can take
        // an empty list into contact or leave all sites isolated.
        let rebuild = if self.needs_kick() {
            s.drift::<T, K, true>(self, scale)?
        } else {
            s.drift::<T, K, false>(self, scale)?
        };
        if rebuild {
            self.rebuild(&s.system, &mut s.stats)?;
        } else {
            start_clock!(pack);
            self.list.refresh(&s.system.positions);
            charge!(s.stats.profile.refresh, pack);
        }
        self.force::<O>(s, sample)?;
        let kinetic = match (T::NEEDS_KINETIC || sample, self.needs_kick()) {
            (true, true) => s.kick::<K, true, true>(&self.kernel)?,
            (true, false) => s.kick::<K, true, false>(&self.kernel)?,
            (false, true) => s.kick::<K, false, true>(&self.kernel)?,
            // Drift rejected nonfinite displacements. The velocity
            // stays finite without a second kick.
            (false, false) => 0.,
        };
        if T::NEEDS_KINETIC {
            let scale = control.after(kinetic, step);
            if !scale.is_finite() || scale == 0. {
                return invalid("thermostat produced an invalid velocity scale");
            }
            s.scale(&self.kernel, scale);
            s.kinetic = kinetic * scale * scale;
            if !s.kinetic.is_finite() {
                return invalid("non-finite kinetic energy after thermostat scaling");
            }
        } else {
            // No kinetic reduction was requested on an unsampled NVE step.
            s.kinetic = if sample { kinetic } else { f64::NAN };
        }
        s.step = step;
        s.sample = None;
        Ok(())
    }
}

// A rounded maximum alone cannot distinguish equality from motion
// past the limit. Revisit all potentially tied atoms, including tails.
#[cold]
fn check_displacements(positions: &[Vec3], reference: &[Vec3], skin: f64, lower: f64) -> bool {
    positions.iter().zip(reference).any(|(&p, &start)| {
        if p == start {
            return false;
        }
        let d = sub(p, start);
        dot(d, d) >= lower && crate::exact::exceeds(p, start, skin)
    })
}

pub(crate) fn next_trajectory() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}
impl State {
    fn new(system: System, options: Settings, cpu: Cpu) -> Self {
        Self {
            cpu,
            trajectory: next_trajectory(),
            results: 0,
            system,
            options,
            stats: Statistics::default(),
            step: 0,
            output: Output::default(),
            kinetic: 0.,
            sample: None,
            half_kick: Vec::new(),
        }
    }

    fn prepare(&mut self) -> Result<()> {
        let dt = self.options.dt;
        self.kinetic = SimulationSpec::check_state(&self.system, dt, self.options.skin)?;
        let n = self.system.positions.len();
        self.options.ensemble.validate(dt, self.kinetic, 3 * n)?;
        self.half_kick.clear();
        self.half_kick.extend(
            self.system
                .masses
                .iter()
                .map(|m| (0.5 * dt / MASS_VELOCITY_TO_EV) / m),
        );
        if !self.half_kick.iter().copied().all(positive) {
            return invalid("invalid timestep to mass ratio");
        }
        self.output.force.resize(n, [0.; 3]);
        self.sample = None;
        Ok(())
    }

    fn drift<T: Control, K: Kernel, const FORCE: bool>(
        &mut self,
        evaluator: &Evaluator<K>,
        scale: f64,
    ) -> Result<bool> {
        let reference = &evaluator.list.reference;
        let skin = self.options.skin;
        #[cfg(target_arch = "x86_64")]
        let (completed, mut farthest) = if let Some(token) = evaluator.kernel.avx512() {
            // SAFETY: the selected kernel carries the checked ISA capability.
            unsafe { vector::drift::<T, FORCE>(token, self, reference, scale)? }
        } else {
            (0, 0.0_f64)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (completed, mut farthest) = (0, 0.0_f64);
        // Keep the maximum on the fast path. Like the SIMD drift,
        // report any invalid lane before consulting the displacement.
        let mut invalid_state = false;
        for ((((p, v), &f), &kick), &start) in self.system.positions[completed..]
            .iter_mut()
            .zip(&mut self.system.velocities[completed..])
            .zip(&self.output.force[completed..])
            .zip(&self.half_kick[completed..])
            .zip(&reference[completed..])
        {
            if T::BEFORE {
                *v = mul(*v, scale);
            }
            if FORCE {
                *v = add(*v, mul(f, kick));
            }
            *p = add(*p, mul(*v, self.options.dt));
            let displacement = sub(*p, start);
            let d2 = dot(displacement, displacement);
            invalid_state |= !d2.is_finite();
            if farthest < d2 {
                farthest = d2;
            }
        }
        if invalid_state {
            return invalid("non-finite displacement during integration");
        }
        let limit = (0.5 * skin).powi(2);
        // Each component sees one subtraction, a square and up to two
        // positive additions. With normal results, the resulting norm
        // and the squared limit together have error below 8 eps. Include
        // gradual underflow separately, also for a skin of zero.
        let error = 8. * (f64::EPSILON * limit + f64::from_bits(1));
        if farthest < limit - error {
            Ok(false)
        } else if farthest > limit + error {
            Ok(true)
        } else {
            Ok(check_displacements(
                &self.system.positions,
                reference,
                skin,
                limit - error,
            ))
        }
    }

    fn kick<L: Kernel, const KINETIC: bool, const FORCE: bool>(
        &mut self,
        _kernel: &L,
    ) -> Result<f64> {
        #[cfg(target_arch = "x86_64")]
        let (completed, mut kinetic) = if let Some(token) = _kernel.avx512() {
            // SAFETY: the selected kernel carries the checked ISA capability.
            unsafe { vector::finish::<KINETIC, FORCE>(token, self)? }
        } else {
            (0, 0.)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (completed, mut kinetic) = (0, 0.);
        let mut partial = [0.; 8];
        for (i, (((v, &f), &kick), &mass)) in self.system.velocities[completed..]
            .iter_mut()
            .zip(&self.output.force[completed..])
            .zip(&self.half_kick[completed..])
            .zip(&self.system.masses[completed..])
            .enumerate()
        {
            if FORCE {
                *v = add(*v, mul(f, kick));
            }
            if KINETIC {
                partial[i % 8] += mass * dot(*v, *v);
            } else if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                return invalid("non-finite velocity; check timestep and pair distances");
            }
        }
        if KINETIC {
            kinetic += partial.into_iter().sum::<f64>();
        }
        kinetic *= 0.5 * MASS_VELOCITY_TO_EV;
        if !kinetic.is_finite() {
            return invalid("non-finite kinetic energy");
        }
        Ok(kinetic)
    }

    fn scale<K: Kernel>(&mut self, _kernel: &K, scale: f64) {
        let v = self.system.velocities.as_flattened_mut();
        #[cfg(target_arch = "x86_64")]
        if let Some(token) = _kernel.avx512() {
            // SAFETY: the selected kernel carries the checked ISA capability.
            unsafe {
                vector::scale(token, v, scale);
            }
            return;
        }
        for u in v {
            *u *= scale;
        }
    }

    fn spatial<'a>(&'a self, sample: Option<Sample>, workers: Workers<'a>) -> SpatialState<'a> {
        let target = self.options.ensemble.temperature();
        SpatialState {
            workers,
            source: crate::spatial::Source::Host(&self.system, &self.output.force, self.cpu),
            skin: self.options.skin,
            builds: self.stats.neighbor_builds,
            evaluations: self.stats.force_evaluations,
            dt: self.options.dt,
            step: self.step,
            sample,
            target,
            revision: Revision {
                trajectory: self.trajectory,
                step: self.step,
                edits: self.stats.particle_edits,
                results: self.results,
                observed: sample.as_ref().map_or(Need::Forces, Sample::level),
                target: target.unwrap_or_default().to_bits(),
            },
        }
    }

    fn frame(&self, sample: Sample) -> Frame<'_> {
        Frame {
            sample,
            system: &self.system,
            forces: &self.output.force,
        }
    }

    fn capture(&mut self, need: Need, bath: Option<f64>) -> Result<()> {
        self.sample = match need {
            Need::Forces => None,
            Need::Kinetic => Some(self.record::<1>(bath)?),
            Need::Energy => Some(self.record::<2>(bath)?),
            Need::Full => Some(self.record::<3>(bath)?),
        };
        Ok(())
    }

    fn record<const O: u8>(&self, bath_energy: Option<f64>) -> Result<Sample> {
        let temperature = self.kinetic / (1.5 * KB * self.system.positions.len() as f64);
        if !temperature.is_finite()
            || bath_energy.is_some_and(|x| !x.is_finite())
            || (O >= 2 && !self.output.energy.is_finite())
            || (O == 3 && !self.output.virial.iter().flatten().all(|w| w.is_finite()))
        {
            return invalid("non-finite sample; check timestep and pair distances");
        }
        Ok(Sample {
            step: self.step,
            time: self.step as f64 * self.options.dt,
            kinetic: self.kinetic,
            temperature,
            target_temperature: self.options.ensemble.temperature(),
            potential: (O >= 2).then_some(self.output.energy),
            virial: (O == 3).then_some(self.output.virial),
            bath_energy,
        })
    }
}
