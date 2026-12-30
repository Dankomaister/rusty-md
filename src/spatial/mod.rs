//! Geometry, selections and between-step placement in unwrapped coordinates.
//!
//! Two argon atoms straddle a periodic face. Follow their center while
//! keeping the original IDs as the displacement cohort. The new atom
//! joins the dynamic element group immediately.
//!
//! ```
//! use rusty_md::{Analysis, Cell, Measurement, Potential, Settings, Simulation, System};
//! use rusty_md::spatial::{Geometry, Group, Insertion, Region, Selection};
//!
//! # fn main() -> rusty_md::Result<()> {
//! let system = System::new(Cell::orthorhombic([40.; 3])?, ["Ar"; 2],
//!                          vec![[36., 20., 20.], [4., 20., 20.]])?;
//! let law = Potential::LennardJones { epsilon: 0.01032, sigma: 3.405, cutoff: 8.5 };
//! let mut md = Simulation::new(system, law, Settings::default())?;
//! let argon = Group::dynamic(Selection::Element("Ar".into()));
//! let original = argon.capture(md.spatial()?)?;
//! let mut msd = Measurement::for_group(Analysis::Msd, &md, original.clone())?;
//! let source = Geometry::live(move |state| {
//!     let cluster = original.moments(state)?;
//!     Region::sphere(cluster.center, 0.2 * cluster.radius)
//! });
//! let mut request = Insertion::new("Ar", source, 73)?;
//! request.temperature = Some(35.);
//! request.avoid.push((argon.clone(), 3.1));
//! md.advance(5)?;
//! let arrival = md.insert_in(&request, 1)?;
//! assert!((arrival.position[0] - 40.).abs() < 1.);
//! assert_eq!(argon.count(md.spatial()?)?, 3);
//! assert_eq!(msd.sample(&md)?.atoms, 2);
//! # Ok(())
//! # }
//! ```
pub(crate) mod region;
pub use region::Region;
mod group;
mod periodic;
mod placement;
mod search;
#[cfg(target_arch = "x86_64")]
mod wide;
pub use group::{AtomProperty, Comparison, Group, MassMoments, Selection};
pub use placement::{Insertion, Placement};

use crate::{Backend, Result, Sample, System, Vec3, invalid, simulation::Need};
use std::sync::{Arc, Mutex};

/// Read-only inputs for live geometry and selection parameters. Use the
/// supplied view for every dependency of the expression. Its clock changes
/// on steps and edits, independently of any output schedule.
#[derive(Clone, Copy)]
pub struct SpatialState<'a> {
    pub(crate) source: Source<'a>,
    /// Quantities available at this observation boundary.
    pub(crate) sample: Option<Sample>,
    /// Absolute completed step.
    pub(crate) step: u64,
    /// Time interval per step, in fs.
    pub(crate) dt: f64,
    /// Current thermostat setting.
    pub(crate) target: Option<f64>,
    pub(crate) skin: f64,
    pub(crate) builds: u64,
    pub(crate) evaluations: u64,
    pub(crate) workers: crate::simulation::Workers<'a>,
    pub(crate) revision: Revision,
}

#[derive(Clone, Copy)]
pub(crate) enum Source<'a> {
    Host(&'a System, &'a [Vec3], crate::simulation::Cpu),
    #[cfg(feature = "cuda")]
    Device(&'a crate::cuda::Resident),
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Revision {
    pub trajectory: u64,
    pub edits: u64,
    pub step: u64,
    pub results: u64,
    // At one boundary a target and an output may observe different samples.
    pub(crate) observed: crate::simulation::Need,
    pub(crate) target: u64,
}

impl Revision {
    pub fn population(self) -> Self {
        Self {
            trajectory: self.trajectory,
            edits: self.edits,
            ..Self::default()
        }
    }
}

type Resolve<T> = dyn Fn(SpatialState<'_>) -> Result<T> + Send + Sync;

/// A named or anonymous geometric dependency. Clones share a resolved
/// shape. A live resolver must be a pure function of the supplied state.
#[derive(Clone)]
pub struct Geometry(Arc<Definition>, pub(crate) Need);

type Update = dyn FnMut(SpatialState<'_>) -> Result<Region> + Send;

struct Resolver {
    evaluate: Box<Update>,
    last: Option<(Revision, Region)>,
}

enum Definition {
    #[cfg(feature = "cuda")]
    Device(crate::cuda::Formula),
    Fixed(Region),
    Live(Mutex<Resolver>),
}

impl From<Region> for Geometry {
    fn from(value: Region) -> Self {
        Self(Arc::new(Definition::Fixed(value)), Need::Forces)
    }
}

impl Geometry {
    #[cfg(feature = "cuda")]
    pub(crate) fn device(program: crate::cuda::Formula) -> Self {
        Self(Arc::new(Definition::Device(program)), Need::Forces)
    }
    #[cfg(feature = "cuda")]
    fn compiled(&self) -> bool {
        matches!(&*self.0, Definition::Device(_))
    }
    #[cfg(feature = "cuda")]
    fn compose(self, code: u32, other: Option<Self>) -> Self {
        use crate::cuda::{Formula, region::Spec};
        let need = self.1.max(other.as_ref().map_or(Need::Forces, |r| r.1));
        let mut g = Self::device(Formula::new(move |b| {
            let a = self.compile(b)?;
            let right = other
                .as_ref()
                .map(|r| r.compile(b))
                .transpose()?
                .unwrap_or(0);
            Ok(b.shape(Spec {
                code,
                a,
                b: right,
                ..Spec::default()
            }))
        }));
        g.1 = need;
        g
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn compile(&self, b: &mut crate::cuda::Builder<'_>) -> Result<usize> {
        match self.0.as_ref() {
            Definition::Fixed(r) => r.compile(b),
            Definition::Device(x) => x.lower(b),
            Definition::Live(_) => {
                invalid("CUDA cannot execute a host geometry closure. Use a device expression")
            }
        }
    }

    /// Prepare a live expression without evaluating it. Only a use in a
    /// new state invokes the resolver. A failed evaluation is never cached.
    pub fn live(f: impl Fn(SpatialState<'_>) -> Result<Region> + Send + Sync + 'static) -> Self {
        Self::update(Need::Forces, f)
    }

    fn update(
        need: Need,
        f: impl FnMut(SpatialState<'_>) -> Result<Region> + Send + 'static,
    ) -> Self {
        Self(
            Arc::new(Definition::Live(Mutex::new(Resolver {
                evaluate: Box::new(f),
                last: None,
            }))),
            need,
        )
    }

    /// Resolve once for this state, even when shared between several uses.
    pub fn resolve(&self, state: SpatialState<'_>) -> Result<Region> {
        match self.0.as_ref() {
            Definition::Fixed(shape) => Ok(shape.clone()),
            #[cfg(feature = "cuda")]
            Definition::Device(x) => state
                .device()
                .ok_or_else(|| crate::Error("region belongs to CUDA".into()))?
                .resolve(x),
            Definition::Live(resolver) => {
                #[cfg(feature = "cuda")]
                if state.device().is_some() {
                    return invalid(
                        "CUDA cannot execute a host geometry closure. Use a device expression",
                    );
                }
                let _guard = Visit::enter(Arc::as_ptr(&self.0) as usize)?;
                let Resolver { evaluate, last } = &mut *resolver.lock().unwrap();
                if let Some((revision, shape)) = &*last
                    && *revision == state.revision
                {
                    return Ok(shape.clone());
                }
                last.take();
                let shape = evaluate(state)?;
                *last = Some((state.revision, shape.clone()));
                Ok(shape)
            }
        }
    }
}

impl<'a> SpatialState<'a> {
    pub(crate) fn cpu(self) -> crate::simulation::Cpu {
        match self.source {
            Source::Host(_, _, cpu) => cpu,
            #[cfg(feature = "cuda")]
            Source::Device(_) => unreachable!("CPU operation in a device selection"),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn device(self) -> Option<&'a crate::cuda::Resident> {
        match self.source {
            Source::Device(g) => Some(g),
            _ => None,
        }
    }

    /// Atoms at this boundary. Explicitly reads back a CUDA system.
    pub fn system(self) -> &'a System {
        self.try_system().expect("reading the spatial system")
    }
    /// Request the system, returning any device error. Shares its readback
    /// with [Simulation::try_system](crate::Simulation::try_system).
    pub fn try_system(self) -> Result<&'a System> {
        match self.source {
            Source::Host(s, _, _) => Ok(s),
            #[cfg(feature = "cuda")]
            Source::Device(g) => g.system(),
        }
    }
    /// Forces in atom order.
    pub fn forces(self) -> &'a [Vec3] {
        self.try_forces().expect("reading the spatial forces")
    }
    /// Request the force array separately from positions and velocities.
    pub fn try_forces(self) -> Result<&'a [Vec3]> {
        match self.source {
            Source::Host(_, f, _) => Ok(f),
            #[cfg(feature = "cuda")]
            Source::Device(g) => g.forces(),
        }
    }
    /// Current thermodynamic sample if requested.
    pub fn sample(self) -> Option<Sample> {
        self.try_sample().expect("reading the spatial observation")
    }
    /// Read just the scheduled observation, returning any device error.
    pub fn try_sample(self) -> Result<Option<Sample>> {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.device() {
            return g.sample();
        }
        Ok(self.sample)
    }
    /// Number of completed steps.
    pub fn step(self) -> u64 {
        self.step
    }
    /// Elapsed time in fs.
    pub fn time(self) -> f64 {
        self.step as f64 * self.dt
    }
    /// Current thermostat setting in K, if any.
    pub fn target_temperature(self) -> Option<f64> {
        self.try_target_temperature()
            .expect("reading the thermostat target")
    }
    /// Request the effective target in K, returning any device error.
    pub fn try_target_temperature(self) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.device() {
            return Ok(g.current_options()?.ensemble.temperature());
        }
        Ok(self.target)
    }
    /// The selected execution backend.
    pub fn backend(self) -> Backend {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.device() {
            return g.options.backend;
        }
        self.cpu().backend()
    }
}

// Script bindings form a lexical DAG. A Rust callback can still close over
// a late-bound handle. Catch recursion before trying to lock its cache twice.
thread_local! {
    static VISITS: std::cell::RefCell<([usize;128],usize)> =
        const { std::cell::RefCell::new(([0;128],0)) };
}
struct Visit;
impl Visit {
    fn enter(key: usize) -> Result<Self> {
        VISITS.with_borrow_mut(|(stack, n)| {
            if *n == stack.len() || stack[..*n].contains(&key) {
                return invalid("cyclic or excessively deep spatial dependency");
            }
            stack[*n] = key;
            *n += 1;
            Ok(Self)
        })
    }
}
impl Drop for Visit {
    fn drop(&mut self) {
        VISITS.with_borrow_mut(|(_, n)| *n -= 1);
    }
}
