//! Compile a portable MD protocol, then execute it on an explicit backend.
//! See `docs/PROTOCOL.md` and the input files in `examples/`.
mod compile;
pub(crate) mod expr;
mod files;
mod lexer;
mod plan;
mod preflight;
mod runtime;
mod schedule;
mod space;
use crate::spatial::{Geometry, Group, Insertion, Region, SpatialState};
use space::{Handle, Predicate, RandomInsert, RegionPlan};

use crate::{
    Analysis, Atom, Backend, Edit, Ensemble, Error, Measurement, Reading, Result, Sampling,
    Simulation, SimulationSpec, invalid, positive, simulation::Need,
};
use expr::{Expr, Number};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex, Weak};

#[derive(Clone, Copy, Default, Debug)]
struct At {
    line: usize,
    column: usize,
}

impl At {
    fn error(self, e: impl std::fmt::Display) -> Error {
        Error(format!("{}:{}: {e}", self.line, self.column))
    }
    fn annotate(self, error: Error) -> Error {
        // A nested block already placed this diagnostic at its source.
        let mut parts = error.0.splitn(3, ':');
        if parts.next().is_some_and(|x| x.parse::<usize>().is_ok())
            && parts.next().is_some_and(|x| x.parse::<usize>().is_ok())
        {
            error
        } else {
            self.error(error)
        }
    }
}

#[derive(Clone)]
enum Binding {
    Slot(usize),
    Index(usize),
    Alias(Expr),
    Group(Handle),
    Region(Handle),
    Result {
        slot: usize,
        bins: Option<usize>,
        need: Need,
    },
}
type Symbols = BTreeMap<String, Binding>;

#[derive(Default)]
struct Environment {
    #[cfg(feature = "cuda")]
    device: expr::device::Bindings,
    vars: Vec<Number>,
    groups: Vec<Option<Group>>,
    regions: Vec<Option<Geometry>>,
    // Each execution of a declaration can have its own accumulator, even
    // when several schedules were registered by the same loop body.
    results: Vec<Option<Rc<Computation>>>,
}

impl Environment {
    fn result(&self, slot: usize) -> &Computation {
        self.results[slot]
            .as_deref()
            .expect("computation declared before use")
    }
}

// Boundary code owns accumulators. Only an expression's snapshot crosses
// into the specialized integrator, where it must also be Send + Sync.
struct Computation {
    #[cfg(feature = "cuda")]
    device: Option<crate::cuda::Publication>,
    track: RefCell<Track>,
    watch: RefCell<Weak<Mutex<Option<Reading>>>>,
}

impl Computation {
    fn subscribe(&self) -> Arc<Mutex<Option<Reading>>> {
        let mut watch = self.watch.borrow_mut();
        if let Some(snapshot) = watch.upgrade() {
            return snapshot;
        }
        let snapshot = Arc::new(Mutex::new(self.track.borrow().reading().cloned()));
        *watch = Arc::downgrade(&snapshot);
        snapshot
    }
}

enum Track {
    Measurement(Measurement),
    Value {
        expr: Expr,
        group: Option<Group>,
        last: Option<Reading>,
    },
}
impl Track {
    fn reading(&self) -> Option<&Reading> {
        match self {
            Self::Measurement(x) => x.reading(),
            Self::Value { last, .. } => last.as_ref(),
        }
    }
}

impl Reading {
    fn scalar(&self) -> Number {
        self.integer
            .map_or_else(|| Number::Real(self.values[0]), Number::Int)
    }
}

#[derive(Clone, Copy)]
struct Context<'a> {
    subset: Option<&'a crate::simulation::Subset<'a>>,
    env: &'a Environment,
    md: &'a Simulation,
}
impl Context<'_> {
    fn count(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.md.gpu() {
            return self.subset.map_or(g.n, |s| s.count);
        }
        self.subset
            .map_or_else(|| self.md.system().ids.len(), |s| s.count)
    }
    fn mask(&self) -> Option<&[u8]> {
        self.subset.map(|s| s.mask())
    }
    fn sample(&self) -> Result<Option<crate::Sample>> {
        match self.subset {
            Some(scope) => self.md.subset_sample(scope).map(Some),
            None => Ok(self.md.sample()),
        }
    }
}

#[derive(Clone)]
enum Calculation {
    Scientific(Analysis),
    Value(Expr),
}

impl Calculation {
    fn need(&self, selection: Option<Handle>) -> Need {
        match self {
            Self::Scientific(Analysis::Viscosity { .. }) if selection.is_none() => Need::Full,
            Self::Scientific(_) => selection.map_or(Need::Forces, |h| h.need),
            Self::Value(x) => x.inputs.trajectory(selection),
        }
    }
}

#[derive(Clone)]
enum Column {
    Text(String),
    Numeric(Expr),
}
#[derive(Clone)]
enum Format {
    Thermo,
    Xyz,
    Result(usize, String),
    Print(Vec<Column>),
}

#[derive(Clone)]
enum Change {
    Insert {
        species: String,
        position: [Expr; 3],
        velocity: [Expr; 3],
        mass: Expr,
    },
    Delete(Expr),
    DeleteGroup(Handle),
    Random(Box<RandomInsert>),
}

#[derive(Clone)]
enum Action {
    Sample(usize, Need),
    Write(Format, Destination),
    Modify(Change),
}

#[derive(Clone)]
struct Destination {
    path: Option<PathBuf>,
    group: Option<Handle>,
    flush: bool,
}

#[derive(Clone)]
struct Length {
    value: Expr,
    // None means MD steps. Otherwise a time scale in fs.
    unit: Option<f64>,
    fixed: Option<schedule::Period>,
}

enum Bath {
    Fixed(Ensemble),
    Ramp {
        start: Ensemble,
        end: f64,
        duration: f64,
    },
    Function {
        thermostat: Thermostat,
        value: Expr,
    },
}

#[derive(Clone, Copy)]
enum Thermostat {
    Chain(f64),
    Svr(f64, u64),
}
impl Thermostat {
    fn at(self, temperature: f64) -> Ensemble {
        match self {
            Self::Chain(tau) => Ensemble::NoseHoover { temperature, tau },
            Self::Svr(tau, seed) => Ensemble::Svr {
                temperature,
                tau,
                seed,
            },
        }
    }
}

enum Instruction {
    Switch(Bath),
    Store(usize, Expr),
    Run(Length),
    Define(usize, Calculation, Option<Handle>, Option<Length>),
    Region(usize, RegionPlan),
    Group(usize, Predicate, bool),
    Act(Action, Option<Length>),
    If(Expr, Block, Block),
    For {
        index: usize,
        start: Expr,
        stop: Expr,
        stride: Expr,
        inclusive: bool,
        body: Block,
    },
    While(Expr, Block),
    Break,
    Continue,
}

struct Statement {
    at: At,
    instruction: Instruction,
    // What the following commands can read before advancing or editing again.
    after: Need,
}
type Block = Vec<Statement>;

/// A validated, backend-independent protocol. Compilation performs no MD
/// and never writes an output file. A protocol can be executed more than once.
pub struct Protocol {
    spec: SimulationSpec,
    initialization: crate::Initialization,
    materialized: std::sync::OnceLock<SimulationSpec>,
    path: PathBuf,
    files: files::Files,
    setup: At,
    code: Block,
    variables: usize,
    groups: usize,
    regions: usize,
    results: usize,
    exports: BTreeMap<String, usize>,
    initial: Need,
}

/// Final trajectory and the last samples of named, top-level computations.
pub struct Run {
    /// Live simulation. The force cache and thermostat are ready to resume.
    pub simulation: Simulation,
    /// Results with at least one sample, indexed by computation name.
    pub readings: BTreeMap<String, Reading>,
}

impl Protocol {
    /// Read and compile a UTF-8 input file. Data paths are relative to its directory.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let source =
            std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Self::compile(&source, path)
    }

    /// Compile text, using `path` as its source location and base for relative paths.
    pub fn compile(source: &str, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        compile::protocol(source, path, None).map_err(|e| Error(format!("{}:{e}", path.display())))
    }

    /// Compile commands against an existing Rust specification. The body
    /// starts with an initialized system and omits the setup section.
    pub fn from_spec(spec: SimulationSpec, source: &str, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        compile::protocol(source, path, Some(spec))
            .map_err(|e| Error(format!("{}:{e}", path.display())))
    }

    /// Explicitly materialize a host copy of the physical specification.
    /// Executing a protocol always initializes on its selected backend.
    pub fn specification(&self) -> &SimulationSpec {
        if self.initialization == crate::Initialization::default() {
            return &self.spec;
        }
        self.materialized.get_or_init(|| {
            let mut spec = self.spec.clone();
            self.initialization
                .prepare(&mut spec.system)
                .expect("validated setup");
            spec
        })
    }

    fn start(&self, backend: Backend, workers: usize) -> Result<Simulation> {
        self.files.check()?;
        // The script chooses all positive-step samples at event boundaries.
        let sampling = match self.initial {
            Need::Forces => Sampling::None,
            Need::Kinetic => Sampling::Kinetic(u64::MAX),
            Need::Energy => Sampling::Energy(u64::MAX),
            Need::Full => Sampling::Full(u64::MAX),
        };
        self.spec
            .clone()
            .start_with(backend, workers, sampling, self.initialization)
            .map_err(|e| self.setup.error(e))
    }

    /// Check backend support and initialize the first force and thermostat.
    /// Check leading variables and ensemble settings without advancing
    /// MD, taking measurements, changing atoms or writing any files.
    pub fn check(&self, backend: Backend, workers: usize) -> Result<()> {
        self.start(backend, workers)
            .and_then(|md| runtime::check_initial(self, md))
            .map_err(|e| Error(format!("{}:{e}", self.path.display())))
    }

    /// Execute all commands, returning the trajectory and exported readings.
    /// On CUDA this explicitly downloads the last named results, including
    /// any histograms. Use [Self::run] when only script output is needed.
    pub fn execute(&self, backend: Backend, workers: usize, mut out: impl Write) -> Result<Run> {
        self.start(backend, workers)
            .and_then(|md| runtime::execute(self, md, &mut out, true))
            .map_err(|e| Error(format!("{}:{e}", self.path.display())))
    }

    /// Execute all commands and return the trajectory for continuation.
    /// Script output, diagnostics and sampling are identical to [Self::execute].
    /// Named results stay on the selected backend unless the script requests
    /// them. A live feedback program retains any readings it still needs.
    pub fn run(&self, backend: Backend, workers: usize, mut out: impl Write) -> Result<Simulation> {
        self.start(backend, workers)
            .and_then(|md| runtime::execute(self, md, &mut out, false))
            .map(|run| run.simulation)
            .map_err(|e| Error(format!("{}:{e}", self.path.display())))
    }
}
