//! Compile a portable MD protocol, then execute it on an explicit backend.
//! See `docs/PROTOCOL.md` and the input files in `examples/`.
mod compile;
mod expr;
mod files;
mod lexer;
mod plan;
mod preflight;
mod runtime;
mod schedule;

use crate::{
    Analysis, Atom, Backend, Edit, Ensemble, Error, Measurement, Reading, Result, Sampling,
    Simulation, SimulationSpec, invalid, positive, simulation::Need,
};
use expr::{Expr, Number};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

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
    Result {
        slot: usize,
        bins: Option<usize>,
        need: Need,
    },
}
type Symbols = BTreeMap<String, Binding>;

#[derive(Clone)]
struct Environment {
    vars: Vec<Number>,
    // Each execution of a declaration can have its own accumulator, even
    // when several schedules were registered by the same loop body.
    results: Vec<usize>,
}

enum Track {
    Measurement(Measurement),
    Value { expr: Expr, last: Option<Reading> },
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

struct Context<'a> {
    env: &'a Environment,
    md: &'a Simulation,
    tracks: &'a [Track],
}
impl Context<'_> {
    fn reading(&self, slot: usize) -> Option<&Reading> {
        self.tracks[self.env.results[slot]].reading()
    }
}

#[derive(Clone)]
enum Calculation {
    Scientific(Analysis),
    Value(Expr),
}

impl Calculation {
    fn need(&self) -> Need {
        match self {
            Self::Scientific(Analysis::Viscosity { .. }) => Need::Full,
            Self::Scientific(_) => Need::Forces,
            Self::Value(x) => x.need,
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
}

#[derive(Clone)]
enum Action {
    Sample(usize, Need),
    Write(Format, Option<PathBuf>),
    Modify(Change),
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
    Define(usize, Calculation, Option<Length>),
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
    path: PathBuf,
    files: files::Files,
    setup: At,
    code: Block,
    variables: usize,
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

    /// Inspect the common physical specification before execution.
    pub fn specification(&self) -> &SimulationSpec {
        &self.spec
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
            .start(backend, workers, sampling)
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

    /// Execute on this backend, using `out` for standard output. Scheduled
    /// operations and measurements persist for all runs in this invocation.
    pub fn execute(&self, backend: Backend, workers: usize, mut out: impl Write) -> Result<Run> {
        self.start(backend, workers)
            .and_then(|md| runtime::execute(self, md, &mut out))
            .map_err(|e| Error(format!("{}:{e}", self.path.display())))
    }
}
