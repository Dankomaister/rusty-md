//! One immutable lowering per target. The thermostat consumes the final
//! register directly on the root stream. Error inspection is deferred to
//! the normal segment completion, including across replayed steps.
use super::*;

pub(super) struct Feedback {
    formula: Formula,
    prepared: Prepared,
    location: Option<String>,
    need: Need,
}

impl Feedback {
    fn lower(gpu: &Resident, formula: &Formula, need: Need) -> Result<Prepared> {
        let mut b = Builder::new(gpu);
        b.visible = need.max(Need::Kinetic);
        let slot = formula.lower(&mut b)?;
        b.finish(slot)
    }
    fn new(gpu: &Resident, formula: Formula, location: Option<String>, need: Need) -> Result<Self> {
        let prepared = Self::lower(gpu, &formula, need)?;
        Ok(Self {
            formula,
            prepared,
            location,
            need,
        })
    }
    pub(super) fn adapt(&mut self, gpu: &Resident) -> Result<()> {
        if !self.prepared.matches(gpu) {
            self.prepared = Self::lower(gpu, &self.formula, self.need)?;
        }
        Ok(())
    }
    pub(super) fn evaluate(&self, gpu: &Resident) -> Result<(u64, usize)> {
        self.prepared.enqueue(gpu)?;
        Ok((self.prepared.address(), self.prepared.out))
    }
    pub(super) fn failure(&self, gpu: &Resident, status: Status) -> Error {
        let e = if status.error == TARGET_EXPRESSION {
            self.prepared.check(gpu)
        } else {
            numerical(status.error)
        }
        .err()
        .unwrap_or_else(|| Error("CUDA target evaluation failed".into()));
        Error(format!(
            "{}{e} at step {} before integrating step {}",
            self.location.as_deref().unwrap_or_default(),
            status.step,
            status.step + 1
        ))
    }
}

impl Resident {
    pub fn switch(&mut self, ensemble: Ensemble) -> Result<()> {
        ensemble.validate_parameters(self.options.dt)?;
        self.configure(ensemble, None)
    }

    fn configure(&mut self, ensemble: Ensemble, program: Option<&Feedback>) -> Result<()> {
        if mode(ensemble) != 0 {
            self.ensure_kinetic()?;
        }
        let root = &self.ranks[0];
        let seed = match ensemble {
            Ensemble::Svr { seed, .. } => seed,
            _ => 0,
        };
        let (table, slot) = match program {
            Some(f) => f.evaluate(self)?,
            None => (0, 0),
        };
        // SAFETY: One owner configures the controller. A nonzero address
        // belongs to the query retained until the setup check below.
        unsafe {
            root.code.configure(
                &root.stream,
                grid(1, 1),
                root.addr(),
                mode(ensemble),
                ensemble.temperature().unwrap_or(0.),
                ensemble.tau().unwrap_or(0.),
                seed,
                table,
                slot,
            )?;
        }
        if let Some(q) = program {
            q.prepared.check(self)?;
        }
        let error = read_word(&root.stream, &root.flags, ERROR)?;
        if error != 0 {
            let root = &mut self.ranks[0];
            root.flags.zero_async(&root.stream)?;
            return numerical(error);
        }
        self.graphs = Default::default();
        self.options.ensemble = ensemble;
        self.device_target = program.is_some();
        self.feedback = None;
        self.driven = 0;
        self.target_need = Need::Forces;
        self.results += 1;
        self.observation = Readbacks::default();
        Ok(())
    }

    /// The script takes the initial target at declaration. An API program
    /// on an existing NVT controller takes its first value at the next step.
    pub fn prescribe(
        &mut self,
        formula: Formula,
        need: Need,
        initial: Option<Ensemble>,
        live: bool,
        location: Option<String>,
    ) -> Result<()> {
        if initial.is_none() && self.options.ensemble.temperature().is_none() {
            return invalid("temperature program requires NVT");
        }
        if need > self.observed.max(self.target_need).max(Need::Kinetic) {
            return invalid("sample the required energy or virial before installing this target");
        }
        let program = Feedback::new(self, formula, location, need)?;
        if let Some(ensemble) = initial {
            self.configure(ensemble, Some(&program))?;
        }
        if live {
            self.graphs = Default::default();
            self.feedback = Some(program);
            self.driven = 2;
            self.device_target = true;
            self.target_need = need;
        }
        Ok(())
    }
}
