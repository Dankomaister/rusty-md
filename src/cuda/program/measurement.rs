use super::super::analysis::*;
use super::*;
use crate::{Analysis, Reading, spatial::Group};
use query::Prepared;

/// One stable record per observable. Displacement and membership storage
/// can grow without moving the published reading or the RDF counters.
pub(crate) struct Measurement {
    trajectory: u64,
    kind: u32,
    param: f64,
    record: Arc<Buffer<Record>>,
    error: Buffer<u32>,
    values: Arc<Buffer<f64>>,
    origins: Buffer<Origin>,
    counts: Buffer<u64>,
    table: Buffer<Meter>,
}

impl std::fmt::Debug for Measurement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CUDA measurement")
            .field("width", &self.values.len())
            .finish_non_exhaustive()
    }
}

impl Measurement {
    fn report(&self) -> Report {
        if self.kind == RDF {
            Report::Histogram
        } else {
            Report::Measurement
        }
    }

    pub fn publication(&self) -> query::Publication {
        query::Publication {
            report: self.report(),
            record: self.record.clone(),
            values: self.values.clone(),
        }
    }
    pub fn update_device(&mut self, g: &Resident, group: Option<&Group>) -> Result<()> {
        self.run(g, group, false, None)
    }

    pub fn new(g: &Resident, analysis: Analysis, group: Option<&Group>) -> Result<Self> {
        let (kind, param, bins) = match analysis {
            Analysis::Rdf { bins, cutoff } => {
                if !(1..=1_000_000).contains(&bins) {
                    return invalid(
                        "RDF needs 1..=1000000 bins and a positive representable cutoff",
                    );
                }
                (RDF, cutoff, bins)
            }
            Analysis::Diffusion => (DIFFUSION, 0., 1),
            Analysis::Msd => (MSD, 0., 1),
            Analysis::Viscosity { temperature } => {
                if !positive(temperature * crate::KB) {
                    return invalid("viscosity needs a positive reference temperature in K");
                }
                (VISCOSITY, temperature, 1)
            }
        };
        let r = &g.ranks[0];
        let s = &r.stream;
        let mut m = Self {
            trajectory: g.trajectory,
            kind,
            param,
            record: Arc::new(allocation(s, if kind == RDF { 2 } else { 1 })?),
            error: allocation(s, 1)?,
            values: Arc::new(allocation(s, bins)?),
            origins: allocation(
                s,
                if kind == RDF {
                    1
                } else {
                    g.n.next_power_of_two()
                },
            )?,
            counts: allocation(s, bins)?,
            table: allocation(s, 1)?,
        };
        m.update(s)?;
        // An RDF has no cohort at declaration. Its group first resolves
        // at the requested sample, which may be many steps later.
        m.run(g, if kind == RDF { None } else { group }, true, None)?;
        Ok(m)
    }
    fn update(&mut self, stream: &CudaStream) -> Result<()> {
        self.table.copy_from_host(
            stream,
            &[Meter {
                kind: self.kind,
                bins: self.values.len(),
                param: self.param,
                record: Array::of(&self.record),
                error: Array::of(&self.error),
                values: Array::of(&self.values),
                origins: Array::of(&self.origins),
                counts: Array::of(&self.counts),
            }],
        )?;
        Ok(())
    }
    pub(super) fn ready(&mut self, g: &Resident) -> Result<()> {
        if self.trajectory != g.trajectory {
            return invalid("CUDA measurement belongs to a different trajectory");
        }
        let r = &g.ranks[0];
        let s = &r.stream;
        if self.kind != RDF && self.origins.len() < g.n {
            extend(s, &mut self.origins, g.n)?;
            self.update(s)?;
        }
        Ok(())
    }
    pub(super) fn isolated(&self, group: Option<&Group>) -> bool {
        self.kind == VISCOSITY && group.is_some()
    }
    pub(super) fn status(&self) -> u64 {
        self.error.cu_deviceptr()
    }
    fn run(
        &mut self,
        g: &Resident,
        group: Option<&Group>,
        init: bool,
        output: Option<&mut Reading>,
    ) -> Result<()> {
        self.ready(g)?;
        let query = group.map(|x| Prepared::group(g, x, false)).transpose()?;
        let mask = query
            .as_ref()
            .map_or(0, |slot| slot.as_ref().unwrap().mask_address());
        self.enqueue(g, mask, init, g.observed)?;
        // Retain the selected mask guard until the device has consumed it.
        if let Some(last) = output {
            self.read_last(g, last)
        } else {
            self.check(g)
        }
    }
    pub(super) fn enqueue(
        &mut self,
        g: &Resident,
        mask: u64,
        init: bool,
        visible: Need,
    ) -> Result<()> {
        let r = &g.ranks[0];
        let s = &r.stream;
        let addr = self.table.cu_deviceptr();
        let launch = |selected: u64| -> Result<()> {
            // SAFETY: The accumulator owns all referenced buffers. A
            // single warp consumes the global or selected virial,
            // ordered by the shared primary stream.
            unsafe {
                r.code.measure(
                    s,
                    grid(1, 32),
                    r.addr(),
                    addr,
                    mask,
                    selected,
                    g.edits,
                    u32::from(init),
                )?;
            }
            Ok(())
        };
        if self.kind == VISCOSITY && mask != 0 {
            launch(g.isolated_input(mask, 0, 0, Need::Full)?)?;
        } else {
            if self.kind == VISCOSITY && visible != Need::Full {
                return invalid("viscosity requires a current virial (full sampling)");
            }
            launch(0)?;
        }
        if self.kind == RDF && !init {
            self.counts.zero_async(s)?;
            // SAFETY: Counting, normalization and publication share the
            // stream, two RDF records and the full bin allocation. After
            // the rank join only the primary uses the slab scratch.
            unsafe {
                let width = if g.data.slabs.is_some() {
                    r.code
                        .rdf_index(s, grid(force::slabs::masks(g.n), 32), r.addr(), addr)?;
                    force::slabs::THREADS
                } else {
                    128
                };
                let rows = grid(g.n * width, width as u32);
                r.code.histogram(s, rows, r.addr(), addr, mask)?;
                r.code.replay_shells(s, rows, r.addr(), addr, mask)?;
                r.code
                    .average(s, grid(self.values.len(), 128), r.addr(), addr)?;
                r.code
                    .commit_rdf(s, grid(self.values.len(), 128), r.addr(), addr)?;
            }
        }
        Ok(())
    }
    pub(super) fn check(&self, g: &Resident) -> Result<()> {
        let s = &g.ranks[0].stream;
        Self::validate(read(s, &self.error)?)
    }
    fn validate(code: u32) -> Result<()> {
        match code {
            0 => Ok(()),
            code @ isolation::ERROR_BASE.. => isolated::check(code),
            1 => invalid("measurement time moved backwards"),
            2 => invalid("cannot sample an empty group"),
            3 => invalid("RDF needs at least two atoms"),
            4 => invalid("RDF needs 1..=1000000 bins and a positive representable cutoff"),
            5 => invalid("RDF cutoff spans too many periodic images"),
            _ => invalid("non-finite analysis result"),
        }
    }
    pub fn sample(
        &mut self,
        g: &Resident,
        group: Option<&Group>,
        last: &mut Reading,
    ) -> Result<()> {
        self.run(g, group, false, Some(last))
    }
    fn read_last(&self, g: &Resident, last: &mut Reading) -> Result<()> {
        let stream = &g.ranks[0].stream;
        // A failed normalization leaves the previous reading published.
        if self.kind == RDF {
            self.check(g)?;
        }
        let r = read_report(stream, &self.record, self.report())?;
        if self.kind == RDF {
            self.values.copy_to_host(stream, &mut last.values)?;
        } else {
            Self::validate(r.error)?;
            last.values[0] = r.value;
        }
        last.samples = r.samples;
        last.atoms = r.atoms;
        last.time = r.time;
        last.lag = r.lag;
        Ok(())
    }
}
