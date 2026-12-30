//! Compile recurring samples on the same primary stream as integration.
//! The clock and registration order belong to the protocol. A queued
//! command consumes device values and publishes results in that order.
//! Only a command needing external effects or new storage ends a window.
use super::{driver::Replay, *};
use crate::spatial::Group;
use std::sync::Mutex;

// A nonzero high bit distinguishes a registration index from an MD error.
const SAMPLE: u32 = 1 << 31;

/// The graph refers to exactly these immutable operations and outputs.
/// An edit can replace the primary view or change population and cursor
/// sizes. Never launch a graph recorded for a different edit generation.
pub(crate) struct Sampler {
    graph: Option<Replay>,
    need: Need,
    isolated: bool,
    storage_revision: u64,
    edits: u64,
    query: Option<Prepared>,
    meter: Option<Arc<Mutex<Measurement>>>,
    output: Option<Publication>,
}

impl Sampler {
    pub fn value(
        g: &Resident,
        need: Need,
        index: usize,
        group: Option<&Group>,
        formula: Formula,
        output: Publication,
    ) -> Result<Self> {
        let mut b = Builder::new(g);
        b.visible = need;
        if let Some(selected) = group {
            b.scoped(selected)?;
        }
        let out = formula.lower(&mut b)?;
        let isolated = b.needs_isolation();
        let program = b.finish(out)?;
        Self::record(g, need, index, Some(program), None, Some(output), isolated)
    }

    pub fn history(
        g: &Resident,
        need: Need,
        index: usize,
        group: Option<&Group>,
        meter: Arc<Mutex<Measurement>>,
    ) -> Result<Self> {
        let isolated = {
            let mut m = meter.lock().unwrap();
            m.ready(g)?;
            m.isolated(group)
        };
        let query = if let Some(group) = group {
            let mut b = Builder::new(g);
            b.visible = need;
            let slot = b.group(group)?;
            Some(b.finish(slot)?)
        } else {
            None
        };
        Self::record(g, need, index, query, Some(meter), None, isolated)
    }

    fn record(
        g: &Resident,
        need: Need,
        index: usize,
        query: Option<Prepared>,
        meter: Option<Arc<Mutex<Measurement>>>,
        output: Option<Publication>,
        isolated: bool,
    ) -> Result<Self> {
        let mut sampler = Self {
            graph: None,
            need,
            isolated,
            storage_revision: g.storage_revision,
            edits: g.edits,
            query,
            meter,
            output,
        };
        sampler.capture(g, index)?;
        Ok(sampler)
    }

    fn capture(&mut self, g: &Resident, index: usize) -> Result<()> {
        self.graph = None;
        if self.isolated {
            g.ensure_isolation()?;
        }
        let r = &g.ranks[0];
        let s = &r.stream;
        let code = SAMPLE + index as u32;
        // SAFETY: Recording accesses only persistent table addresses,
        // constants and the primary stream. We retain all query, history
        // and publication buffers. The schedule retains the trajectory and
        // checks its edit generation before submitting each window. Neighbor
        // growth keeps the primary view stable. Re-record graphs using
        // isolated workspaces before the first replay on a larger list.
        let graph = unsafe {
            Replay::capture(s, || {
                if let Some(program) = &self.query {
                    program.enqueue(g)?;
                    if let Some(p) = &self.output {
                        program.commit(g, p)?;
                    }
                    r.code
                        .sampling_status(s, grid(1, 1), r.addr(), program.address(), 0, code)?;
                }
                if let Some(record) = &self.meter {
                    let mut m = record.lock().unwrap();
                    m.enqueue(
                        g,
                        self.query.as_ref().map_or(0, Prepared::mask_address),
                        false,
                        self.need,
                    )?;
                    r.code
                        .sampling_status(s, grid(1, 1), r.addr(), 0, m.status(), code)?;
                }
                Ok(())
            })?
        };
        self.storage_revision = g.storage_revision;
        self.graph = Some(graph);
        Ok(())
    }

    fn launch(&mut self, g: &Resident, index: usize) -> Result<()> {
        debug_assert_eq!(self.edits, g.edits);
        if self.isolated && self.storage_revision != g.storage_revision {
            self.capture(g, index)?;
        }
        self.graph.as_ref().unwrap().launch()
    }
    fn check(&self, g: &Resident) -> Result<()> {
        if let Some(p) = &self.query {
            p.check(g)?;
        }
        if let Some(m) = &self.meter {
            m.lock().unwrap().check(g)?;
        }
        invalid("CUDA sample failed")
    }
}

struct Tick {
    step: u64,
    need: Need,
    index: usize,
}

/// A reusable bounded window of deadlines. Keep a replay point until
/// device completion in case a list runs out of space after a drift.
#[derive(Default)]
pub(crate) struct Queue {
    programs: Vec<Option<Box<Sampler>>>,
    ticks: Vec<Tick>,
    pub failed: Option<usize>,
}
impl Queue {
    pub fn fits(&self, n: usize, index_count: usize) -> bool {
        // Cap host lookahead independently of trajectory duration. Larger
        // bursts still execute on the device at a checked boundary.
        index_count <= SAMPLE as usize && self.ticks.len() + n <= 16_384
    }
    pub fn pending(&self) -> bool {
        !self.ticks.is_empty()
    }
    pub fn ready(&mut self, g: &Resident, i: usize) -> Result<bool> {
        if i >= self.programs.len() {
            self.programs.resize_with(i + 1, || None);
        }
        let Some(p) = self.programs[i].as_mut() else {
            return Ok(false);
        };
        if p.edits != g.edits {
            // A registration has a fixed observation level. Reuse its
            // lowered expressions and scratch while the symbols and row
            // capacity still fit. Only launch extents, view addresses and
            // the history's edit counter must change on every commit.
            if p.query.as_ref().is_some_and(|q| !q.covers(g)) {
                return Ok(false);
            }
            if let Some(record) = &p.meter {
                record.lock().unwrap().ready(g)?;
            }
            p.capture(g, i)?;
            p.edits = g.edits;
        }
        Ok(true)
    }
    pub fn install(&mut self, i: usize, program: Sampler) {
        self.programs[i] = Some(Box::new(program));
    }
    pub fn push(&mut self, step: u64, need: Need, index: usize) {
        self.ticks.push(Tick { step, need, index });
    }
    pub(super) fn failure(&mut self, g: &Resident, code: u32) -> Result<()> {
        if code >= SAMPLE {
            let index = (code - SAMPLE) as usize;
            self.failed = Some(index);
            self.programs[index].as_ref().unwrap().check(g)?;
        }
        Ok(())
    }
    // A successful step publishes all its samples exactly once. Following
    // a capacity fault, rerun these launches with the repaired force and
    // any resized isolation storage before accepting the interrupted step.
    pub(super) fn launch_at(
        &mut self,
        g: &Resident,
        step: u64,
        mut cursor: usize,
    ) -> Result<usize> {
        while let Some(t) = self.ticks.get(cursor).filter(|t| t.step == step) {
            self.programs[t.index]
                .as_mut()
                .unwrap()
                .launch(g, t.index)?;
            cursor += 1;
        }
        Ok(cursor)
    }
    pub(super) fn resume(&mut self, g: &Resident, step: u64) -> Result<()> {
        let start = self.ticks.partition_point(|t| t.step < step);
        self.launch_at(g, step, start)?;
        Ok(())
    }
    pub(super) fn need(&self, step: u64) -> Need {
        let i = self.ticks.partition_point(|t| t.step < step);
        self.ticks
            .get(i)
            .filter(|t| t.step == step)
            .map_or(Need::Forces, |t| t.need)
    }
}

impl Resident {
    pub fn advance_samples(&mut self, target: u64, need: Need, q: &mut Queue) -> Result<()> {
        self.host.advance();
        self.forces.advance();
        self.observation = Readbacks::default();
        let sampling = match need {
            Need::Forces => crate::Sampling::None,
            Need::Kinetic => crate::Sampling::Kinetic(target),
            Need::Energy => crate::Sampling::Energy(target),
            Need::Full => crate::Sampling::Full(target),
        };
        while self.step < target {
            let mut step = self.step;
            let mut i = q.ticks.partition_point(|t| t.step <= step);
            while step < target {
                let next = q.ticks.get(i);
                let stop = next.map_or(target, |t| t.step);
                let last = next.map_or(need, |t| t.need);
                while step < stop {
                    let batch = self.ranks.len() == 1
                        && self.ranks[0].fit.is_none()
                        && target - self.step >= BATCH * BATCH
                        && stop - step > BATCH;
                    let level = if step + 1 == stop { last } else { Need::Forces };
                    self.submit(level.max(self.target_need), batch)?;
                    step += if batch { BATCH } else { 1 };
                }
                i = q.launch_at(self, step, i)?;
            }
            self.step = self.complete_window(sampling, None, Some(q), None)?;
        }
        self.results += q.ticks.len() as u64;
        q.ticks.clear();
        self.observed = need;
        Ok(())
    }
}
