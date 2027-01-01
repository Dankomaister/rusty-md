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
    isolated: bool,
    storage_revision: u64,
    edits: u64,
    ops: Arc<SampleOps>,
}

/// Captures of this registration retain exactly the same masks, history
/// and publication slots. Its code also identifies the first failing
/// registration if a later node in the graph cannot run.
struct SampleOps {
    code: u32,
    need: Need,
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
            isolated,
            storage_revision: g.storage_revision,
            edits: g.edits,
            ops: Arc::new(SampleOps {
                code: SAMPLE + index as u32,
                need,
                query,
                meter,
                output,
            }),
        };
        sampler.capture(g)?;
        Ok(sampler)
    }

    fn capture(&mut self, g: &Resident) -> Result<()> {
        self.graph = None;
        if self.isolated {
            g.ensure_isolation()?;
        }
        // SAFETY: Recording accesses only persistent table addresses,
        // constants and the primary stream. We retain all query, history
        // and publication buffers. The schedule retains the trajectory and
        // checks its edit generation before submitting each window. Neighbor
        // growth keeps the primary view stable. Re-record graphs using
        // isolated workspaces before the first replay on a larger list.
        let graph = unsafe { Replay::capture(&g.ranks[0].stream, || self.ops.enqueue(g))? };
        self.storage_revision = g.storage_revision;
        self.graph = Some(graph);
        Ok(())
    }

    fn launch(&mut self, g: &Resident) -> Result<()> {
        debug_assert_eq!(self.edits, g.edits);
        if self.isolated && self.storage_revision != g.storage_revision {
            self.capture(g)?;
        }
        self.graph.as_ref().unwrap().launch()
    }
    fn check(&self, g: &Resident) -> Result<()> {
        if let Some(p) = &self.ops.query {
            p.check(g)?;
        }
        if let Some(m) = &self.ops.meter {
            m.lock().unwrap().check(g)?;
        }
        invalid("CUDA sample failed")
    }
}

impl SampleOps {
    fn enqueue(&self, g: &Resident) -> Result<()> {
        let r = &g.ranks[0];
        let s = &r.stream;
        let code = self.code;
        // SAFETY: Sampler and Repeated hold these buffers throughout
        // replay. Earlier nodes on this stream produce every input.
        unsafe {
            if let Some(program) = &self.query {
                if let Some(p) = &self.output {
                    program.commit(g, p, code)?;
                } else {
                    program.enqueue(g)?;
                    r.code
                        .sampling_status(s, grid(1, 1), r.addr(), program.address(), 0, code)?;
                }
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
        }
    }
}

/// Keep at most one combined graph. Fields drop in declaration order,
/// so its executable always retires before its last reference to the
/// operations. Other schedules retain their individual sample graphs.
pub(super) struct Repeated {
    graph: Replay,
    ops: Arc<SampleOps>,
    level: Need,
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
            if p.ops.query.as_ref().is_some_and(|q| !q.covers(g)) {
                return Ok(false);
            }
            if let Some(record) = &p.ops.meter {
                record.lock().unwrap().ready(g)?;
            }
            p.capture(g)?;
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
    /// Submit whole groups of consecutive steps with one registration
    /// and one observation level. Stop before any gap or intervening
    /// action. Another registration at the last step still runs below.
    fn repeat(&self, g: &mut Resident, step: u64, i: usize) -> Result<usize> {
        const WIDTH: usize = BATCH as usize;
        let pending = &self.ticks[i..];
        if g.ranks.len() != 1 || pending.len() < WIDTH || pending[0].step != step + 1 {
            return Ok(0);
        }
        let first = &pending[0];
        let sample = self.programs[first.index].as_ref().unwrap();
        if sample.isolated {
            return Ok(0);
        }
        debug_assert_eq!(sample.edits, g.edits);
        let level = first.need.max(g.target_need);
        let count = pending
            .iter()
            .enumerate()
            .take_while(|(k, t)| {
                t.step - step == *k as u64 + 1
                    && t.index == first.index
                    && t.need.max(g.target_need) == level
            })
            .count();
        let groups = count / WIDTH;
        if groups == 0 {
            return Ok(0);
        }
        if g.graphs
            .sampled
            .as_ref()
            .is_none_or(|r| r.level != level || !Arc::ptr_eq(&r.ops, &sample.ops))
        {
            // As for ordinary integration, amortize a new capture over
            // at least one batch of replays. Short runs can still reuse it.
            if groups < WIDTH {
                return Ok(0);
            }
            // SAFETY: A single stream owns the trajectory and every input
            // of this registration. No isolated workspace is referenced.
            // Retain full step boundaries for feedback and publication.
            let graph = unsafe {
                Replay::capture(&g.ranks[0].stream, || {
                    for _ in 0..WIDTH {
                        g.enqueue(level, false, false)?;
                        sample.ops.enqueue(g)?;
                    }
                    Ok(())
                })?
            };
            g.graphs.sampled = Some(Repeated {
                graph,
                ops: sample.ops.clone(),
                level,
            });
        }
        let replay = &g.graphs.sampled.as_ref().unwrap().graph;
        for _ in 0..groups {
            replay.launch()?;
        }
        Ok(groups * WIDTH)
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
            self.programs[t.index].as_mut().unwrap().launch(g)?;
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
                let repeated = q.repeat(self, step, i)?;
                if repeated != 0 {
                    step += repeated as u64;
                    i = q.launch_at(self, step, i + repeated)?;
                    continue;
                }
                let next = q.ticks.get(i);
                let stop = next.map_or(target, |t| t.step);
                let last = next.map_or(need, |t| t.need);
                while step < stop {
                    let batch = self.ranks.len() == 1
                        && target - self.step >= BATCH * BATCH
                        && stop - step > BATCH;
                    let level = if step + 1 == stop { last } else { Need::Forces };
                    self.submit(level.max(self.target_need), batch)?;
                    step += if batch { BATCH } else { 1 };
                }
                i = q.launch_at(self, step, i)?;
            }
            self.step = self.complete_window(sampling, None, Some(q), None, None)?;
        }
        self.results += q.ticks.len() as u64;
        q.ticks.clear();
        self.observed = need;
        Ok(())
    }
}
