//! An isolated thermodynamic sample is an induced subgraph of the current
//! buffered list. On the primary, reserve enough space for every row once.
//! Selection cannot increase any row's degree or padded pitch. This
//! also bounds storage when the selected rows live on several devices.
use super::*;
use crate::spatial::Group;

pub(super) struct Workspace {
    rank: Rank,
    data: Arrays,
    edges: usize,
}

impl Workspace {
    fn new(g: &Resident, stride: usize, edges: usize) -> Result<Self> {
        let root = &g.ranks[0];
        let cap = g.data.atom.len();
        let mut rank = Rank::allocate(&root.code, root.stream.clone(), 0, cap, stride)?;
        rank.pair = root.pair.clone();
        if let Some(fit) = &root.fit {
            rank.fit = Some(fit.fork_with_capacity(&rank.stream, cap, edges)?);
        }
        let data = Arrays::new(
            &rank.stream,
            g.data.source.clone(),
            g.data.shifts.clone(),
            [[0.; 3]; 3],
            cap,
            &[rank.addr()],
            false, // An isolated sample filters the current list.
        )?;
        let view = data.view(g.n, g.model, g.options, &rank.flags, &rank);
        rank.table.copy_from_host(&rank.stream, &[view])?;
        Ok(Self { rank, data, edges })
    }

    fn enqueue(&self, g: &Resident, mask: u64, query: u64, guard: u32, need: Need) -> Result<()> {
        let r = &self.rank;
        let s = &r.stream;
        let c = &r.code;
        let source = g.ranks[0].addr();
        let addr = r.addr();
        // SAFETY: This stream owns the source mappings after the force
        // join. One warp exclusively publishes the new live extent and
        // ordered maps. The ensuing sweeps ignore every padded lane.
        unsafe {
            c.isolate_rows(s, grid(1, 32), source, addr, mask, query, guard)?;
            c.isolate_edges(s, grid(g.n * 32, 128), source, addr)?;
            // The launch grid covers the workspace. Its live extent
            // comes from isolate_rows, including guarded-out selections.
            let view = self.data.view(0, g.model, g.options, &r.flags, r);
            r.forces(view, need as u32, None, false)?;
            if r.fit.is_some() {
                r.assemble(g.n, need as u32)?;
            }
            c.finish(s, grid(1, 32), addr, 0, need as u32, 0, 0)?;
        }
        Ok(())
    }
}

pub(super) fn check(error: u32) -> Result<()> {
    if error == isolation::ERROR_BASE + isolation::CAPACITY {
        return invalid("CUDA isolated neighbor storage exceeded its parent list");
    }
    numerical(error - isolation::ERROR_BASE)
}

impl Resident {
    pub(super) fn ensure_isolation(&self) -> Result<()> {
        let stride = self.ranks.iter().map(|r| r.stride).max().unwrap();
        let edges = self
            .ranks
            .iter()
            .filter_map(|r| r.fit.as_ref())
            .map(Fit::capacity)
            .sum();
        let mut slot = self.isolation.borrow_mut();
        if slot
            .as_ref()
            .is_none_or(|w| w.rank.end < self.n || w.rank.stride < stride || w.edges < edges)
        {
            *slot = None;
            *slot = Some(Box::new(Workspace::new(self, stride, edges)?));
        }
        Ok(())
    }

    /// The caller consumes this address in the primary stream, before
    /// another isolated evaluation can reuse the scratch.
    pub(super) fn isolated_input(
        &self,
        mask: u64,
        query: u64,
        guard: u32,
        need: Need,
    ) -> Result<u64> {
        self.ensure_isolation()?;
        let slot = self.isolation.borrow();
        let work = slot.as_ref().unwrap();
        work.enqueue(self, mask, query, guard, need)?;
        Ok(work.rank.addr())
    }

    pub fn isolated(&self, group: &Group, need: Need) -> Result<Sample> {
        let query = Prepared::group(self, group, false)?;
        let mask = query.as_ref().unwrap().mask_address();
        self.isolated_input(mask, 0, 0, need.max(Need::Kinetic))?;
        let slot = self.isolation.borrow();
        let work = slot.as_ref().unwrap();
        let stream = &work.rank.stream;
        let completion = read_result(
            stream,
            &work.data.completion,
            Request::Complete(need.max(Need::Kinetic)),
        )?;
        let status = completion.status;
        numerical(status.error)?;
        if status.required == 1 {
            return invalid("thermodynamic sample of an empty group");
        }
        if status.required != 0 {
            check(isolation::ERROR_BASE + isolation::CAPACITY)?;
        }
        let obs = completion.obs;
        Ok(Sample {
            step: obs.step,
            time: obs.time,
            kinetic: obs.kinetic,
            temperature: obs.temperature,
            target_temperature: (mode(self.options.ensemble) != 0).then_some(obs.target),
            potential: (need >= Need::Energy).then_some(obs.potential),
            virial: (need == Need::Full).then_some(obs.virial),
            bath_energy: None,
        })
    }
}
