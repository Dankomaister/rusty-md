//! Each trajectory can hold one reusable alternate set of buffers. Both
//! use the same streams and immutable fit data. An invalid or rejected
//! proposal cannot change active positions, history, forces, counters or IDs.
use super::super::edit::{DELETE, INSERT, ISOLATE, REMOVE};
use super::*;
use crate::{Edit, Frame, simulation::Decision};
use crate::{cuda::Prepared, spatial::Group};

struct Plan {
    n: usize,
    id: Option<i64>,
}

impl Arrays {
    fn fits_atoms(&self, n: usize) -> bool {
        self.atom.len() >= n
            && self.packed.len() >= n
            && self.order.len() > n
            && self.p.len() >= n
            && self.v.len() >= n
            && self.f.len() >= n
            && self.reference.len() >= n
            && self.degree.len() >= n
            && self.site.len() >= n
            && self.kinetic.len() >= n
            && self
                .slabs
                .as_ref()
                .is_none_or(|b| b.len() >= force::slabs::size(n))
    }
}

impl Resident {
    pub fn max_force(&self) -> Result<f64> {
        let r = &self.ranks[0];
        // SAFETY: One block reduces complete rows into one output.
        unsafe {
            r.code.peak(
                &r.stream,
                grid(1, reduction::PEAK_THREADS),
                r.addr(),
                self.data.peak.cu_deviceptr(),
                0,
                0,
            )?;
        }
        read(&r.stream, &self.data.peak)
    }

    pub fn selected_system(&self, group: &Group) -> Result<System> {
        let query = Prepared::group(self, group, false)?;
        let tx = self.plan(ISOLATE, query.as_ref().unwrap().mask_address(), 0, 0, false)?;
        let r = &self.ranks[0];
        // SAFETY: The survivor map is ordered and tx.n <= n. A separate
        // readback buffer keeps output independent of candidate state.
        unsafe {
            r.code.pack_rows(
                &r.stream,
                grid(tx.n, 128),
                r.addr(),
                self.data.packed.cu_deviceptr(),
            )?;
        }
        let rows = prefix(&r.stream, &self.data.packed, tx.n)?;
        let cell = prefix(&r.stream, &self.data.cell, 1)?[0];
        Ok(System {
            cell: crate::Cell::prepared(cell.h, cell.inv, cell.volume),
            species: rows
                .iter()
                .map(|r| self.symbols[r.species].clone())
                .collect(),
            ids: rows.iter().map(|r| r.id).collect(),
            masses: rows.iter().map(|r| r.mass).collect(),
            positions: rows.iter().map(|r| r.p).collect(),
            velocities: rows.iter().map(|r| r.v).collect(),
        })
    }

    fn alternate(&self, n: usize) -> Result<Box<Self>> {
        let cap = n.saturating_add(n.div_ceil(4)).max(8);
        let mut ranks = Vec::with_capacity(self.ranks.len());
        for (i, live) in self.ranks.iter().enumerate() {
            let width = cap.div_ceil(self.ranks.len());
            let mut r = Rank::allocate(&live.code, live.stream.clone(), 0, width, live.stride)?;
            r.pair = live.pair.clone();
            if let Some(fit) = &live.fit {
                r.fit = Some(fit.fork(&r.stream, width, live.stride)?);
            }
            r.begin = i * n / self.ranks.len();
            r.end = (i + 1) * n / self.ranks.len();
            ranks.push(r);
        }
        let tables = ranks.iter().map(Rank::addr).collect::<Vec<_>>();
        let data = Arrays::new(
            &ranks[0].stream,
            self.data.source.clone(),
            self.data.shifts.clone(),
            [[0.; 3]; 3],
            cap,
            &tables,
            force::slabs::useful(cap, self.options.skin, ranks[0].fit.is_some()),
        )?;
        Ok(Box::new(Self {
            graphs: Default::default(),
            trajectory: self.trajectory,
            edits: self.edits,
            storage_revision: self.storage_revision,
            results: self.results,
            scratch: RefCell::new(None),
            isolation: RefCell::new(None),
            placement: None,
            events: None,
            ranks,
            data,
            model: self.model,
            n,
            options: self.options,
            step: self.step,
            observed: Need::Forces,
            driven: self.driven,
            feedback: None,
            device_target: self.device_target,
            target_need: self.target_need,
            symbols: self.symbols.clone(),
            host: Snapshot::new(),
            forces: Snapshot::new(),
            observation: Readbacks::default(),
        }))
    }

    fn plan(&self, op: u32, mask: u64, t: u64, guard: u32, id: bool) -> Result<Plan> {
        let r = &self.ranks[0];
        // SAFETY: One lane owns the proposal. Remove/isolate masks have
        // exactly n bytes in the primary context. Other operations ignore it.
        unsafe {
            r.code
                .plan_change(&r.stream, grid(1, 1), r.addr(), op, mask, t, guard)?;
        }
        let tx = read_plan(&r.stream, &self.data.change, id)?;
        match tx.error {
            1 => return invalid("exhausted positive atom IDs"),
            2 => {
                let missing = if id {
                    tx.id
                } else {
                    read_plan(&r.stream, &self.data.change, true)?.id
                };
                return invalid(format!("no atom with ID {missing}"));
            }
            _ => {}
        }
        if tx.n == 0 && op != ISOLATE {
            return invalid("cannot delete the last atom");
        }
        if tx.n > i32::MAX as u32 {
            return invalid("CUDA atom count exceeds the supported range");
        }
        Ok(Plan {
            n: tx.n as usize,
            id: id.then_some(tx.id),
        })
    }

    fn evaluate_candidate(
        &self,
        slot: &mut Option<Box<Self>>,
        op: u32,
        n: usize,
        need: Need,
    ) -> Result<()> {
        let count = self.ranks.len();
        let replace = slot.as_ref().is_none_or(|s| {
            !s.data.fits_atoms(n)
                || s.ranks.iter().enumerate().any(|(i, r)| {
                    let rows = (i + 1) * n / count - i * n / count;
                    let edges = rows * r.stride;
                    edges > r.edges.len()
                        || edges > r.large_images.len()
                        || r.exchange.as_ref().is_some_and(|b| b.len() < edges)
                        || r.fit.as_ref().is_some_and(|fit| !fit.fits_rows(rows))
                })
        });
        // Never expose partially resized storage to another edit. On a
        // failed allocation, transfer or force the candidate drops here,
        // with the active trajectory and all its views still intact.
        let mut trial = if replace {
            *slot = None;
            let mut fresh = self.alternate(n)?;
            fresh.tables()?;
            fresh
        } else {
            let mut cached = slot.take().unwrap();
            cached.check_links()?;
            // Only completed transactions can be cached. Error flags
            // are clear, and each table still names the same allocations.
            // Launch arguments suffice to update the three changing fields.
            if cached.n != n {
                for (i, r) in cached.ranks.iter_mut().enumerate() {
                    r.begin = i * n / count;
                    r.end = (i + 1) * n / count;
                    // SAFETY: One owner in the rank stream. Peer reads
                    // of this table are ordered by the fork and join.
                    unsafe {
                        r.code
                            .change_extent(&r.stream, grid(1, 1), r.addr(), n, r.begin, r.end)?;
                    }
                }
            }
            cached
        };
        trial.n = n;
        trial.edits = self.edits + 1;
        trial.results = self.results;
        trial.options = self.options;
        trial.step = self.step;
        trial.driven = self.driven;
        trial.device_target = self.device_target;
        trial.target_need = self.target_need;
        trial.symbols.clone_from(&self.symbols);
        // The scratch trajectory may hold a prior trial of the same
        // length with different species, atom IDs or row order.
        trial.host = Snapshot::new();
        trial.forces = Snapshot::new();
        trial.observation = Readbacks::default();
        let root = &trial.ranks[0];
        // SAFETY: Source and destination never alias. The completed plan
        // supplies a stable survivor map and both tables outlive the stream.
        unsafe {
            root.code.copy_rows(
                &root.stream,
                grid(n, 128),
                root.addr(),
                self.ranks[0].addr(),
                op,
            )?;
            if root.fit.is_some() && op == INSERT {
                root.code
                    .nep_check(&root.stream, grid(n, 128), root.addr())?;
            }
        }
        trial.evaluate(need, false)?;
        trial.complete(trial.options.sampling, Some(need))?;
        trial.observed = need;
        *slot = Some(trial);
        Ok(())
    }

    pub(super) fn species(&self, name: &str) -> Result<(usize, Option<String>)> {
        if name.is_empty() || name.contains(char::is_whitespace) {
            return invalid("atom species must be a nonempty word");
        }
        match self.symbols.iter().position(|s| s == name) {
            Some(i) => Ok((i, None)),
            None if self.model.family == 2 => {
                invalid(format!("element {name:?} missing in NEP4 model"))
            }
            None => Ok((self.symbols.len(), Some(name.to_owned()))),
        }
    }

    pub fn edit(
        &mut self,
        edit: Edit,
        need: Need,
        decide: Option<Decision<'_>>,
    ) -> Result<Option<i64>> {
        let (op, input, addition) = match edit {
            Edit::Insert(a) => {
                let (species, addition) = self.species(&a.species)?;
                (
                    INSERT,
                    Input {
                        p: a.position,
                        v: a.velocity,
                        mass: a.mass,
                        id: 0,
                        species,
                    },
                    addition,
                )
            }
            Edit::Delete(id) => (
                DELETE,
                Input {
                    id,
                    ..Input::default()
                },
                None,
            ),
        };
        self.data
            .input
            .copy_from_host(&self.ranks[0].stream, &[input])?;
        self.commit(op, 0, need, decide, addition, true)
    }

    pub fn remove(&mut self, group: &Group, need: Need) -> Result<usize> {
        let slot = Prepared::group(self, group, false)?;
        let n = self.n;
        self.commit(
            REMOVE,
            slot.as_ref().unwrap().mask_address(),
            need,
            None,
            None,
            false,
        )?;
        Ok(n - self.n)
    }

    pub(super) fn commit(
        &mut self,
        op: u32,
        mask: u64,
        need: Need,
        decide: Option<Decision<'_>>,
        addition: Option<String>,
        report_id: bool,
    ) -> Result<Option<i64>> {
        let tx = self.plan(op, mask, 0, 0, report_id)?;
        if tx.n == self.n {
            return Ok(None);
        }
        let eval = if decide.is_some() {
            Need::Full
        } else {
            need.max(self.target_need)
        };
        {
            let mut slot = self.scratch.borrow_mut();
            self.evaluate_candidate(&mut slot, op, tx.n, eval)?;
            let trial = slot.as_mut().unwrap();
            if let Some(name) = addition {
                trial.symbols.push(name);
            }
            if let Some(accept) = decide {
                let keep = match accept {
                    Decision::Callback(f) => f(Frame {
                        sample: trial.sample()?.unwrap(),
                        system: trial.system()?,
                        forces: trial.forces()?,
                    }),
                    Decision::Device(test) => test.evaluate(trial)?,
                    Decision::Predicate(_) => unreachable!("host expression on CUDA"),
                };
                if !keep {
                    return Ok(None);
                }
            }
            self.graphs = Default::default();
            if let Some(f) = self.feedback.as_mut() {
                f.adapt(trial)?;
            }
            trial.observed = need;
        }
        let mut trial = self.scratch.get_mut().take().unwrap();
        // The isolated workspace shares immutable parameters and the
        // primary stream. Keep just one across both sets of edit buffers.
        std::mem::swap(&mut self.isolation, &mut trial.isolation);
        std::mem::swap(&mut self.placement, &mut trial.placement);
        std::mem::swap(&mut self.events, &mut trial.events);
        std::mem::swap(&mut self.feedback, &mut trial.feedback);
        std::mem::swap(self, &mut trial);
        *self.scratch.get_mut() = Some(trial);
        Ok(tx.id)
    }
}
