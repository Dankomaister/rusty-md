//! Bound expressions own immutable slot references and current result
//! handles. Lowering emits straight-line scalar ranges around the masks,
//! reductions and isolated evaluations those ranges actually depend on.
use super::*;
use crate::{
    Reading,
    cuda::{analysis::Record, expr::*},
    simulation::Need,
};

#[derive(Clone)]
pub(crate) struct Publication {
    pub(in crate::cuda::program) report: Report,
    pub(in crate::cuda::program) record: Arc<Buffer<Record>>,
    pub(in crate::cuda::program) values: Arc<Buffer<f64>>,
}

impl Publication {
    pub fn new(gpu: &Resident) -> Result<Self> {
        let stream = &gpu.ranks[0].stream;
        Ok(Self {
            report: Report::Expression,
            record: Arc::new(allocation(stream, 1)?),
            values: Arc::new(allocation(stream, 1)?),
        })
    }
    pub fn read(&self, gpu: &Resident) -> Result<Option<Reading>> {
        let stream = &gpu.ranks[0].stream;
        let r = read_report(stream, &self.record, self.report)?;
        if r.samples == 0 {
            return Ok(None);
        }
        Ok(Some(Reading {
            values: match self.report {
                Report::Histogram => prefix(stream, &self.values, self.values.len())?,
                Report::Measurement | Report::Expression => vec![r.value],
            },
            samples: r.samples,
            atoms: r.atoms,
            time: r.time,
            lag: r.lag,
            integer: (r.exact != 0 && r.scalar.real == 0).then(|| r.scalar.int()),
        }))
    }
}

type Lower = dyn Fn(&mut Builder<'_>) -> Result<usize> + Send + Sync;
#[derive(Clone)]
pub(crate) struct Formula(Arc<Lower>);
impl Formula {
    pub fn new(lower: impl Fn(&mut Builder<'_>) -> Result<usize> + Send + Sync + 'static) -> Self {
        Self(Arc::new(lower))
    }
    pub fn lower(&self, b: &mut Builder<'_>) -> Result<usize> {
        (self.0)(b)
    }
    pub fn literal(x: Scalar) -> Self {
        Self::new(move |b| {
            Ok(b.emit(Op {
                code: LITERAL,
                literal: x,
                ..Op::default()
            }))
        })
    }
}

impl Builder<'_> {
    pub fn emit(&mut self, mut o: Op) -> usize {
        let slot = self.ops.len();
        o.guard = self.guard;
        // All forces are already resident even at the lowest observation
        // level. Keep the guard and scope in the original instruction.
        if o.code == FIELD && o.a == crate::protocol::expr::Field::MaxForce as usize {
            self.launches.push(Launch::Peak(slot));
        } else if let Some(Launch::Scalar(_, end)) = self.launches.last_mut() {
            *end += 1;
        } else {
            self.launches.push(Launch::Scalar(slot, slot + 1));
        }
        self.ops.push(o);
        slot
    }
    pub fn reading(&mut self, p: &Publication, kind: i128, bin: usize) -> usize {
        self.publications.push(p.clone());
        self.emit(Op {
            code: READ,
            a: p.record.cu_deviceptr() as usize,
            b: p.values.cu_deviceptr() as usize,
            c: p.values.len(),
            d: bin,
            literal: Scalar::integer(kind),
            ..Op::default()
        })
    }
    pub fn guarded(&mut self, condition: usize, positive: bool, value: &Formula) -> Result<usize> {
        let gate = self.emit(Op {
            code: if positive { TRUTH } else { NEGATE },
            a: condition,
            ..Op::default()
        });
        let old = self.guard;
        self.guard = (gate + 1) as u32;
        let result = value.lower(self);
        self.guard = old;
        result
    }
    pub fn summary(&mut self, g: &Group, moments: bool) -> Result<usize> {
        // Selection parameters always refer to the unqualified trajectory.
        let old = self.scope;
        self.scope = 0;
        let slot = self.group(g)?;
        self.scope = old;
        if !self.reduced.contains(&(slot, 0)) && !self.reduced.contains(&(slot, self.guard)) {
            self.launches.push(Launch::Reduce(slot, self.guard));
            self.reduced.push((slot, self.guard));
        }
        if moments
            && !self.centers.contains(&(slot, 0))
            && !self.centers.contains(&(slot, self.guard))
        {
            self.launches.push(Launch::Moments(slot, self.guard));
            self.centers.push((slot, self.guard));
        }
        Ok(slot)
    }
    pub fn field(&mut self, field: usize, need: Need) -> usize {
        if self.scope != 0
            && need >= Need::Energy
            && !self.isolated.contains(&0)
            && !self.isolated.contains(&self.guard)
        {
            self.launches
                .push(Launch::Isolate(self.scope - 1, self.guard));
            self.isolated.push(self.guard);
        }
        use crate::protocol::expr::Field;
        if field == Field::HasChain as usize
            || field == Field::HasVirial as usize
            || (self.scope == 0 && need > Need::Forces)
        {
            self.sensitive = true;
        }
        self.emit(Op {
            code: FIELD,
            a: field,
            b: self.visible as usize,
            c: self.scope,
            d: need as usize,
            ..Op::default()
        })
    }
    /// Stage only the requested numeric fields plus the evaluation status.
    /// This final gather never evaluates the expressions a second time.
    pub fn finish_row(mut self, fields: &[usize]) -> Result<Prepared> {
        let start = self.ops.len();
        for &a in fields {
            self.emit(Op {
                code: FORWARD,
                a,
                ..Op::default()
            });
        }
        self.emit(Op {
            code: ROW_STATUS,
            ..Op::default()
        });
        self.finish(start)
    }

    pub fn scoped(&mut self, g: &Group) -> Result<()> {
        self.scope = self.summary(g, false)? + 1;
        Ok(())
    }
}

impl Prepared {
    pub fn row(&mut self, g: &Resident, host: &mut [Scalar]) -> Result<()> {
        self.launch(g)?;
        read_into(&g.ranks[0].stream, &self.values, self.out, host)?;
        self.check_code(g, host.last().unwrap().lo as u32)
    }
    pub fn evaluate(&mut self, g: &Resident) -> Result<Scalar> {
        self.launch(g)?;
        self.check(g)?;
        Ok(read_at(&g.ranks[0].stream, &self.values, self.out, 1)?[0])
    }
    pub fn publish(&mut self, g: &Resident, p: &Publication) -> Result<()> {
        self.error.zero_async(&g.ranks[0].stream)?;
        self.commit(g, p, 0)?;
        self.check(g)
    }
    pub(in crate::cuda::program) fn commit(
        &self,
        g: &Resident,
        p: &Publication,
        sample: u32,
    ) -> Result<()> {
        let r = &g.ranks[0];
        // A scalar-only program can run in the publication warp. Programs
        // with masks, reductions or isolation retain their ordered launches.
        let (start, end) = if let [Launch::Scalar(start, end)] = self.launches[..] {
            (start, end)
        } else {
            self.enqueue(g)?;
            (0, 0)
        };
        // SAFETY: A nonempty range requires one complete warp. Only lane
        // zero publishes. The expression pins both records until completion.
        unsafe {
            r.code.publish(
                &r.stream,
                grid(1, if start < end { 32 } else { 1 }),
                r.addr(),
                self.address(),
                self.out,
                self.scope,
                p.record.cu_deviceptr(),
                p.values.cu_deviceptr(),
                sample,
                start,
                end,
            )?;
        }
        Ok(())
    }

    pub(super) fn isolate(&self, g: &Resident, slot: usize, guard: u32) -> Result<()> {
        let mask = self.masks.cu_deviceptr() + (slot * self.cap) as u64;
        let addr = g.isolated_input(mask, self.address(), guard, Need::Full)?;
        let r = &g.ranks[0];
        // SAFETY: The isolated view is valid on this stream through the
        // observation, which consumes its error and the requested scalars.
        unsafe {
            r.code
                .observation(&r.stream, grid(1, 1), addr, self.address())?;
        }
        Ok(())
    }
}

/// A trial has a full sample and a provisional species mapping. Two
/// proposals at the same step can introduce different elements in the
/// same slot. Compare the actual names before reusing a compiled mask.
pub(crate) struct TrialTest {
    formula: Formula,
    prepared: Option<Prepared>,
    symbols: Vec<String>,
}

impl TrialTest {
    pub fn new(g: &Resident, formula: Formula) -> Result<Self> {
        // Reject unsupported host dependencies before any proposal.
        formula.lower(&mut Builder::new(g))?;
        Ok(Self {
            formula,
            prepared: None,
            symbols: Vec::new(),
        })
    }

    pub fn evaluate(&mut self, g: &Resident) -> Result<bool> {
        if self.prepared.as_ref().is_none_or(|p| !p.matches(g)) || self.symbols != g.symbols {
            let mut b = Builder::new(g);
            let a = self.formula.lower(&mut b)?;
            let flag = b.emit(Op {
                code: TRUTH,
                a,
                ..Op::default()
            });
            self.prepared = Some(b.finish_row(&[flag])?);
            self.symbols.clone_from(&g.symbols);
        }
        // One read for the truth value and status. No frame readback.
        let mut row = [Scalar::default(); 2];
        self.prepared.as_mut().unwrap().row(g, &mut row)?;
        Ok(row[0].lo != 0)
    }
}
