use super::*;
use crate::{
    Vec3,
    cuda::placement::*,
    simulation::Need,
    spatial::{Geometry, Insertion, Placement},
};

pub(in crate::cuda::program) struct PlacementProgram {
    original: Option<Insertion>,
    geometry: Geometry,
    sample: Option<Buffer<SampledPoint>>,
    plan: Prepared,
    draw: Buffer<Draw>,
    output: Buffer<Outcome>,
    closest: Buffer<f64>,
    _limits: Buffer<Limit>,
    _pieces: Buffer<usize>,
    _ends: Buffer<f64>,
}

impl PlacementProgram {
    fn matches(&self, g: &Resident, s: &Insertion) -> bool {
        let Some(a) = &self.original else {
            return false;
        };
        self.plan.matches(g)
            && a.region.same(&s.region)
            && a.species == s.species
            && a.velocity == s.velocity
            && a.mass == s.mass
            && a.seed == s.seed
            && a.temperature == s.temperature
            && a.attempts == s.attempts
            && a.avoid.len() == s.avoid.len()
            && a.avoid
                .iter()
                .zip(&s.avoid)
                .all(|((g, d), (h, r))| g.identity() == h.identity() && d == r)
    }
    fn new(g: &Resident, s: &Insertion, species: usize, expressions: &[Formula]) -> Result<Self> {
        Self::build(g, &s.region, Some(s), species, expressions)
    }
    fn build(
        g: &Resident,
        geometry: &Geometry,
        s: Option<&Insertion>,
        species: usize,
        expressions: &[Formula],
    ) -> Result<Self> {
        let avoid = s.map_or(&[][..], |s| s.avoid.as_slice());
        let temperature = s.and_then(|s| s.temperature);
        let mut b = Builder::new(g);
        let mut parameters = [0; 7];
        let count = 6 + usize::from(temperature.is_some());
        let mut minima = Vec::new();
        if !expressions.is_empty() {
            assert_eq!(expressions.len(), count + avoid.len());
            for (dst, f) in parameters.iter_mut().zip(&expressions[..count]) {
                *dst = f.lower(&mut b)?;
            }
            for f in &expressions[count..] {
                minima.push(f.lower(&mut b)? + 1);
            }
        }
        let root = geometry.compile(&mut b)?;
        let resolve = b.launches.len() - 1;
        let base = if b.specs[root].code == PERIODIC {
            b.specs[root].a
        } else {
            root
        };
        let mut parts = Vec::new();
        let mut todo = vec![base];
        while let Some(k) = todo.pop() {
            let op = b.specs[k];
            if op.code == UNION {
                todo.extend([op.b, op.a]);
            } else {
                parts.push(k);
            }
            if parts.len() > 4096 {
                parts = vec![base];
                break;
            }
        }
        let mut limits = Vec::new();
        for (i, (group, min)) in avoid.iter().enumerate() {
            limits.push(Limit {
                mask: b.group(group)?,
                min: *min,
                register: minima.get(i).copied().unwrap_or(0),
            });
        }
        let stream = &g.ranks[0].stream;
        let pieces = Buffer::from_host(stream, &parts)?;
        let ends = allocation(stream, parts.len())?;
        let closest = allocation(stream, limits.len())?;
        let output = allocation(stream, 1)?;
        let limits = if limits.is_empty() {
            allocation(stream, 1)?
        } else {
            Buffer::from_host(stream, &limits)?
        };
        let draw = Buffer::from_host(
            stream,
            &[Draw {
                root,
                parameters,
                species,
                mass: s.map_or(0., |s| s.mass),
                velocity: s.map_or([0.; 3], |s| s.velocity),
                thermal: usize::from(temperature.is_some()),
                temperature: temperature.unwrap_or_default(),
                seed: s.map_or(0, |s| s.seed),
                attempts: s.map_or(0, |s| s.attempts),
                count: avoid.len(),
                limits: Array::of(&limits),
                closest: Array::of(&closest),
                out: Array::of(&output),
                pieces: Array::of(&pieces),
                ends: Array::of(&ends),
                n_pieces: parts.len(),
            }],
        )?;
        if (UNION..=COMPLEMENT).contains(&b.specs[base].code) {
            // The shape program ends with its root. Subsequent avoidance
            // groups can extend this range. The draw and its piece buffers
            // live with the plan and all consumers use the same stream.
            let Launch::Resolve {
                draw: address,
                project,
                ..
            } = &mut b.launches[resolve]
            else {
                unreachable!("geometry did not produce a shape")
            };
            *address = draw.cu_deviceptr();
            *project = true;
        }
        Ok(Self {
            original: s.cloned(),
            geometry: geometry.clone(),
            sample: if s.is_none() {
                Some(allocation(stream, 1)?)
            } else {
                None
            },
            plan: b.finish(0)?,
            draw,
            output,
            closest,
            _limits: limits,
            _pieces: pieces,
            _ends: ends,
        })
    }

    fn propose(
        &mut self,
        g: &mut Resident,
        event: Option<u64>,
        detailed: bool,
    ) -> Result<Option<Placement>> {
        self.plan.launch(g)?;
        let r = &g.ranks[0];
        if event.is_none() && g.events.is_none() {
            g.events = Some(allocation(&r.stream, 16)?);
        }
        loop {
            let (events, cap) = if event.is_some() {
                (0, 0)
            } else {
                let keys = g.events.as_ref().unwrap();
                (keys.cu_deviceptr(), keys.len())
            };
            // SAFETY: All masks and geometry belong to this program. A
            // nonzero capacity supplies a table with a length prefix. The
            // kernel never modifies it during proposal or capacity retries.
            unsafe {
                let place = if self.plan.simple {
                    LoadedModule::place_simple
                } else {
                    LoadedModule::place
                };
                let threads = g.n.min(32 * CONTACT_WARPS).next_multiple_of(32);
                place(
                    &r.code,
                    &r.stream,
                    grid(1, threads as u32),
                    r.addr(),
                    self.plan.address(),
                    self.draw.cu_deviceptr(),
                    event.unwrap_or(0),
                    events,
                    cap,
                )?;
            }
            let error = read(&r.stream, &self.plan.error)?;
            if error == MORE_EVENTS {
                extend(&r.stream, g.events.as_mut().unwrap(), cap + 1)?;
                self.plan.error.zero_async(&r.stream)?;
                continue;
            }
            if error != EXHAUSTED {
                self.plan.check_code(g, error)?;
                if !detailed {
                    return Ok(None);
                }
            }
            break;
        }
        let out = read(&r.stream, &self.output)?;
        let sphere = (out.radius > 0.).then_some((out.sphere, out.radius));
        let s = self.original.as_ref().unwrap();
        let distances = prefix(&r.stream, &self.closest, s.avoid.len())?;
        if out.accepted == 0 {
            let mut minima = Vec::with_capacity(s.avoid.len());
            for l in prefix(&r.stream, &self._limits, s.avoid.len())? {
                minima.push(if l.register == 0 {
                    l.min
                } else {
                    read_at(&r.stream, &self.plan.values, l.register - 1, 1)?[0].float()
                });
            }
            return invalid(format!(
                "failed to place {} at step {} in {} attempts ({} inside region, sphere {sphere:?}, last contacts {distances:?} A, minima {minima:?} A); check positive volume and available space",
                s.species, g.step, out.attempts, out.inside
            ));
        }
        Ok(Some(Placement {
            id: 0,
            attempts: out.accepted,
            position: out.p,
            velocity: out.v,
            sphere,
            closest: distances
                .into_iter()
                .map(|x| x.is_finite().then_some(x))
                .collect(),
        }))
    }
}

impl Resident {
    pub fn sample_region(
        &mut self,
        geometry: &Geometry,
        seed: u64,
        draw: u64,
        attempts: usize,
    ) -> Result<Vec3> {
        let mut p = match self.placement.take() {
            Some(p)
                if p.original.is_none() && p.geometry.same(geometry) && p.plan.matches(self) =>
            {
                p
            }
            _ => Box::new(PlacementProgram::build(self, geometry, None, 0, &[])?),
        };
        let r = &self.ranks[0];
        let point = p.sample.as_ref().unwrap();
        // Repeated direct draws at the same completed boundary share
        // resolved shapes, projections and live parameters. The dedicated
        // error word is clear after a successful draw. A failed one must
        // rerun setup and clear the error even at the same step.
        let stamp = (self.step, self.edits, self.results);
        if p.plan.stamp.take() != Some(stamp) {
            p.plan.launch(self)?;
        }
        // SAFETY: The sampler only uses the prepared domain. The output
        // is one fully written SampledPoint in the current context.
        unsafe {
            let sample = if p.plan.simple {
                LoadedModule::draw_region_simple
            } else {
                LoadedModule::draw_region
            };
            sample(
                &r.code,
                &r.stream,
                grid(1, 1),
                r.addr(),
                p.plan.address(),
                p.draw.cu_deviceptr(),
                seed,
                draw,
                attempts,
                point.cu_deviceptr(),
            )?;
        }
        let sampled = read(&r.stream, point)?;
        let code = sampled.error as u32;
        let result = if code == EXHAUSTED {
            invalid(format!(
                "no point in {attempts} attempts; region may be empty or have zero or very small volume"
            ))
        } else {
            p.plan.check_code(self, code).map(|_| sampled.p)
        };
        if result.is_ok() {
            p.plan.stamp = Some(stamp);
        }
        self.placement = Some(p);
        result
    }

    pub fn place(&mut self, s: &Insertion, event: u64, need: Need) -> Result<Placement> {
        let (species, addition) = self.species(&s.species)?;
        let mut program = match self.placement.take() {
            Some(p) if p.matches(self, s) => p,
            _ => Box::new(PlacementProgram::new(self, s, species, &[])?),
        };
        let proposal = program.propose(self, Some(event), true);
        self.placement = Some(program);
        let mut outcome = proposal?.unwrap();
        outcome.id = self
            .commit(crate::cuda::edit::INSERT, 0, need, None, addition, true)?
            .unwrap();
        Ok(outcome)
    }
}

enum Action {
    Row(Box<Prepared>, u32),
    Random(Box<PlacementProgram>),
}

/// An edit captures its expression graph, never a numeric snapshot of
/// a live parameter. Recompile only if size, symbols or inputs change.
pub(crate) struct ScriptEdit {
    action: Action,
    addition: Option<String>,
}

impl ScriptEdit {
    pub fn row(g: &Resident, species: Option<&str>, fields: &[Formula]) -> Result<Self> {
        use crate::cuda::{
            edit::{DELETE, INSERT},
            expr::{DELETE_ROW, FORWARD, INSERT_ROW},
        };
        let mut b = Builder::new(g);
        let values = fields
            .iter()
            .map(|x| x.lower(&mut b))
            .collect::<Result<Vec<_>>>()?;
        let (op, addition) = if let Some(name) = species {
            let (species, addition) = g.species(name)?;
            assert_eq!(values.len(), 7);
            let start = b.ops.len();
            for a in values {
                b.emit(Op {
                    code: FORWARD,
                    a,
                    ..Op::default()
                });
            }
            b.emit(Op {
                code: INSERT_ROW,
                a: start,
                b: species,
                ..Op::default()
            });
            (INSERT, addition)
        } else {
            b.emit(Op {
                code: DELETE_ROW,
                a: values[0],
                ..Op::default()
            });
            (DELETE, None)
        };
        Ok(Self {
            action: Action::Row(Box::new(b.finish(0)?), op),
            addition,
        })
    }
    pub fn random(g: &Resident, s: &Insertion, fields: &[Formula]) -> Result<Self> {
        let (species, addition) = g.species(&s.species)?;
        let p = PlacementProgram::new(g, s, species, fields)?;
        Ok(Self {
            action: Action::Random(Box::new(p)),
            addition,
        })
    }
    pub fn matches(&self, g: &Resident) -> bool {
        match &self.action {
            Action::Row(q, _) => q.matches(g),
            Action::Random(p) => p.plan.matches(g),
        }
    }
    pub fn apply(
        &mut self,
        g: &mut Resident,
        need: Need,
        detailed: bool,
    ) -> Result<Option<Placement>> {
        match &mut self.action {
            Action::Row(q, op) => {
                q.launch(g)?;
                q.check(g)?;
                g.commit(*op, 0, need, None, self.addition.clone(), false)?;
                Ok(None)
            }
            Action::Random(p) => {
                let mut out = p.propose(g, None, detailed)?;
                let id = g.commit(
                    crate::cuda::edit::INSERT,
                    0,
                    need,
                    None,
                    self.addition.clone(),
                    detailed,
                )?;
                if let Some(record) = &mut out {
                    record.id = id.unwrap();
                }
                let r = &g.ranks[0];
                // SAFETY: The accepted slot was checked by place. Both
                // allocations survive the transaction on this same stream.
                unsafe {
                    r.code.commit_event(
                        &r.stream,
                        grid(1, 1),
                        g.events.as_ref().unwrap().cu_deviceptr(),
                        p.output.cu_deviceptr(),
                    )?;
                }
                Ok(out)
            }
        }
    }
}
