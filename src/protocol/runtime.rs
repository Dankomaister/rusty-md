//! Boundary interpreter. Only the compiled segment request crosses into MD.
use super::{schedule::Schedule, *};
use std::io::BufWriter;

fn prepare<'a>(
    protocol: &'a Protocol,
    md: Simulation,
    out: &'a mut dyn Write,
) -> (Engine<'a>, Environment) {
    let engine = Engine {
        md,
        insertions: BTreeMap::new(),
        paths: &protocol.files,
        files: BTreeMap::new(),
        row: Vec::new(),
        out,
    };
    let env = Environment {
        #[cfg(feature = "cuda")]
        device: Default::default(),
        vars: vec![Number::Int(0); protocol.variables],
        groups: vec![None; protocol.groups],
        regions: vec![None; protocol.regions],
        results: vec![None; protocol.results],
    };
    (engine, env)
}

// A leading target expression can use the actual initial kinetic state,
// energy or virial. Stop before control flow, events, edits or any MD.
pub(super) fn check_initial(protocol: &Protocol, md: Simulation) -> Result<()> {
    let mut sink = std::io::sink();
    let (mut engine, mut env) = prepare(protocol, md, &mut sink);
    let mut schedule = Schedule::default();
    for stmt in &protocol.code {
        if !matches!(
            stmt.instruction,
            Instruction::Store(..)
                | Instruction::Switch(_)
                | Instruction::Group(..)
                | Instruction::Region(..)
        ) {
            break;
        }
        engine
            .execute(stmt, &mut env, &mut schedule)
            .map_err(|e| stmt.at.annotate(e))?;
    }
    Ok(())
}

pub(super) fn execute(
    protocol: &Protocol,
    md: Simulation,
    out: &mut dyn Write,
    export: bool,
) -> Result<Run> {
    let (mut engine, mut env) = prepare(protocol, md, out);
    engine.block(&protocol.code, &mut env, &mut Schedule::default())?;
    for (path, (at, file)) in &mut engine.files {
        file.flush()
            .map_err(|e| at.error(format!("{}: {e}", path.display())))?;
    }
    engine.out.flush()?;
    let mut readings = BTreeMap::new();
    if !export {
        return Ok(Run {
            simulation: engine.md,
            readings,
        });
    }
    for (name, &slot) in &protocol.exports {
        let Some(result) = env.results[slot].as_ref() else {
            continue;
        };
        #[cfg(feature = "cuda")]
        if let Some(g) = engine.md.gpu() {
            if let Some(data) = result.device.as_ref().unwrap().read(g)? {
                readings.insert(name.clone(), data);
            }
            continue;
        }
        if let Some(data) = result.track.borrow().reading() {
            readings.insert(name.clone(), data.clone());
        }
    }
    Ok(Run {
        simulation: engine.md,
        readings,
    })
}

struct Engine<'a> {
    md: Simulation,
    insertions: BTreeMap<u64, u64>,
    paths: &'a files::Files,
    files: files::Writers,
    row: Vec<u8>,
    out: &'a mut dyn Write,
}

#[derive(PartialEq)]
enum Flow {
    Next,
    Break,
    Continue,
}

impl Engine<'_> {
    fn context<'a>(&'a self, env: &'a Environment) -> Context<'a> {
        Context {
            subset: None,
            env,
            md: &self.md,
        }
    }

    fn block(
        &mut self,
        code: &Block,
        env: &mut Environment,
        schedule: &mut Schedule,
    ) -> Result<Flow> {
        for stmt in code {
            let flow = self
                .execute(stmt, env, schedule)
                .map_err(|e| stmt.at.annotate(e))?;
            if flow != Flow::Next {
                return Ok(flow);
            }
        }
        Ok(Flow::Next)
    }

    fn local(
        &mut self,
        body: &Block,
        env: &mut Environment,
        schedule: &mut Schedule,
    ) -> Result<Flow> {
        let flow = self.block(body, env, schedule)?;
        // These declarations have unique lexical slots. Drop their local
        // handles on break and continue too. Scheduled captures own theirs.
        for stmt in body {
            match stmt.instruction {
                Instruction::Define(slot, ..) => env.results[slot] = None,
                Instruction::Region(slot, ..) => env.regions[slot] = None,
                Instruction::Group(slot, ..) => env.groups[slot] = None,
                _ => (),
            }
        }
        Ok(flow)
    }

    fn execute(
        &mut self,
        stmt: &Statement,
        env: &mut Environment,
        schedule: &mut Schedule,
    ) -> Result<Flow> {
        use Instruction::*;
        #[cfg(feature = "cuda")]
        if matches!(&stmt.instruction, Group(..) | Region(..) | Define(..)) {
            env.device.invalidate();
        }

        let ctx = Context {
            env,
            md: &self.md,
            subset: None,
        };
        match &stmt.instruction {
            Region(slot, def) => {
                env.regions[*slot] = Some(def.bind(&ctx)?);
            }
            Group(slot, predicate, dynamic) => {
                let group = predicate.bind(&ctx)?;
                env.groups[*slot] = Some(if *dynamic {
                    group
                } else {
                    group.capture(self.md.spatial()?)?
                });
            }
            Switch(bath) => {
                match bath {
                    Bath::Fixed(ensemble) => self.md.set_ensemble(*ensemble)?,
                    Bath::Ramp {
                        start,
                        end,
                        duration,
                    } => {
                        self.md.set_ensemble(*start)?;
                        self.md.set_temperature_ramp(*end, *duration)?;
                    }
                    Bath::Function { thermostat, value } => {
                        let step = self.md.step();
                        #[cfg(feature = "cuda")]
                        if self.md.gpu().is_some() {
                            let formula = value.device(&ctx);
                            let at = stmt.at;
                            self.md
                                .gpu_mut()
                                .unwrap()
                                .prescribe(
                                    formula,
                                    value.need(),
                                    Some(thermostat.at(1.)),
                                    !value.fixed_when_captured(),
                                    Some(format!("{}:{}: ", at.line, at.column)),
                                )
                                .map_err(|e| Error(format!("{e} at step {step}")))?;
                            return Ok(Flow::Next);
                        }
                        // Ordinary values, including loop indices, are
                        // captured once. Only live dependencies need the
                        // driven integrator or a compiled callback.
                        let target = (!value.fixed_when_captured()).then(|| value.target(&ctx));
                        let init = value.eval(&ctx).map(|x| thermostat.at(x.float()));
                        init.and_then(|ensemble| self.md.set_ensemble(ensemble))
                            .map_err(|e| Error(format!("{e} at step {step}")))?;
                        if let Some(target) = target {
                            let at = stmt.at;
                            self.md.program_temperature(
                                value.need(),
                                Some(format!("{}:{}: ", at.line, at.column)),
                                move |frame| target(&frame).map(Number::float),
                            )?;
                        }
                    }
                }
            }
            Store(slot, expr) => {
                #[cfg(feature = "cuda")]
                if let Some(g) = self.md.gpu() {
                    let result = crate::cuda::Publication::new(g)?;
                    expr.publish(g, &ctx, None, &result)?;
                    env.device.set(*slot, result);
                    return Ok(Flow::Next);
                }
                env.vars[*slot] = expr.eval(&ctx)?;
            }
            Run(duration) => {
                let target = duration.target(&ctx)?;
                while self.md.step() < target {
                    let stop = schedule.boundary(target);
                    let end = if stop == target {
                        stmt.after
                    } else {
                        Need::Forces
                    };
                    let need = schedule.prepare(stop, end)?;
                    #[cfg(feature = "cuda")]
                    if schedule.defer(&self.md, stop, need)? && stop < target {
                        continue;
                    }
                    #[cfg(feature = "cuda")]
                    if schedule.queue.pending() {
                        self.md
                            .sampled_segment(stop, need, &mut schedule.queue)
                            .map_err(|e| match schedule.queue.failed {
                                Some(i) => schedule.events[i].at.annotate(e),
                                None => e,
                            })?;
                    } else {
                        self.md.segment(stop - self.md.step(), Some(need))?;
                    }
                    #[cfg(not(feature = "cuda"))]
                    self.md.segment(stop - self.md.step(), Some(need))?;
                    for (event, after) in schedule.ready() {
                        self.perform(&event.action, &event.env, event.at, after)
                            .map_err(|e| event.at.annotate(e))?;
                    }
                }
            }
            Define(slot, calc, selection, period) => {
                let group = selection.map(|h| env.group(h).clone());
                let track = match calc {
                    Calculation::Scientific(a) => Track::Measurement(if let Some(g) = group {
                        Measurement::for_group(*a, &self.md, g)?
                    } else {
                        Measurement::new(*a, &self.md)?
                    }),
                    Calculation::Value(x) => Track::Value {
                        expr: x.clone(),
                        group,
                        last: None,
                    },
                };
                #[cfg(feature = "cuda")]
                let device = match &track {
                    Track::Measurement(m) => m.publication(),
                    Track::Value { .. } => self
                        .md
                        .gpu()
                        .map(crate::cuda::Publication::new)
                        .transpose()?,
                };
                env.results[*slot] = Some(Rc::new(Computation {
                    #[cfg(feature = "cuda")]
                    device,
                    track: RefCell::new(track),
                    watch: RefCell::default(),
                }));
                let action = Action::Sample(*slot, calc.need(*selection));
                self.dispatch(&action, period, stmt, env, schedule)?;
            }
            Act(action, period) => self.dispatch(action, period, stmt, env, schedule)?,
            If(condition, yes, no) => {
                let body = if condition.eval(&ctx)?.truth() {
                    yes
                } else {
                    no
                };
                return self.local(body, env, schedule);
            }
            While(condition, body) => {
                while condition.eval(&self.context(env))?.truth() {
                    if self.local(body, env, schedule)? == Flow::Break {
                        break;
                    }
                }
            }
            For {
                index,
                start,
                stop,
                stride,
                inclusive,
                body,
            } => {
                let mut i: i128 = start.eval(&ctx)?.integer("loop start")?;
                let end: i128 = stop.eval(&ctx)?.integer("loop end")?;
                let by: i128 = stride.eval(&ctx)?.integer("loop stride")?;
                if by == 0 {
                    return invalid("loop stride must be nonzero");
                }
                while (if by > 0 { i < end } else { i > end }) || (*inclusive && i == end) {
                    #[cfg(feature = "cuda")]
                    env.device.invalidate();
                    env.vars[*index] = Number::Int(i);
                    if self.local(body, env, schedule)? == Flow::Break {
                        break;
                    }
                    let Some(next) = i.checked_add(by) else { break };
                    i = next;
                }
            }
            Break => return Ok(Flow::Break),
            Continue => return Ok(Flow::Continue),
        }
        Ok(Flow::Next)
    }

    fn dispatch(
        &mut self,
        action: &Action,
        period: &Option<Length>,
        stmt: &Statement,
        env: &Environment,
        schedule: &mut Schedule,
    ) -> Result<()> {
        if let Some(len) = period {
            let ctx = self.context(env);
            schedule.register(action.clone(), stmt.at, len.interval(&ctx)?, &ctx);
            Ok(())
        } else {
            self.perform(action, env, stmt.at, stmt.after)
        }
    }

    fn perform(&mut self, action: &Action, env: &Environment, at: At, after: Need) -> Result<()> {
        let ctx = Context {
            subset: None,
            env,
            md: &self.md,
        };
        match action {
            Action::Sample(slot, _) => {
                let result = env.result(*slot);
                let mut track = result.track.borrow_mut();
                #[cfg(feature = "cuda")]
                if let Some(g) = self.md.gpu() {
                    match &mut *track {
                        Track::Measurement(m) => m.update_device(g)?,
                        Track::Value { expr, group, .. } => {
                            expr.publish(g, &ctx, group.as_ref(), result.device.as_ref().unwrap())?
                        }
                    }
                    self.md.published();
                    return Ok(());
                }
                match &mut *track {
                    Track::Value { expr, group, last } => {
                        let subset = group
                            .as_ref()
                            .map(|g| self.md.subset(g, expr.inputs.fields))
                            .transpose()?;
                        let scoped = Context {
                            subset: subset.as_ref(),
                            ..ctx
                        };
                        let value = expr.eval(&scoped)?;
                        let population = scoped.count();
                        let samples = last.as_ref().map_or(1, |r| r.samples + 1);
                        let r = last.get_or_insert_with(|| Reading {
                            samples: 0,
                            time: 0.,
                            lag: 0.,
                            atoms: 0,
                            values: vec![0.],
                            integer: None,
                        });
                        r.integer = match value {
                            Number::Int(i) => Some(i),
                            Number::Real(_) => None,
                        };
                        r.values[0] = value.float();
                        r.samples = samples;
                        r.time = self.md.time();
                        r.atoms = population;
                    }
                    Track::Measurement(m) => {
                        m.sample(&self.md)?;
                    }
                }
                if let Some(watch) = result.watch.borrow().upgrade() {
                    self.md.published();
                    let mut reading = watch.lock().unwrap();
                    let latest = track.reading().unwrap();
                    match reading.as_mut() {
                        Some(r) => r.clone_from(latest),
                        None => *reading = Some(latest.clone()),
                    }
                }
            }
            Action::Write(format, dest) => {
                let open = destination(self.paths, &mut self.files, &mut *self.out, dest, at);
                let group = dest.group.map(|h| env.group(h));
                #[cfg(feature = "cuda")]
                if let Some(g) = self.md.gpu() {
                    let stream = match format {
                        Format::Print(_) | Format::Thermo => {
                            env.device.render(&ctx, at, format, group, &mut self.row)?;
                            let stream = open()?;
                            stream.write_all(&self.row)?;
                            stream
                        }
                        Format::Xyz => {
                            let selected;
                            let system = if let Some(group) = group {
                                selected = g.selected_system(group)?;
                                &selected
                            } else {
                                g.system()?
                            };
                            system.write_frame(
                                open,
                                Some((self.md.step(), self.md.time())),
                                None,
                            )?
                        }
                        Format::Result(..) => write(format, &ctx, &mut self.row, open)?,
                    };
                    if dest.flush {
                        stream.flush()?;
                    }
                    return Ok(());
                }
                let subset = group
                    .map(|g| self.md.subset(g, format.inputs().fields))
                    .transpose()?;
                let scoped = Context {
                    subset: subset.as_ref(),
                    ..ctx
                };
                let writer = write(format, &scoped, &mut self.row, open)?;
                if dest.flush {
                    writer.flush()?;
                }
            }
            Action::Modify(change) => {
                #[cfg(feature = "cuda")]
                if ctx.md.gpu().is_some() && !matches!(change, Change::DeleteGroup(_)) {
                    let mut program = env.device.edit(&ctx, at, change)?;
                    if let Change::Random(r) = change
                        && let Some(path) = &r.log
                    {
                        let before = self.md.try_sample()?.and_then(|s| s.potential).unwrap();
                        let result = program
                            .apply(self.md.gpu_mut().unwrap(), after.max(Need::Energy), true)
                            .map(Option::unwrap);
                        self.log_placement(path, at, before, result)?;
                    } else {
                        program.apply(self.md.gpu_mut().unwrap(), after, false)?;
                    }
                    return Ok(());
                }
                let vector = |v: &[Expr; 3]| -> Result<[f64; 3]> {
                    Ok([
                        v[0].eval(&ctx)?.float(),
                        v[1].eval(&ctx)?.float(),
                        v[2].eval(&ctx)?.float(),
                    ])
                };
                let edit = match change {
                    Change::DeleteGroup(h) => {
                        self.md.remove_group(env.group(*h), after)?;
                        return Ok(());
                    }
                    Change::Random(ins) => {
                        let placement = ins.resolve(&ctx)?;
                        let next = self
                            .insertions
                            .get(&placement.seed)
                            .copied()
                            .unwrap_or_default()
                            .checked_add(1)
                            .ok_or_else(|| Error("insertion counter overflow".into()))?;
                        if let Some(path) = &ins.log {
                            let before = self.md.sample().and_then(|s| s.potential).unwrap();
                            let result = self.md.place(&placement, next, after.max(Need::Energy));
                            self.log_placement(path, at, before, result)?;
                        } else {
                            self.md.place(&placement, next, after)?;
                        }
                        self.insertions.insert(placement.seed, next);
                        return Ok(());
                    }
                    Change::Delete(id) => Edit::Delete(id.eval(&ctx)?.integer("atom ID")?),
                    Change::Insert {
                        species,
                        position,
                        velocity,
                        mass,
                    } => Edit::Insert(Atom {
                        species: species.clone(),
                        position: vector(position)?,
                        velocity: vector(velocity)?,
                        mass: mass.eval(&ctx)?.float(),
                    }),
                };
                self.md.change(edit, after, None)?;
            }
        }
        Ok(())
    }
    fn log_placement(
        &mut self,
        path: &PathBuf,
        at: At,
        before: f64,
        result: Result<crate::spatial::Placement>,
    ) -> Result<()> {
        let md = &self.md;
        let (step, time) = (md.step(), md.time());
        let peak = if result.is_ok() { md.max_force()? } else { 0. };
        let after = if result.is_ok() {
            md.try_sample()?.and_then(|s| s.potential)
        } else {
            None
        };
        // Both success and failure are intentional log records.
        let log = writer(self.paths, &mut self.files, path, at)?;
        match &result {
            Ok(p) => {
                let after = after.unwrap();
                write!(log, "accepted {step} {time} {} {}", p.id, p.attempts)?;
                if let Some(([x, y, z], r)) = p.sphere {
                    write!(log, " {x} {y} {z} {r}")?;
                } else {
                    write!(log, " - - - -")?;
                }
                for v in p.position.into_iter().chain(p.velocity) {
                    write!(log, " {v}")?;
                }
                write!(log, " {before} {after} {peak}")?;
                for d in &p.closest {
                    if let Some(v) = d {
                        write!(log, " {v}")?;
                    } else {
                        write!(log, " -")?;
                    }
                }
                writeln!(log)?;
            }
            Err(e) => writeln!(log, "failed {step} {time} {e}")?,
        }
        log.flush()?;
        result?;
        Ok(())
    }
}

fn destination<'a>(
    paths: &'a files::Files,
    files: &'a mut files::Writers,
    out: &'a mut dyn Write,
    dest: &'a Destination,
    at: At,
) -> impl FnOnce() -> Result<&'a mut dyn Write> + 'a {
    move || match &dest.path {
        Some(path) => writer(paths, files, path, at),
        None => Ok(out),
    }
}

fn writer<'a>(
    paths: &files::Files,
    files: &'a mut files::Writers,
    path: &PathBuf,
    at: At,
) -> Result<&'a mut dyn Write> {
    if !files.contains_key(path) {
        let file = paths.open(path, files)?;
        files.insert(path.clone(), (at, BufWriter::new(file)));
    }
    Ok(&mut files.get_mut(path).unwrap().1)
}

// Opening a destination can destroy an existing file. Finish the fallible
// evaluation first, even for an already open stream. Stage just one print
// row. Large RDF tables and XYZ frames can stream after validation.
fn write<'a>(
    format: &Format,
    ctx: &Context<'_>,
    row: &mut Vec<u8>,
    open: impl FnOnce() -> Result<&'a mut dyn Write>,
) -> Result<&'a mut dyn Write> {
    let md = ctx.md;
    let out;
    match format {
        Format::Xyz => {
            return md
                .try_system()?
                .write_frame(open, Some((md.step(), md.time())), ctx.mask());
        }
        Format::Thermo => {
            let s = ctx
                .sample()?
                .ok_or_else(|| Error("missing thermodynamic sample".into()))?;
            let u = s
                .potential
                .ok_or_else(|| Error("missing potential energy".into()))?;
            let total = u + s.kinetic;
            // Validate the entire record before opening the destination.
            // Even two finite energies can have an unrepresentable sum.
            for value in [s.time, s.temperature, s.kinetic, u, total] {
                Number::real(value)?;
            }
            out = open()?;
            writeln!(
                out,
                "{} {} {} {} {} {} {}",
                s.step,
                s.time,
                ctx.count(),
                s.temperature,
                s.kinetic,
                u,
                total
            )?;
        }
        Format::Result(slot, name) => {
            let data = ctx.env.result(*slot).track.borrow();
            #[cfg(feature = "cuda")]
            let device = if let Some(g) = md.gpu() {
                ctx.env.result(*slot).device.as_ref().unwrap().read(g)?
            } else {
                None
            };
            let reading = data.reading();
            #[cfg(feature = "cuda")]
            let reading = device.as_ref().or(reading);
            let r = reading.ok_or_else(|| Error(format!("{name} has no sample yet")))?;
            out = open()?;
            let prefix = |out: &mut dyn Write| {
                write!(
                    out,
                    "{} {} {name} {} {} {} {}",
                    md.step(),
                    md.time(),
                    r.samples,
                    r.time,
                    r.lag,
                    r.atoms
                )
            };
            if let Track::Measurement(m) = &*data
                && let Analysis::Rdf { bins, cutoff } = m.analysis()
            {
                for (i, g) in r.values.iter().enumerate() {
                    prefix(out)?;
                    writeln!(out, " {i} {} {g}", (i as f64 + 0.5) * cutoff / bins as f64)?;
                }
            } else {
                prefix(out)?;
                writeln!(out, " {}", r.scalar())?;
            }
        }
        Format::Print(columns) => {
            row.clear();
            for (i, col) in columns.iter().enumerate() {
                if i != 0 {
                    row.push(b' ');
                }
                match col {
                    Column::Text(s) => row.extend_from_slice(s.as_bytes()),
                    Column::Numeric(expr) => write!(row, "{}", expr.eval(ctx)?)?,
                }
            }
            row.push(b'\n');
            out = open()?;
            out.write_all(row)?;
        }
    }
    Ok(out)
}
