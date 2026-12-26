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
        tracks: Vec::new(),
        watches: BTreeMap::new(),
        paths: &protocol.files,
        files: BTreeMap::new(),
        out,
    };
    let env = Environment {
        vars: vec![Number::Int(0); protocol.variables],
        results: vec![usize::MAX; protocol.results],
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
            Instruction::Store(..) | Instruction::Switch(_)
        ) {
            break;
        }
        engine
            .execute(stmt, &mut env, &mut schedule)
            .map_err(|e| stmt.at.annotate(e))?;
    }
    Ok(())
}

pub(super) fn execute(protocol: &Protocol, md: Simulation, out: &mut dyn Write) -> Result<Run> {
    let (mut engine, mut env) = prepare(protocol, md, out);
    engine.block(&protocol.code, &mut env, &mut Schedule::default())?;
    for (path, (at, file)) in &mut engine.files {
        file.flush()
            .map_err(|e| at.error(format!("{}: {e}", path.display())))?;
    }
    engine.out.flush()?;
    let readings = protocol
        .exports
        .iter()
        .filter_map(|(name, &slot)| {
            let reading = engine.tracks.get(env.results[slot])?.reading()?;
            Some((name.clone(), reading.clone()))
        })
        .collect();
    Ok(Run {
        simulation: engine.md,
        readings,
    })
}

struct Engine<'a> {
    md: Simulation,
    tracks: Vec<Track>,
    watches: expr::Watches,
    paths: &'a files::Files,
    files: files::Writers,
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
            env,
            md: &self.md,
            tracks: &self.tracks,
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

    fn execute(
        &mut self,
        stmt: &Statement,
        env: &mut Environment,
        schedule: &mut Schedule,
    ) -> Result<Flow> {
        use Instruction::*;
        let ctx = self.context(env);
        match &stmt.instruction {
            Switch(bath) => {
                let mut watches = expr::Watches::new();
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
                        // Ordinary values, including loop indices, are
                        // captured once. Only live dependencies need the
                        // driven integrator or a compiled callback.
                        let target = (!value.fixed_when_captured())
                            .then(|| value.target(&ctx, &mut watches));
                        let init = value.eval(&ctx).map(|x| thermostat.at(x.float()));
                        init.and_then(|ensemble| self.md.set_ensemble(ensemble))
                            .map_err(|e| Error(format!("{e} at step {step}")))?;
                        if let Some(target) = target {
                            let at = stmt.at;
                            self.md.program_temperature(
                                value.need,
                                Some(format!("{}:{}: ", at.line, at.column)),
                                move |frame| target(&frame).map(Number::float),
                            )?;
                        }
                    }
                }
                self.watches = watches;
            }
            Store(slot, expr) => env.vars[*slot] = expr.eval(&ctx)?,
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
                    self.md
                        .segment(stop - self.md.step(), Some(need), &mut |_| {})?;
                    for (event, after) in schedule.ready() {
                        self.perform(&event.action, &event.env, event.at, after)
                            .map_err(|e| event.at.annotate(e))?;
                    }
                }
            }
            Define(slot, calc, period) => {
                let track = match calc {
                    Calculation::Scientific(a) => {
                        Track::Measurement(Measurement::new(*a, &self.md)?)
                    }
                    Calculation::Value(x) => Track::Value {
                        expr: x.clone(),
                        last: None,
                    },
                };
                // Repeated immediate declarations in a loop should retain
                // only one accumulator, unless an event captured the old one.
                let prev = env.results[*slot];
                if prev < self.tracks.len()
                    && !self.watches.contains_key(&prev)
                    && !schedule.events.iter().any(|e| e.env.results[*slot] == prev)
                {
                    self.tracks[prev] = track;
                } else {
                    env.results[*slot] = self.tracks.len();
                    self.tracks.push(track);
                }
                let action = Action::Sample(*slot, calc.need());
                self.dispatch(&action, period, stmt, env, schedule)?;
            }
            Act(action, period) => self.dispatch(action, period, stmt, env, schedule)?,
            If(condition, yes, no) => {
                let body = if condition.eval(&ctx)?.truth() {
                    yes
                } else {
                    no
                };
                return self.block(body, env, schedule);
            }
            While(condition, body) => {
                while condition.eval(&self.context(env))?.truth() {
                    if self.block(body, env, schedule)? == Flow::Break {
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
                    env.vars[*index] = Number::Int(i);
                    if self.block(body, env, schedule)? == Flow::Break {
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
            env,
            md: &self.md,
            tracks: &self.tracks,
        };
        match action {
            Action::Sample(slot, _) => {
                let index = env.results[*slot];
                match &self.tracks[index] {
                    Track::Value { expr, last } => {
                        let value = expr.eval(&ctx)?;
                        let samples = last.as_ref().map_or(1, |r| r.samples + 1);
                        let Track::Value { last, .. } = &mut self.tracks[index] else {
                            unreachable!()
                        };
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
                        r.atoms = self.md.system().ids.len();
                    }
                    Track::Measurement(_) => {
                        let Track::Measurement(m) = &mut self.tracks[index] else {
                            unreachable!()
                        };
                        m.sample(&self.md)?;
                    }
                }
                if let Some(watch) = self.watches.get(&index) {
                    let mut reading = watch.lock().unwrap();
                    let latest = self.tracks[index].reading().unwrap();
                    match reading.as_mut() {
                        Some(r) => r.clone_from(latest),
                        None => *reading = Some(latest.clone()),
                    }
                }
            }
            Action::Write(format, path) => {
                let writer: &mut dyn Write = if let Some(path) = path {
                    if !self.files.contains_key(path) {
                        let file = self.paths.open(path, &self.files)?;
                        self.files.insert(path.clone(), (at, BufWriter::new(file)));
                    }
                    &mut self.files.get_mut(path).unwrap().1
                } else {
                    self.out
                };
                write(format, writer, &ctx)?;
            }
            Action::Modify(change) => {
                let vector = |v: &[Expr; 3]| -> Result<[f64; 3]> {
                    Ok([
                        v[0].eval(&ctx)?.float(),
                        v[1].eval(&ctx)?.float(),
                        v[2].eval(&ctx)?.float(),
                    ])
                };
                let edit = match change {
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
}

fn write(format: &Format, out: &mut dyn Write, ctx: &Context<'_>) -> Result<()> {
    let md = ctx.md;
    match format {
        Format::Xyz => md.system().write_frame(out, Some((md.step(), md.time())))?,
        Format::Thermo => {
            let s = md
                .sample()
                .ok_or_else(|| Error("missing thermodynamic sample".into()))?;
            let u = s
                .potential
                .ok_or_else(|| Error("missing potential energy".into()))?;
            writeln!(
                out,
                "{} {} {} {} {} {} {}",
                s.step,
                s.time,
                md.system().ids.len(),
                s.temperature,
                s.kinetic,
                u,
                u + s.kinetic
            )?;
        }
        Format::Result(slot, name) => {
            let data = &ctx.tracks[ctx.env.results[*slot]];
            let r = data
                .reading()
                .ok_or_else(|| Error(format!("{name} has no sample yet")))?;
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
            if let Track::Measurement(m) = data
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
            for (i, col) in columns.iter().enumerate() {
                if i != 0 {
                    write!(out, " ")?;
                }
                match col {
                    Column::Text(s) => write!(out, "{s}")?,
                    Column::Numeric(expr) => write!(out, "{}", expr.eval(ctx)?)?,
                }
            }
            writeln!(out)?;
        }
    }
    Ok(())
}
