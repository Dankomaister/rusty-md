//! Forward checks for errors that can be proved without running any MD.
//! A first deadline suffices for sample availability. Never unroll a loop
//! or visit every tick of a long run while compiling.
use super::{schedule::Deadline, *};
use crate::{AtomId, system::IdSource};
use std::collections::BTreeSet;

pub(super) fn check(code: &Block, spec: &SimulationSpec, results: usize) -> Result<()> {
    Facts {
        dt: spec.dt,
        step: 0,
        ids: Some(spec.system.ids.iter().copied().collect()),
        deleted: BTreeSet::new(),
        fresh: IdSource::new(&spec.system.ids),
        calculations: vec![None; results],
        available: vec![false; results],
        first: BTreeMap::new(),
        order: 0,
    }
    .block(code)?;
    if let Some(timeline) = Timeline::block(code)
        && let Some((deadline, at, id)) = timeline.second
        && deadline <= timeline.steps
    {
        let which = id.map_or_else(|| "captured ID".into(), |x| format!("ID {x}"));
        return Err(at.error(format!("cannot delete the same {which} twice: the schedule fires at least twice and IDs are never reused")));
    }
    Ok(())
}

struct Facts<'a> {
    dt: f64,
    step: u64,
    ids: Option<BTreeSet<AtomId>>,
    deleted: BTreeSet<AtomId>,
    fresh: IdSource,
    calculations: Vec<Option<&'a Calculation>>,
    available: Vec<bool>,
    first: BTreeMap<(Deadline, usize), &'a Statement>,
    order: usize,
}

impl<'a> Facts<'a> {
    // Drop uncertain facts after state-dependent control flow. Earlier
    // events cannot reference results declared beyond this point. New
    // deadlines can still be checked relative to this boundary.
    fn forget(&mut self) {
        self.ids = None;
        self.available.fill(true);
        self.first.clear();
        self.step = 0;
    }

    fn block(&mut self, code: &'a Block) -> Result<()> {
        for stmt in code {
            self.statement(stmt).map_err(|e| stmt.at.annotate(e))?;
        }
        Ok(())
    }

    fn read(&self, x: &Expr) -> Result<()> {
        x.check_reads(&self.available, self.ids.as_ref())
    }

    fn statement(&mut self, stmt: &'a Statement) -> Result<()> {
        use Instruction::*;
        match &stmt.instruction {
            Switch(Bath::Function { value, .. }) => self.read(value)?,
            Switch(_) | Region(..) | Group(..) => (),
            Store(_, x) => self.read(x)?,
            Run(duration) => {
                self.read(&duration.value)?;
                let Some(period) = duration.fixed else {
                    self.forget();
                    return Ok(());
                };
                self.step = period
                    .deadline(self.step, 1)
                    .ok_or_else(|| Error("step counter overflow".into()))?
                    .step;
                if !(self.step as f64 * self.dt).is_finite() {
                    return invalid("trajectory time is not representable");
                }
                while self
                    .first
                    .first_key_value()
                    .is_some_and(|((d, _), _)| d.step <= self.step)
                {
                    let (_, event) = self.first.pop_first().unwrap();
                    self.perform(event).map_err(|e| event.at.annotate(e))?;
                    // Further occurrences of this edit may change membership.
                    if matches!(event.instruction, Act(Action::Modify(_), _)) {
                        self.ids = None;
                    }
                }
            }
            Define(_, _, _, period) | Act(_, period) => {
                if let Define(slot, calc, _, _) = &stmt.instruction {
                    self.calculations[*slot] = Some(calc);
                    self.available[*slot] = false;
                }
                if let Some(len) = period {
                    self.read(&len.value)?;
                    if let Some(interval) = len.fixed {
                        if let Some(d) = interval.deadline(self.step, 1) {
                            self.order += 1;
                            self.first.insert((d, self.order), stmt);
                        }
                    } else {
                        self.forget();
                    }
                } else {
                    self.perform(stmt)?;
                }
            }
            If(cond, yes, no) => {
                self.read(cond)?;
                if let Some(c) = cond.constant() {
                    self.block(if c.truth() { yes } else { no })?;
                } else {
                    self.forget();
                }
            }
            While(cond, _) => {
                self.read(cond)?;
                self.forget();
            }
            For {
                start,
                stop,
                stride,
                ..
            } => {
                for arg in [start, stop, stride] {
                    self.read(arg)?;
                }
                self.forget();
            }
            Break | Continue => unreachable!("loops are not unrolled"),
        }
        Ok(())
    }

    fn perform(&mut self, stmt: &Statement) -> Result<()> {
        use Instruction::{Act, Define};
        match &stmt.instruction {
            Define(slot, _, _, _) | Act(Action::Sample(slot, _), _) => {
                match self.calculations[*slot].unwrap() {
                    Calculation::Value(x) => self.read(x)?,
                    Calculation::Scientific(Analysis::Rdf { .. })
                        if self.ids.as_ref().is_some_and(|ids| ids.len() < 2) =>
                    {
                        return invalid("RDF needs at least two atoms");
                    }
                    _ => {}
                }
                self.available[*slot] = true;
            }
            Act(
                Action::Modify(Change::Insert {
                    position,
                    velocity,
                    mass,
                    ..
                }),
                _,
            ) => {
                for x in position.iter().chain(velocity).chain([mass]) {
                    self.read(x)?;
                }
                if let Some(ids) = &mut self.ids {
                    ids.insert(self.fresh.peek()?);
                    self.fresh.consume();
                }
            }
            Act(Action::Modify(Change::DeleteGroup(_)), _) => self.ids = None,
            Act(Action::Modify(Change::Random(ins)), _) => {
                for x in ins.parameters() {
                    self.read(x)?;
                }
                if let Some(ids) = &mut self.ids {
                    ids.insert(self.fresh.peek()?);
                    self.fresh.consume();
                }
            }
            Act(Action::Modify(Change::Delete(x)), _) => {
                self.read(x)?;
                if self.ids.as_ref().is_some_and(|ids| ids.len() == 1) {
                    return invalid("cannot delete the last atom");
                }
                if let Some(n) = x.constant() {
                    let id = n.integer::<AtomId>("atom ID")?;
                    if !self.deleted.insert(id)
                        || self.ids.as_mut().is_some_and(|ids| !ids.remove(&id))
                    {
                        return invalid(format!("no atom with ID {id}"));
                    }
                } else {
                    self.ids = None;
                }
            }
            Act(Action::Write(Format::Result(slot, name), _), _) if !self.available[*slot] => {
                return invalid(format!("{name} has no sample yet"));
            }
            Act(Action::Write(Format::Print(columns), _), _) => {
                for column in columns {
                    if let Column::Numeric(x) = column {
                        self.read(x)?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

// A lower bound on elapsed steps and the earliest guaranteed second
// firing of a fixed deletion, both relative to block entry. Unknown
// durations add zero. Losing membership facts cannot make an ID reusable.
// This takes one pass regardless of run length or constant loop bounds.
#[derive(Default)]
struct Timeline {
    steps: u128,
    second: Option<(u128, At, Option<Number>)>,
}

impl Timeline {
    fn append(&mut self, other: Self) {
        if let Some((delta, at, id)) = other.second {
            let when = self.steps.saturating_add(delta);
            if self.second.is_none_or(|(d, _, _)| when < d) {
                self.second = Some((when, at, id));
            }
        }
        self.steps = self.steps.saturating_add(other.steps);
    }

    fn block(code: &Block) -> Option<Self> {
        use Instruction::*;
        let mut path = Self::default();
        for stmt in code {
            match &stmt.instruction {
                Run(len) => {
                    if let Some(end) = len.fixed.and_then(|period| period.deadline(0, 1)) {
                        path.steps = path.steps.saturating_add(u128::from(end.step));
                    }
                }
                Act(Action::Modify(Change::Delete(id)), Some(len)) if id.fixed_when_captured() => {
                    if let Some(end) = len.fixed.and_then(|period| period.deadline(0, 2)) {
                        path.append(Self {
                            steps: 0,
                            second: Some((u128::from(end.step), stmt.at, id.constant())),
                        });
                    }
                }
                If(cond, yes, no) => {
                    if let Some(c) = cond.constant() {
                        path.append(Self::block(if c.truth() { yes } else { no })?);
                    } else {
                        let common = Self::block(yes)?.steps.min(Self::block(no)?.steps);
                        path.steps = path.steps.saturating_add(common);
                    }
                }
                For {
                    start,
                    stop,
                    stride,
                    inclusive,
                    body,
                    ..
                } => {
                    let number = |x: &Expr| x.constant()?.integer::<i128>("loop bound").ok();
                    if let (Some(a), Some(b), Some(by)) =
                        (number(start), number(stop), number(stride))
                        && ((by > 0 && a <= b) || (by < 0 && a >= b))
                        && let Some(mut loop_body) = Self::block(body)
                    {
                        let distance = a.abs_diff(b);
                        let stride = by.unsigned_abs();
                        let count = if *inclusive {
                            (distance / stride).saturating_add(1)
                        } else {
                            distance.div_ceil(stride)
                        };
                        if count > 0 {
                            // The earliest registration is in iteration one.
                            loop_body.steps = loop_body.steps.saturating_mul(count);
                            path.append(loop_body);
                        }
                    }
                }
                // A transfer can skip the rest of this iteration. Let the
                // enclosing loop contribute zero to the lower bound.
                Break | Continue => return None,
                _ => (),
            }
        }
        Some(path)
    }
}

// Propagate setup invariants before both first-deadline validation and the
// timeline lower bound. Keep the resolved periods for execution so all
// three use the same units, integer rounding and fractional event clock.
pub(super) fn resolve(
    code: &mut Block,
    spec: &SimulationSpec,
    slots: &mut [Option<Number>],
) -> Result<()> {
    use Instruction::*;

    fn invalidate(body: &Block, slots: &mut [Option<Number>]) {
        for stmt in body {
            match &stmt.instruction {
                Store(i, _) => slots[*i] = None,
                If(_, a, b) => {
                    invalidate(a, slots);
                    invalidate(b, slots);
                }
                For { body, .. } | While(_, body) => invalidate(body, slots),
                _ => (),
            }
        }
    }

    for stmt in code {
        let known = |x: &Expr| x.known(spec, slots).map_err(|e| stmt.at.annotate(e));
        let fold = |x: &mut Expr| -> Result<()> {
            if x.constant().is_none()
                && let Some(n) = known(x)?
            {
                *x = Expr::literal(n);
            }
            Ok(())
        };
        let period = |len: &mut Length, every| -> Result<()> {
            if len.fixed.is_none()
                && let Some(n) = known(&len.value)?
            {
                *len = Length::new(Expr::literal(n), len.unit, spec.dt, every)
                    .map_err(|e| stmt.at.annotate(e))?;
            }
            Ok(())
        };
        match &mut stmt.instruction {
            Store(slot, x) => slots[*slot] = known(x)?,
            Run(len) => period(len, false)?,
            Define(_, _, _, Some(len)) | Act(_, Some(len)) => period(len, true)?,
            If(cond, yes, no) => {
                fold(cond)?;
                if let Some(c) = cond.constant() {
                    resolve(if c.truth() { yes } else { no }, spec, slots)?;
                } else {
                    let mut other = slots.to_vec();
                    resolve(yes, spec, slots)?;
                    resolve(no, spec, &mut other)?;
                    for (left, right) in slots.iter_mut().zip(other) {
                        if *left != right
                            || left.map(|n| n.float().to_bits())
                                != right.map(|n| n.float().to_bits())
                        {
                            *left = None;
                        }
                    }
                }
            }
            For {
                start,
                stop,
                stride,
                body,
                ..
            } => {
                for arg in [start, stop, stride] {
                    fold(arg)?;
                }
                invalidate(body, slots);
                resolve(body, spec, &mut slots.to_vec())?;
            }
            While(_, body) => {
                // A loop may skip the body or execute it many times. Its
                // assignments cannot be assumed invariant at the loop head.
                invalidate(body, slots);
                resolve(body, spec, &mut slots.to_vec())?;
            }
            _ => (),
        }
    }
    Ok(())
}
