//! Backward dataflow over the finite lattice of observable requirements.
//! A positive run or edit creates a new physical state. A zero-length
//! run may expose the incoming state to later expressions.
use super::*;

impl Format {
    pub fn inputs(&self) -> expr::Inputs {
        match self {
            Self::Thermo => expr::Inputs {
                fields: Need::Energy,
                ..Default::default()
            },
            Self::Print(columns) => {
                columns
                    .iter()
                    .fold(expr::Inputs::default(), |inputs, c| match c {
                        Column::Text(_) => inputs,
                        Column::Numeric(x) => inputs.merge(x.inputs),
                    })
            }
            _ => expr::Inputs::default(),
        }
    }
}

impl Action {
    pub fn need(&self) -> Need {
        match self {
            Self::Sample(_, need) => *need,
            Self::Write(format, dest) => format.inputs().trajectory(dest.group),
            Self::Modify(Change::DeleteGroup(h)) => h.need,
            Self::Modify(Change::Random(ins)) => ins.need(),
            Self::Modify(Change::Insert {
                position,
                velocity,
                mass,
                ..
            }) => position
                .iter()
                .chain(velocity)
                .fold(mass.need(), |n, x| n.max(x.need())),
            Self::Modify(Change::Delete(x)) => x.need(),
        }
    }

    pub fn before(&self, after: Need) -> Need {
        if matches!(
            self,
            Self::Modify(Change::Insert { .. } | Change::Delete(_) | Change::Random(_))
        ) {
            self.need()
        } else {
            self.need().max(after)
        }
    }
}

pub(super) fn analyze(code: &mut Block) -> Need {
    block(code, Need::Forces, Need::Forces, Need::Forces)
}

fn block(code: &mut Block, mut next: Need, exit: Need, repeat: Need) -> Need {
    use Instruction::*;
    for stmt in code.iter_mut().rev() {
        stmt.after = next;
        next = match &mut stmt.instruction {
            Switch(Bath::Fixed(Ensemble::Nve)) => next,
            Switch(Bath::Function { value, .. }) => next.max(Need::Kinetic).max(value.need()),
            Switch(_) => next.max(Need::Kinetic),
            Store(_, x) => next.max(x.need()),
            Run(len) => {
                let read = len.value.need();
                if len.value.constant().is_some_and(|n| n.truth()) {
                    read
                } else {
                    read.max(next)
                }
            }
            Group(_, predicate, false) => next.max(predicate.need()),
            Group(..) | Region(..) => next,
            Define(_, calc, group, period) => {
                // Scheduled values and histograms have no origin to read
                // until the first sample. Displacement and stress do.
                let origin = match (&*calc, &*period) {
                    (
                        Calculation::Value(_) | Calculation::Scientific(Analysis::Rdf { .. }),
                        Some(_),
                    ) => Need::Forces,
                    _ => calc.need(*group),
                };
                next.max(origin)
                    .max(period.as_ref().map_or(Need::Forces, |p| p.value.need()))
            }
            Act(action, None) => action.before(next),
            Act(_, Some(period)) => next.max(period.value.need()),
            If(condition, yes, no) => {
                let a = block(yes, next, exit, repeat);
                let b = block(no, next, exit, repeat);
                match condition.constant() {
                    Some(x) if x.truth() => a,
                    Some(_) => b,
                    None => condition.need().max(a).max(b),
                }
            }
            For {
                start,
                stop,
                stride,
                body,
                ..
            } => loop_head(body, next, Need::Forces)
                .max(start.need())
                .max(stop.need())
                .max(stride.need()),
            While(cond, body) => loop_head(body, next, cond.need()),
            Break => exit,
            Continue => repeat,
        };
    }
    next
}

fn loop_head(body: &mut Block, exit: Need, condition: Need) -> Need {
    let mut head = exit.max(condition);
    loop {
        let incoming = block(body, head, exit, head);
        if incoming <= head {
            return head;
        }
        head = incoming;
    }
}
