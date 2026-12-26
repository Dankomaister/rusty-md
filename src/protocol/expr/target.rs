//! Lower just the target to numeric functions at the ensemble command.
//! Literal operands and lexical slots are bound once. A named computation
//! publishes a snapshot only when sampled, independently of any output.
use super::*;
use crate::{Frame, Reading};
use std::collections::BTreeMap;
use std::sync::Mutex;

type Value = Box<dyn Fn(&Frame<'_>) -> Result<Number> + Send>;
pub(in crate::protocol) type Watches = BTreeMap<usize, Arc<Mutex<Option<Reading>>>>;

impl Expr {
    pub(in crate::protocol) fn target(&self, ctx: &Context<'_>, watches: &mut Watches) -> Value {
        let mut bind = |x: &Self| x.target(ctx, watches);
        match *self.node {
            Node::Literal(n) => Box::new(move |_| Ok(n)),
            Node::Slot(slot) => {
                let n = ctx.env.vars[slot];
                Box::new(move |_| Ok(n))
            }
            Node::Live(field) => {
                let dt = ctx.md.settings().dt;
                Box::new(move |f| {
                    field.read(Inputs {
                        dt,
                        step: f.sample.step,
                        system: f.system,
                        sample: Some(f.sample),
                        target: f.sample.target_temperature,
                    })
                })
            }
            Node::Read(slot, ref selector) => {
                // Evaluate an index before locking the result. It can
                // itself refer to the same histogram.
                let bin = match selector {
                    Selector::Bin(x) => Some(bind(x)),
                    _ => None,
                };
                let selector = selector.clone();
                let reading = watches
                    .entry(ctx.env.results[slot])
                    .or_insert_with(|| Arc::new(Mutex::new(ctx.reading(slot).cloned())))
                    .clone();
                Box::new(move |f| {
                    let i = bin.as_ref().map(|x| x(f)).transpose()?;
                    selector.get(reading.lock().unwrap().as_ref(), || Ok(i.unwrap()))
                })
            }
            Node::Not(ref x) => {
                let x = bind(x);
                Box::new(move |f| Ok(Number::boolean(!x(f)?.truth())))
            }
            Node::Binary(op, ref x, ref y) => {
                let x = bind(x);
                let y = bind(y);
                Box::new(move |f| {
                    let a = x(f)?;
                    match op.shortcut(a) {
                        Some(n) => Ok(n),
                        None => op.apply(a, y(f)?),
                    }
                })
            }
            Node::Call(op, ref x, ref y) => {
                let x = bind(x);
                let y = y.as_ref().map(bind);
                Box::new(move |f| {
                    op.apply(
                        x(f)?,
                        y.as_ref().map(|v| v(f)).transpose()?,
                        Some((f.system, f.forces)),
                    )
                })
            }
        }
    }
}
