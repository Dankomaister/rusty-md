//! Bind a live parameter or thermostat target to numeric functions once.
//! Literal operands and lexical slots are bound once. A named computation
//! publishes a snapshot only when sampled, independently of any output.
use super::*;

pub(in crate::protocol) type Value = Box<dyn Fn(&SpatialState<'_>) -> Result<Number> + Send + Sync>;

impl Expr {
    pub(in crate::protocol) fn target(&self, ctx: &Context<'_>) -> Value {
        let bind = |x: &Self| x.target(ctx);
        match *self.node {
            Node::Literal(n) => Box::new(move |_| Ok(n)),
            Node::Slot(slot) => {
                let n = ctx.env.vars[slot];
                Box::new(move |_| Ok(n))
            }
            Node::Group(h, field) => {
                let group = ctx.env.group(h).clone();
                Box::new(move |f| field.read(&group, *f))
            }
            Node::Live(field) => Box::new(move |f| field.read(f, None)),
            Node::Read(slot, ref selector) => {
                // Evaluate an index before locking the result. It can
                // itself refer to the same histogram.
                let bin = match selector {
                    Selector::Bin(x) => Some(bind(x)),
                    _ => None,
                };
                let selector = selector.clone();
                let reading = ctx.env.result(slot).subscribe();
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
                        Some((f.system(), f.forces(), None)),
                    )
                })
            }
        }
    }
}
