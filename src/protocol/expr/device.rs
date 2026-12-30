//! Bind protocol names to device constants, registers and result handles.
//! Captures keep their allocation alive even after lexical reassignment.
//! A scheduled action owns its cache, so recurring reads reuse the plan.
use super::*;
use crate::{
    cuda::{
        Builder, Formula, Prepared, Publication, Resident,
        expr::*,
        query::{Op, Scalar},
    },
    spatial::Group,
};
use std::{cell::RefCell, collections::BTreeMap};

#[derive(Default)]
pub(in crate::protocol) struct Bindings {
    vars: BTreeMap<usize, Publication>,
    rows: RefCell<BTreeMap<(usize, usize), Row>>,
    edits: RefCell<BTreeMap<(usize, usize), crate::cuda::ScriptEdit>>,
    cache: RefCell<BTreeMap<(usize, usize), Prepared>>,
}
impl Bindings {
    pub fn capture(&self) -> Self {
        Self {
            vars: self.vars.clone(),
            rows: RefCell::default(),
            edits: RefCell::default(),
            cache: RefCell::default(),
        }
    }
    pub fn invalidate(&mut self) {
        self.cache.get_mut().clear();
        self.edits.get_mut().clear();
        self.rows.get_mut().clear();
    }
    pub fn set(&mut self, slot: usize, p: Publication) {
        self.invalidate();
        self.vars.insert(slot, p);
    }
}

impl From<Number> for Scalar {
    fn from(x: Number) -> Self {
        match x {
            Number::Int(i) => Self::integer(i),
            Number::Real(r) => Self::number(r),
        }
    }
}
impl From<Scalar> for Number {
    fn from(x: Scalar) -> Self {
        if x.real == 0 {
            Self::Int(x.int())
        } else {
            Self::Real(x.float())
        }
    }
}
impl Expr {
    pub(in crate::protocol) fn device(&self, ctx: &Context<'_>) -> Formula {
        let bind = |x: &Self| x.device(ctx);
        match *self.node {
            Node::Literal(n) => Formula::literal(n.into()),
            Node::Slot(slot) => match ctx.env.device.vars.get(&slot) {
                Some(p) => {
                    let p = p.clone();
                    Formula::new(move |b| Ok(b.reading(&p, 0, 0)))
                }
                None => Formula::literal(ctx.env.vars[slot].into()),
            },
            Node::Live(field) => Formula::new(move |b| Ok(b.field(field as usize, field.need()))),
            Node::Group(h, field) => {
                let group = ctx.env.group(h).clone();
                let kind = match field {
                    GroupField::Count => 0,
                    GroupField::Center(k) => 1 + k,
                    GroupField::Radius => 4,
                    GroupField::Temperature => 5,
                    GroupField::Kinetic => 6,
                };
                Formula::new(move |b| {
                    let a = b.summary(&group, (1..=4).contains(&kind))?;
                    Ok(b.emit(Op {
                        code: GROUP,
                        a,
                        b: kind,
                        ..Op::default()
                    }))
                })
            }
            Node::Read(slot, ref what) => {
                let p = ctx.env.result(slot).device.as_ref().unwrap().clone();
                let kind = match what {
                    Selector::Scalar => 0,
                    Selector::Bin(_) => 1,
                    Selector::Samples => 2,
                    Selector::Time => 3,
                    Selector::Lag => 4,
                    Selector::Atoms => 5,
                };
                let index = match what {
                    Selector::Bin(x) => Some(bind(x)),
                    _ => None,
                };
                Formula::new(move |b| {
                    let i = if let Some(x) = &index { x.lower(b)? } else { 0 };
                    Ok(b.reading(&p, kind, i))
                })
            }
            Node::Not(ref x) => {
                let x = bind(x);
                Formula::new(move |b| {
                    let a = x.lower(b)?;
                    Ok(b.emit(Op {
                        code: NEGATE,
                        a,
                        ..Op::default()
                    }))
                })
            }
            Node::Binary(op, ref a, ref y) => {
                let (a, y) = (bind(a), bind(y));
                Formula::new(move |b| {
                    let lhs = a.lower(b)?;
                    let rhs = match op {
                        Binary::And => b.guarded(lhs, true, &y)?,
                        Binary::Or => b.guarded(lhs, false, &y)?,
                        _ => y.lower(b)?,
                    };
                    Ok(b.emit(Op {
                        code: BINARY,
                        a: lhs,
                        b: rhs,
                        c: op as usize,
                        ..Op::default()
                    }))
                })
            }
            Node::Call(call, ref left, ref right) => {
                let (x, y) = (bind(left), right.as_ref().map(bind));
                Formula::new(move |b| {
                    use Function::*;
                    let a = x.lower(b)?;
                    let mut op = Op {
                        a,
                        b: y.as_ref().map(|y| y.lower(b)).transpose()?.unwrap_or(a),
                        ..Op::default()
                    };
                    op.code = match call {
                        One(f) | Two(f) | Round(f) => {
                            op.c = f as usize;
                            MATH
                        }
                        Abs => ABS,
                        Min => MIN,
                        Max => MAX,
                        _ => {
                            op.c = b.scope;
                            op.b = match call {
                                Id => 0,
                                Mass => 1,
                                Position(k) => 2 + k,
                                Velocity(k) => 5 + k,
                                Force(k) => 8 + k,
                                _ => unreachable!(),
                            };
                            ATOM
                        }
                    };
                    Ok(b.emit(op))
                })
            }
        }
    }

    fn program<T>(
        &self,
        gpu: &Resident,
        ctx: &Context<'_>,
        group: Option<&Group>,
        run: impl FnOnce(&mut Prepared) -> Result<T>,
    ) -> Result<T> {
        let mut cache = ctx.env.device.cache.borrow_mut();
        let key = (
            Arc::as_ptr(&self.node) as usize,
            group.map_or(0, Group::identity),
        );
        if cache.get(&key).is_none_or(|p| !p.matches(gpu)) {
            let mut b = Builder::new(gpu);
            if let Some(g) = group {
                b.scoped(g)?;
            }
            let out = self.device(ctx).lower(&mut b)?;
            cache.insert(key, b.finish(out)?);
        }
        run(cache.get_mut(&key).unwrap())
    }
    pub(super) fn evaluate_device(&self, gpu: &Resident, ctx: &Context<'_>) -> Result<Number> {
        self.program(gpu, ctx, ctx.subset.map(|s| s.group), |p| {
            p.evaluate(gpu).map(Number::from)
        })
    }
    pub(in crate::protocol) fn publish(
        &self,
        gpu: &Resident,
        ctx: &Context<'_>,
        group: Option<&Group>,
        out: &Publication,
    ) -> Result<()> {
        self.program(gpu, ctx, group, |p| p.publish(gpu, out))
    }
}

impl Bindings {
    pub(in crate::protocol) fn edit(
        &self,
        ctx: &Context<'_>,
        at: crate::protocol::At,
        change: &crate::protocol::Change,
    ) -> Result<std::cell::RefMut<'_, crate::cuda::ScriptEdit>> {
        use crate::{
            cuda::ScriptEdit,
            protocol::{Change, Insertion},
        };
        let gpu = ctx.md.gpu().unwrap();
        let key = (at.line, at.column);
        let mut edits = self.edits.borrow_mut();
        if edits.get(&key).is_none_or(|p| !p.matches(gpu)) {
            let plan = match change {
                Change::Delete(id) => ScriptEdit::row(gpu, None, &[id.device(ctx)])?,
                Change::Insert {
                    species,
                    position,
                    velocity,
                    mass,
                } => {
                    let args = position
                        .iter()
                        .chain(velocity)
                        .chain([mass])
                        .map(|x| x.device(ctx))
                        .collect::<Vec<_>>();
                    ScriptEdit::row(gpu, Some(species), &args)?
                }
                Change::Random(r) => {
                    let mut request =
                        Insertion::new(&r.species, ctx.env.region(r.region).clone(), 0)?;
                    request.temperature = r.temperature.as_ref().map(|_| 0.);
                    request.avoid = r
                        .avoid
                        .iter()
                        .map(|(h, _)| (ctx.env.group(*h).clone(), 0.))
                        .collect();
                    let args = r.parameters().map(|x| x.device(ctx)).collect::<Vec<_>>();
                    ScriptEdit::random(gpu, &request, &args)?
                }
                Change::DeleteGroup(_) => unreachable!(),
            };
            edits.insert(key, plan);
        }
        Ok(std::cell::RefMut::map(edits, |m| m.get_mut(&key).unwrap()))
    }
}

struct Row {
    program: Prepared,
    fields: Vec<Scalar>,
}

impl Bindings {
    pub(in crate::protocol) fn render(
        &self,
        ctx: &Context<'_>,
        at: crate::protocol::At,
        format: &crate::protocol::Format,
        group: Option<&Group>,
        row: &mut Vec<u8>,
    ) -> Result<()> {
        use crate::protocol::{Column, Format};
        use std::io::Write;
        let gpu = ctx.md.gpu().unwrap();
        let key = (at.line, at.column);
        let mut rows = self.rows.borrow_mut();
        if rows.get(&key).is_none_or(|r| !r.program.matches(gpu)) {
            let mut b = Builder::new(gpu);
            if let Some(g) = group {
                b.scoped(g)?;
            }
            let mut fields = Vec::new();
            match format {
                Format::Print(columns) => {
                    for c in columns {
                        if let Column::Numeric(x) = c {
                            fields.push(x.device(ctx).lower(&mut b)?);
                        }
                    }
                }
                Format::Thermo => {
                    use Field::*;
                    for field in [Step, Time, Atoms, Temperature, Kinetic, Potential, Total] {
                        fields.push(b.field(field as usize, field.need()));
                    }
                }
                _ => unreachable!(),
            }
            rows.insert(
                key,
                Row {
                    program: b.finish_row(&fields)?,
                    fields: vec![Scalar::default(); fields.len() + 1],
                },
            );
        }
        let r = rows.get_mut(&key).unwrap();
        r.program.row(gpu, &mut r.fields)?;
        row.clear();
        let mut values = r.fields[..r.fields.len() - 1]
            .iter()
            .copied()
            .map(Number::from);
        if let Format::Print(columns) = format {
            for (i, col) in columns.iter().enumerate() {
                if i != 0 {
                    row.push(b' ');
                }
                match col {
                    Column::Text(s) => row.extend_from_slice(s.as_bytes()),
                    Column::Numeric(_) => write!(row, "{}", values.next().unwrap())?,
                }
            }
        } else {
            for (i, n) in values.enumerate() {
                if i != 0 {
                    row.push(b' ');
                }
                write!(row, "{n}")?;
            }
        }
        row.push(b'\n');
        Ok(())
    }
}
