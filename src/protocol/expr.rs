//! Numeric expressions. Names become slots or direct reads. The MD loop
//! never sees the expression tree, symbol table or parser.
mod capture;
#[cfg(feature = "cuda")]
pub(super) mod device;
pub(crate) mod math;
mod target;
use super::{Binding, Context, Environment, Handle, Reading, Symbols, space::GroupField};
use crate::{Error, KB, Result, System, Vec3, invalid, simulation::Need};
pub(super) use capture::Captures;
use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;
pub(super) use target::Value;

/// Integer literals, step numbers and IDs never pass through a double.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Number {
    Int(i128),
    Real(f64),
}

impl fmt::Display for Number {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(x) => x.fmt(out),
            Self::Real(x) => x.fmt(out),
        }
    }
}

impl Number {
    pub fn real(x: f64) -> Result<Self> {
        if x.is_finite() {
            Ok(Self::Real(x))
        } else {
            invalid("non-finite expression result")
        }
    }

    pub fn float(self) -> f64 {
        match self {
            Self::Int(x) => x as f64,
            Self::Real(x) => x,
        }
    }

    pub fn integer<T: TryFrom<i128>>(self, what: &str) -> Result<T> {
        let n = match self {
            Self::Int(n) => Some(n),
            Self::Real(x) if x.fract() == 0. && x >= i128::MIN as f64 && x < i128::MAX as f64 => {
                Some(x as i128)
            }
            _ => None,
        };
        n.and_then(|x| T::try_from(x).ok()).ok_or_else(|| {
            Error(format!(
                "expected an in-range integer for {what}, got {self}"
            ))
        })
    }

    fn boolean(b: bool) -> Self {
        Self::Int(i128::from(b))
    }

    fn compare(self, other: Self) -> Ordering {
        // Comparing an ID with a real must not round the ID first.
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a.cmp(&b),
            (Self::Real(a), Self::Real(b)) => a.partial_cmp(&b).unwrap(),
            (Self::Int(a), Self::Real(b)) => {
                if b >= i128::MAX as f64 {
                    return Ordering::Less;
                }
                if b < i128::MIN as f64 {
                    return Ordering::Greater;
                }
                a.cmp(&(b as i128))
                    .then_with(|| 0_f64.partial_cmp(&b.fract()).unwrap())
            }
            _ => other.compare(self).reverse(),
        }
    }
    pub fn truth(self) -> bool {
        self.float() != 0.
    }
}

use super::SpatialState;

#[derive(Clone, Copy)]
#[repr(u32)]
pub(crate) enum Field {
    Step,
    Time,
    Timestep,
    Skin,
    Builds,
    Evaluations,
    Edits,
    MaxForce,
    Atoms,
    Volume,
    LastId,
    Temperature,
    TargetTemperature,
    Kinetic,
    Potential,
    Total,
    Pressure,
    HasChain,
    HasVirial,
    Wxx,
    Wxy,
    Wxz,
    Wyx,
    Wyy,
    Wyz,
    Wzx,
    Wzy,
    Wzz,
}

impl Field {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "step" => Self::Step,
            "time" => Self::Time,
            "dt" => Self::Timestep,
            "skin" => Self::Skin,
            "neighbor_builds" => Self::Builds,
            "force_evaluations" => Self::Evaluations,
            "particle_edits" => Self::Edits,
            "max_force" => Self::MaxForce,
            "atoms" | "count" => Self::Atoms,
            "volume" => Self::Volume,
            "last_id" => Self::LastId,
            "temperature" => Self::Temperature,
            "target_temperature" => Self::TargetTemperature,
            "kinetic" => Self::Kinetic,
            "potential" => Self::Potential,
            "total" => Self::Total,
            "pressure" => Self::Pressure,
            _ => return None,
        })
    }

    fn need(self) -> Need {
        match self {
            Self::Temperature | Self::Kinetic => Need::Kinetic,
            Self::Potential | Self::Total => Need::Energy,
            Self::Pressure
            | Self::Wxx
            | Self::Wxy
            | Self::Wxz
            | Self::Wyx
            | Self::Wyy
            | Self::Wyz
            | Self::Wzx
            | Self::Wzy
            | Self::Wzz => Need::Full,
            _ => Need::Forces,
        }
    }

    fn read(
        self,
        md: &SpatialState<'_>,
        scope: Option<&crate::simulation::Subset<'_>>,
    ) -> Result<Number> {
        let s = md.system();
        let missing = || Error("requested observable missing at this step".into());
        let sample = || md.sample.ok_or_else(missing);
        Number::real(match self {
            Self::Step => return Ok(Number::Int(md.step as i128)),
            Self::Time => md.step as f64 * md.dt,
            Self::Timestep => md.dt,
            Self::Skin => md.skin,
            Self::Builds => return Ok(Number::Int(md.builds as i128)),
            Self::Evaluations => return Ok(Number::Int(md.evaluations as i128)),
            Self::Edits => return Ok(Number::Int(md.revision.edits as i128)),
            Self::MaxForce => md.cpu().max_force(md.forces(), scope.map(|x| x.mask())),
            Self::Atoms => return Ok(Number::Int(scope.map_or(s.ids.len(), |x| x.count) as i128)),
            Self::LastId => {
                let id = match scope {
                    None => s.ids.last(),
                    Some(x) => x
                        .mask()
                        .iter()
                        .rposition(|&keep| keep != 0)
                        .map(|i| &s.ids[i]),
                }
                .ok_or_else(|| Error("last_id of empty selection".into()))?;
                return Ok(Number::Int(*id as i128));
            }
            Self::Volume => s.cell.volume(),
            Self::Temperature => match scope {
                Some(s) => s.group.temperature(*md)?,
                None => sample()?.temperature,
            },
            Self::TargetTemperature => md.target.unwrap_or(0.),
            Self::Kinetic => match scope {
                Some(s) => s.group.kinetic(*md)?,
                None => sample()?.kinetic,
            },
            Self::Potential => sample()?.potential.ok_or_else(missing)?,
            Self::Total => sample()?.total_energy().ok_or_else(missing)?,
            Self::HasChain => {
                return Ok(Number::boolean(
                    md.sample.is_some_and(|s| s.bath_energy.is_some()),
                ));
            }
            Self::HasVirial => {
                return Ok(Number::boolean(
                    md.sample.is_some_and(|s| s.virial.is_some()),
                ));
            }
            Self::Wxx
            | Self::Wxy
            | Self::Wxz
            | Self::Wyx
            | Self::Wyy
            | Self::Wyz
            | Self::Wzx
            | Self::Wzy
            | Self::Wzz => {
                let i = self as usize - Self::Wxx as usize;
                sample()?.virial.ok_or_else(missing)?[i / 3][i % 3]
            }
            Self::Pressure => {
                let t = sample()?;
                let w = t.virial.ok_or_else(missing)?;
                (2. * t.kinetic + w[0][0] + w[1][1] + w[2][2]) / (3. * s.cell.volume())
            }
        })
    }
}

fn builtin(name: &str) -> Option<Number> {
    Some(match name {
        "pi" => Number::Real(std::f64::consts::PI),
        "e" => Number::Real(std::f64::consts::E),
        "kb" => Number::Real(KB),
        "true" => Number::Int(1),
        "false" => Number::Int(0),
        _ => return None,
    })
}

pub(super) fn check_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.starts_with(|c: char| c.is_ascii_digit())
        || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        || builtin(name).is_some()
        || Field::parse(name).is_some()
        || matches!(
            name,
            "and" | "or" | "not" | "in" | "as" | "every" | "to" | "dynamic"
        )
    {
        return invalid(format!("invalid or reserved name {name:?}"));
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u32)]
pub(crate) enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}
impl Binary {
    fn parse(token: &str) -> Option<(Self, u8)> {
        use Binary::*;
        Some(match token {
            "||" | "or" => (Or, 1),
            "&&" | "and" => (And, 2),
            "==" => (Eq, 3),
            "!=" => (Ne, 3),
            "<" => (Lt, 4),
            "<=" => (Le, 4),
            ">" => (Gt, 4),
            ">=" => (Ge, 4),
            "+" => (Add, 5),
            "-" => (Sub, 5),
            "*" => (Mul, 6),
            "/" => (Div, 6),
            "%" => (Rem, 6),
            "^" | "**" => (Pow, 8),
            _ => return None,
        })
    }

    fn shortcut(self, x: Number) -> Option<Number> {
        match self {
            Self::And if !x.truth() => Some(Number::Int(0)),
            Self::Or if x.truth() => Some(Number::Int(1)),
            _ => None,
        }
    }

    fn apply(self, x: Number, y: Number) -> Result<Number> {
        use Binary::*;
        use Number::Int;
        let (a, b) = (x.float(), y.float());
        if matches!(self, Div | Rem) && b == 0. {
            return invalid("division by zero");
        }
        if let (Int(i), Int(j)) = (x, y) {
            let exact = match self {
                Add => Some(i.checked_add(j)),
                Sub => Some(i.checked_sub(j)),
                Mul => Some(i.checked_mul(j)),
                Rem => Some(i.checked_rem(j)),
                Div if i.checked_rem(j) == Some(0) => Some(i.checked_div(j)),
                _ => None,
            };
            if let Some(value) = exact {
                return value
                    .map(Int)
                    .ok_or_else(|| Error("integer expression overflow".into()));
            }
        }
        Ok(match self {
            Eq => Number::boolean(x.compare(y) == Ordering::Equal),
            Ne => Number::boolean(x.compare(y) != Ordering::Equal),
            Lt => Number::boolean(x.compare(y).is_lt()),
            Le => Number::boolean(x.compare(y).is_le()),
            Gt => Number::boolean(x.compare(y).is_gt()),
            Ge => Number::boolean(x.compare(y).is_ge()),
            And => Number::boolean(x.truth() && y.truth()),
            Or => Number::boolean(x.truth() || y.truth()),
            Add => Number::real(a + b)?,
            Sub => Number::real(a - b)?,
            Mul => Number::real(a * b)?,
            Div => Number::real(a / b)?,
            Rem => Number::real(a % b)?,
            Pow => Number::real(a.powf(b))?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Function {
    One(u32),
    Two(u32),
    Abs,
    Round(u32),
    Min,
    Max,
    Id,
    Mass,
    Position(usize),
    Velocity(usize),
    Force(usize),
}

type AtomView<'a> = (&'a System, &'a [Vec3], Option<&'a [u8]>);

impl Function {
    fn parse(name: &str) -> Result<Self> {
        use Function::*;
        Ok(match name {
            "sqrt" => One(math::SQRT),
            "cbrt" => One(math::CBRT),
            "exp" => One(math::EXP),
            "ln" | "log" => One(math::LN),
            "log10" => One(math::LOG10),
            "log2" => One(math::LOG2),
            "sin" => One(math::SIN),
            "cos" => One(math::COS),
            "tan" => One(math::TAN),
            "asin" => One(math::ASIN),
            "acos" => One(math::ACOS),
            "atan" => One(math::ATAN),
            "sinh" => One(math::SINH),
            "cosh" => One(math::COSH),
            "tanh" => One(math::TANH),
            "abs" => Abs,
            "floor" => Round(math::FLOOR),
            "ceil" => Round(math::CEIL),
            "round" => Round(math::ROUND),
            "trunc" => Round(math::TRUNC),
            "min" => Min,
            "max" => Max,
            "pow" => Two(math::POWF),
            "atan2" => Two(math::ATAN2),
            "hypot" => Two(math::HYPOT),
            "id" => Id,
            "mass" => Mass,
            "x" => Position(0),
            "y" => Position(1),
            "z" => Position(2),
            "vx" => Velocity(0),
            "vy" => Velocity(1),
            "vz" => Velocity(2),
            "fx" => Force(0),
            "fy" => Force(1),
            "fz" => Force(2),
            _ => return invalid(format!("unknown function {name:?}")),
        })
    }

    fn pure(self) -> bool {
        matches!(
            self,
            Self::One(_) | Self::Two(_) | Self::Abs | Self::Round(_) | Self::Min | Self::Max
        )
    }

    fn apply(self, x: Number, y: Option<Number>, md: Option<AtomView<'_>>) -> Result<Number> {
        use Function::*;
        match self {
            One(f) => Number::real(math::evaluate(f, x.float(), 0.)),
            Two(f) => Number::real(math::evaluate(f, x.float(), y.unwrap().float())),
            Abs => match x {
                Number::Int(i) => i
                    .checked_abs()
                    .map(Number::Int)
                    .ok_or_else(|| Error("integer expression overflow".into())),
                Number::Real(r) => Number::real(r.abs()),
            },
            Round(f) => match x {
                Number::Int(_) => Ok(x),
                Number::Real(r) => Number::real(math::evaluate(f, r, 0.)),
            },
            Min | Max => {
                let y = y.unwrap();
                let take_y = if matches!(self, Min) {
                    x.compare(y).is_gt()
                } else {
                    x.compare(y).is_lt()
                };
                Ok(if take_y { y } else { x })
            }
            _ => {
                let (s, forces, mask) = md.unwrap();
                if matches!(self, Id) {
                    let i: usize = x.integer("atom index")?;
                    let id = match mask {
                        None => s.ids.get(i),
                        Some(m) => s
                            .ids
                            .iter()
                            .zip(m)
                            .filter_map(|(id, &keep)| (keep != 0).then_some(id))
                            .nth(i),
                    }
                    .ok_or_else(|| Error(format!("atom index {i} out of bounds")))?;
                    return Ok(Number::Int(*id as i128));
                }
                let id: i64 = x.integer("atom ID")?;
                let i = s
                    .ids
                    .iter()
                    .position(|&n| n == id)
                    .filter(|&i| mask.is_none_or(|m| m[i] != 0))
                    .ok_or_else(|| Error(format!("no atom with ID {id}")))?;
                Ok(Number::Real(match self {
                    Mass => s.masses[i],
                    Position(k) => s.positions[i][k],
                    Velocity(k) => s.velocities[i][k],
                    Force(k) => forces[i][k],
                    _ => unreachable!(),
                }))
            }
        }
    }
}

#[derive(Clone)]
enum Selector {
    Scalar,
    Bin(Expr),
    Samples,
    Time,
    Lag,
    Atoms,
}

impl Selector {
    fn get(
        &self,
        reading: Option<&Reading>,
        index: impl FnOnce() -> Result<Number>,
    ) -> Result<Number> {
        if matches!(self, Selector::Samples) {
            return Ok(Number::Int(reading.map_or(0, |r| r.samples) as i128));
        }
        let r = reading.ok_or_else(|| Error("computation has no sample yet".into()))?;
        Ok(match self {
            Selector::Scalar => r.scalar(),
            Selector::Bin(_) => {
                let i: usize = index()?.integer("RDF bin")?;
                Number::Real(
                    *r.values
                        .get(i)
                        .ok_or_else(|| Error(format!("RDF bin {i} out of bounds")))?,
                )
            }
            Selector::Time => Number::Real(r.time),
            Selector::Lag => Number::Real(r.lag),
            Selector::Atoms => Number::Int(r.atoms as i128),
            Selector::Samples => unreachable!(),
        })
    }
}

#[derive(Clone)]
enum Node {
    Literal(Number),
    Slot(usize),
    Live(Field),
    Group(Handle, GroupField),
    Read(usize, Selector),
    Not(Expr),
    Binary(Binary, Expr, Expr),
    Call(Function, Expr, Option<Expr>),
}

// An explicit group read uses the full trajectory, even within selected
// output. Only unqualified fields refer to the current subset.
#[derive(Clone, Copy, Default)]
pub(super) struct Inputs {
    pub fields: Need,
    pub groups: Need,
}

impl Inputs {
    pub fn merge(self, other: Self) -> Self {
        Self {
            fields: self.fields.max(other.fields),
            groups: self.groups.max(other.groups),
        }
    }

    pub fn trajectory(self, selection: Option<Handle>) -> Need {
        self.groups.max(selection.map_or(self.fields, |h| h.need))
    }
}

#[derive(Clone)]
pub(super) struct Expr {
    node: Arc<Node>,
    pub inputs: Inputs,
    depth: u8,
    visits: u32,
}

impl Expr {
    pub fn rust_fields(names: &mut Symbols) -> Result<()> {
        use Field::*;
        for (name, f) in [
            ("has_chain", HasChain),
            ("has_virial", HasVirial),
            ("virial_xx", Wxx),
            ("virial_xy", Wxy),
            ("virial_xz", Wxz),
            ("virial_yx", Wyx),
            ("virial_yy", Wyy),
            ("virial_yz", Wyz),
            ("virial_zx", Wzx),
            ("virial_zy", Wzy),
            ("virial_zz", Wzz),
        ] {
            names.insert(name.into(), Binding::Alias(Self::make(Node::Live(f))?));
        }
        Ok(())
    }
    pub fn need(&self) -> Need {
        self.inputs.trajectory(None)
    }

    // Parser nesting alone misses long left-associated operators and
    // chains of aliases. Bound the evaluated tree as it is assembled.
    fn make(node: Node) -> Result<Self> {
        let (mut depth, mut visits) = (1, 1);
        let mut inputs = Inputs::default();
        let mut child = |x: &Self| {
            depth = depth.max(x.depth + 1);
            visits += x.visits;
            inputs = inputs.merge(x.inputs);
        };
        match &node {
            Node::Literal(_) | Node::Slot(_) => {}
            Node::Live(field) => inputs.fields = field.need(),
            Node::Group(h, _) => inputs.groups = h.need,
            Node::Read(_, Selector::Bin(x)) | Node::Not(x) => child(x),
            Node::Read(_, _) => {}
            Node::Binary(_, x, y) => {
                child(x);
                child(y);
            }
            Node::Call(_, x, y) => {
                child(x);
                if let Some(y) = y {
                    child(y);
                }
            }
        }
        if depth > 128 || visits > 1_000_000 {
            return invalid(
                "expression after expanding dynamic variables is too large or too deep",
            );
        }
        Ok(Self {
            node: Arc::new(node),
            inputs,
            depth,
            visits,
        })
    }
    pub fn literal(x: Number) -> Self {
        Self {
            node: Arc::new(Node::Literal(x)),
            inputs: Inputs::default(),
            depth: 1,
            visits: 1,
        }
    }
    pub fn scaled(self, scale: f64) -> Result<Self> {
        if scale == 1. {
            Ok(self)
        } else {
            Self::binary(Binary::Mul, self, Self::literal(Number::Real(scale)))
        }
    }
    pub fn constant(&self) -> Option<Number> {
        if let Node::Literal(x) = *self.node {
            Some(x)
        } else {
            None
        }
    }

    pub fn slot(&self) -> Option<usize> {
        match *self.node {
            Node::Slot(i) => Some(i),
            _ => None,
        }
    }

    // A direct comparison against an invariant integer can change
    // truth only at the pivot and immediately after it. Use the same
    // typed comparison as execution, including a reversed comparison.
    pub fn index_guard(
        &self,
        index: usize,
        spec: &crate::SimulationSpec,
        slots: &[Option<Number>],
    ) -> Option<(i128, impl Fn(i128) -> bool + use<>)> {
        use Binary::*;
        let Node::Binary(op @ (Eq | Ne | Lt | Le | Gt | Ge), x, y) = &*self.node else {
            return None;
        };
        let op = *op;
        let left = x.slot() == Some(index);
        let value = if left {
            y.known(spec, slots).ok()??
        } else if y.slot() == Some(index) {
            x.known(spec, slots).ok()??
        } else {
            return None;
        };
        let pivot = value.integer("loop comparison").ok()?;
        Some((pivot, move |i| {
            let i = Number::Int(i);
            let (a, b) = if left { (i, value) } else { (value, i) };
            op.apply(a, b).expect("comparison is infallible").truth()
        }))
    }

    // A scheduled command captures ordinary variables and loop indices
    // once. State lookups and named measurements can change at each tick.
    pub fn fixed_when_captured(&self) -> bool {
        self.fixed_with(&Self::constant)
    }

    // Preflight can additionally prove a logical right operand unreachable
    // using the setup invariants and the values at this registration.
    pub fn fixed_with(&self, known: &impl Fn(&Self) -> Option<Number>) -> bool {
        let fixed = |x: &Self| x.fixed_with(known);
        match &*self.node {
            Node::Literal(_)
            | Node::Slot(_)
            | Node::Live(Field::Timestep | Field::Volume | Field::Skin) => true,
            Node::Live(_) | Node::Read(..) | Node::Group(..) => false,
            Node::Not(x) => fixed(x),
            Node::Binary(op, x, y) => {
                fixed(x)
                    && (fixed(y)
                        || matches!(op, Binary::And | Binary::Or)
                            && known(x).and_then(|n| op.shortcut(n)).is_some())
            }
            Node::Call(op, x, y) => op.pure() && fixed(x) && y.as_ref().is_none_or(fixed),
        }
    }

    // Schedule periods and run lengths can use setup invariants even
    // through ordinary assignments. Never fold a lookup into the atom array.
    // Unknown inputs require runtime evaluation. Invalid arithmetic on
    // known inputs is a compile error, respecting logical short circuits.
    pub fn known(
        &self,
        spec: &crate::SimulationSpec,
        slots: &[Option<Number>],
    ) -> Result<Option<Number>> {
        let eval = |x: &Self| x.known(spec, slots);
        Ok(match &*self.node {
            Node::Literal(n) => Some(*n),
            Node::Slot(i) => slots[*i],
            Node::Live(Field::Timestep) => Some(Number::Real(spec.dt)),
            Node::Live(Field::Volume) => Some(Number::Real(spec.system.cell.volume())),
            Node::Live(Field::Skin) => Some(Number::Real(spec.skin)),
            Node::Not(x) => eval(x)?.map(|n| Number::boolean(!n.truth())),
            Node::Binary(op, x, y) => {
                let Some(left) = eval(x)? else {
                    return Ok(None);
                };
                if let Some(n) = op.shortcut(left) {
                    Some(n)
                } else {
                    eval(y)?.map(|right| op.apply(left, right)).transpose()?
                }
            }
            Node::Call(op, x, y) if op.pure() => {
                let Some(left) = eval(x)? else {
                    return Ok(None);
                };
                match y {
                    Some(y) => eval(y)?
                        .map(|right| op.apply(left, Some(right), None))
                        .transpose()?,
                    None => Some(op.apply(left, None, None)?),
                }
            }
            _ => None,
        })
    }

    fn binary(op: Binary, x: Self, y: Self) -> Result<Self> {
        if let Some(a) = x.constant() {
            if let Some(v) = op.shortcut(a) {
                return Ok(Self::literal(v));
            }
            if let Some(b) = y.constant() {
                return Ok(Self::literal(op.apply(a, b)?));
            }
        }
        Self::make(Node::Binary(op, x, y))
    }

    pub fn parse(source: &str, symbols: &Symbols) -> Result<Self> {
        let mut p = Parser {
            input: source.trim(),
            symbols,
            depth: 0,
            skipped: false,
        };
        let expr = p.expression(1)?;
        if !p.input.is_empty() {
            return invalid(format!("unexpected expression suffix {:?}", p.input));
        }
        Ok(expr)
    }

    // Scheduled actions capture both sides of a short circuit, since the
    // branch can change between ticks. Bin indices may themselves read results.
    pub fn capture(&self, from: &Environment, to: &mut Environment) {
        let mut visit = |x: &Self| x.capture(from, to);
        match &*self.node {
            Node::Read(slot, selector) => {
                if let Selector::Bin(index) = selector {
                    visit(index);
                }
                to.results[*slot] = from.results[*slot].clone();
            }
            Node::Group(h, _) => to.groups[h.slot] = from.groups[h.slot].clone(),
            Node::Not(x) => visit(x),
            Node::Binary(_, x, y) | Node::Call(_, x, Some(y)) => {
                visit(x);
                visit(y);
            }
            Node::Call(_, x, None) => visit(x),
            Node::Literal(_) | Node::Slot(_) | Node::Live(_) => (),
        }
    }

    /// Validate only operands that will definitely be evaluated.
    pub fn check_reads(&self, available: &[bool], ids: &super::preflight::Ids) -> Result<()> {
        let visit = |x: &Self| x.check_reads(available, ids);
        match &*self.node {
            Node::Read(slot, selector) => {
                if !matches!(selector, Selector::Samples) && !available[*slot] {
                    return invalid("computation has no sample yet");
                }
                if let Selector::Bin(index) = selector {
                    visit(index)?;
                }
            }
            Node::Not(x) => visit(x)?,
            Node::Binary(op, a, b) => {
                visit(a)?;
                if !matches!(op, Binary::And | Binary::Or) || a.constant().is_some() {
                    visit(b)?;
                }
            }
            Node::Call(op, x, y) => {
                visit(x)?;
                if let Some(y) = y {
                    visit(y)?;
                }
                if let Some(n) = x.constant() {
                    match op {
                        Function::Id => {
                            let i = n.integer::<usize>("atom index")?;
                            if ids.len().is_some_and(|n| i >= n) {
                                return invalid(format!("atom index {i} out of bounds"));
                            }
                        }
                        Function::Mass
                        | Function::Position(_)
                        | Function::Velocity(_)
                        | Function::Force(_) => {
                            let id = n.integer::<crate::AtomId>("atom ID")?;
                            if !ids.possible(id) {
                                return invalid(format!("no atom with ID {id}"));
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub fn eval(&self, ctx: &Context<'_>) -> Result<Number> {
        #[cfg(feature = "cuda")]
        if let Some(g) = ctx.md.gpu() {
            if let Node::Literal(n) = *self.node {
                return Ok(n);
            }
            return self.evaluate_device(g, ctx);
        }
        Ok(match &*self.node {
            Node::Literal(x) => *x,
            Node::Slot(i) => ctx.env.vars[*i],
            Node::Group(h, field) => field.read(ctx.env.group(*h), ctx.md.spatial()?)?,
            Node::Live(field) => {
                let mut view = ctx.md.spatial()?;
                if ctx.subset.is_some() && field.need() >= Need::Energy {
                    view.sample = ctx.sample()?;
                }
                field.read(&view, ctx.subset)?
            }
            Node::Read(slot, selector) => {
                selector.get(ctx.env.result(*slot).track.borrow().reading(), || {
                    let Selector::Bin(x) = selector else {
                        unreachable!()
                    };
                    x.eval(ctx)
                })?
            }
            Node::Not(x) => Number::boolean(!x.eval(ctx)?.truth()),
            Node::Binary(op, x, y) => {
                let a = x.eval(ctx)?;
                if let Some(v) = op.shortcut(a) {
                    v
                } else {
                    op.apply(a, y.eval(ctx)?)?
                }
            }
            Node::Call(op, x, y) => op.apply(
                x.eval(ctx)?,
                y.as_ref().map(|arg| arg.eval(ctx)).transpose()?,
                Some((ctx.md.system(), ctx.md.forces(), ctx.mask())),
            )?,
        })
    }
}

struct Parser<'a> {
    input: &'a str,
    symbols: &'a Symbols,
    depth: usize,
    // Check names and syntax in an unreachable right operand, but never
    // evaluate its arithmetic, even if all its operands are constants.
    skipped: bool,
}

impl<'a> Parser<'a> {
    fn take(&mut self, n: usize) -> &'a str {
        let (head, rest) = self.input.split_at(n);
        self.input = rest.trim_start();
        head
    }
    fn eat(&mut self, token: &str) -> bool {
        if self.input.starts_with(token) {
            self.take(token.len());
            true
        } else {
            false
        }
    }
    fn require(&mut self, token: &str) -> Result<()> {
        if self.eat(token) {
            Ok(())
        } else {
            invalid(format!("expected {token:?} in expression"))
        }
    }
    fn expression(&mut self, min: u8) -> Result<Expr> {
        self.depth += 1;
        if self.depth > 128 {
            return invalid("expression nesting too deep");
        }
        let mut left = self.primary()?;
        while let Some(token) = [
            "||", "&&", "==", "!=", "<=", ">=", "**", "and", "or", "<", ">", "+", "-", "*", "/",
            "%", "^",
        ]
        .into_iter()
        .find(|t| {
            self.input.strip_prefix(t).is_some_and(|rest| {
                !matches!(*t, "and" | "or")
                    || !rest.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
            })
        }) {
            let (op, prec) = Binary::parse(token).unwrap();
            if prec < min {
                break;
            }
            self.take(token.len());
            let outer = self.skipped;
            self.skipped |= left.constant().and_then(|v| op.shortcut(v)).is_some();
            let right = self.expression(if op == Binary::Pow { prec } else { prec + 1 })?;
            self.skipped = outer;
            if !outer {
                left = Expr::binary(op, left, right)?;
            }
        }
        self.depth -= 1;
        Ok(left)
    }

    fn primary(&mut self) -> Result<Expr> {
        if self.eat("(") {
            let x = self.expression(1)?;
            self.require(")")?;
            return Ok(x);
        }
        if self.eat("-") {
            return Expr::binary(
                Binary::Sub,
                Expr::literal(Number::Int(0)),
                self.expression(7)?,
            );
        }
        if self.eat("+") {
            return self.expression(7);
        }
        if self.eat("!") || self.eat("not ") {
            let x = self.expression(7)?;
            return Ok(match x.constant() {
                Some(v) => Expr::literal(Number::boolean(!v.truth())),
                None => Expr::make(Node::Not(x))?,
            });
        }
        if self
            .input
            .starts_with(|c: char| c.is_ascii_digit() || c == '.')
        {
            let bytes = self.input.as_bytes();
            let mut n = bytes
                .iter()
                .take_while(|c| c.is_ascii_digit() || **c == b'.')
                .count();
            if matches!(bytes.get(n), Some(b'e' | b'E')) {
                n += 1;
                if matches!(bytes.get(n), Some(b'+' | b'-')) {
                    n += 1;
                }
                n += bytes[n..].iter().take_while(|c| c.is_ascii_digit()).count();
            }
            let literal = self.take(n);
            let bad = || Error(format!("invalid numeric literal {literal:?}"));
            let x = if literal.contains(['.', 'e', 'E']) {
                Number::real(literal.parse().map_err(|_| bad())?)?
            } else {
                Number::Int(literal.parse().map_err(|_| bad())?)
            };
            return Ok(Expr::literal(x));
        }
        let size = self
            .input
            .bytes()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == b'_' || *c == b'.')
            .count();
        if size == 0 {
            return invalid(format!("expected expression at {:?}", self.input));
        }
        let name = self.take(size);
        if self.eat("(") {
            let func = Function::parse(name)?;
            let x = self.expression(1)?;
            let y = if self.eat(",") {
                Some(self.expression(1)?)
            } else {
                None
            };
            self.require(")")?;
            if matches!(func, Function::Two(_) | Function::Min | Function::Max) != y.is_some() {
                return invalid(format!("wrong number of arguments for {name}"));
            }
            if !self.skipped
                && matches!(
                    func,
                    Function::One(_)
                        | Function::Two(_)
                        | Function::Abs
                        | Function::Round(_)
                        | Function::Min
                        | Function::Max
                )
                && let Some(a) = x.constant()
                && y.as_ref().is_none_or(|v| v.constant().is_some())
            {
                return Ok(Expr::literal(func.apply(
                    a,
                    y.as_ref().and_then(Expr::constant),
                    None,
                )?));
            }
            return Expr::make(Node::Call(func, x, y));
        }
        if let Some(value) = builtin(name) {
            return Ok(Expr::literal(value));
        }
        if let Some(field) = Field::parse(name) {
            return Expr::make(Node::Live(field));
        }
        let (key, member) = name.split_once('.').unwrap_or((name, ""));
        match self.symbols.get(key) {
            Some(Binding::Slot(i) | Binding::Index(i)) if member.is_empty() => {
                Expr::make(Node::Slot(*i))
            }
            Some(Binding::Alias(x)) if member.is_empty() => Ok(x.clone()),
            Some(&Binding::Group(h)) => Expr::make(Node::Group(h, GroupField::parse(member)?)),
            Some(&Binding::Result { slot, bins, .. }) => {
                let select = match member {
                    "samples" => Selector::Samples,
                    "time" => Selector::Time,
                    "lag" => Selector::Lag,
                    "atoms" => Selector::Atoms,
                    "" if bins.is_none() => Selector::Scalar,
                    "" if self.eat("[") => {
                        let index = self.expression(1)?;
                        self.require("]")?;
                        if let Some(n) = index.constant()
                            && n.integer::<usize>("RDF bin")? >= bins.unwrap()
                        {
                            return invalid(format!("RDF bin {n} out of bounds for {key}"));
                        }
                        Selector::Bin(index)
                    }
                    "" => return invalid(format!("RDF {key} needs a bin index")),
                    _ => return invalid(format!("unknown result field {name:?}")),
                };
                Expr::make(Node::Read(slot, select))
            }
            _ => invalid(format!(
                "unknown name {name:?} (use prior declarations, forward and circular references are forbidden)"
            )),
        }
    }
}
