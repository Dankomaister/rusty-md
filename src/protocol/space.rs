//! Lower spatial definitions at their declaration. Only slots of earlier
//! bindings are accessible. This gives a DAG, even inside repeated blocks.
use super::*;
use crate::spatial::{AtomProperty, Comparison, Selection};

#[derive(Clone, Copy)]
pub(super) struct Handle {
    pub slot: usize,
    pub need: Need,
}

impl Environment {
    pub fn group(&self, h: Handle) -> &Group {
        self.groups[h.slot]
            .as_ref()
            .expect("group declared before use")
    }
    pub fn region(&self, h: Handle) -> &Geometry {
        self.regions[h.slot]
            .as_ref()
            .expect("region declared before use")
    }
}

#[derive(Clone, Copy)]
pub(super) enum GroupField {
    Count,
    Center(usize),
    Radius,
    Temperature,
    Kinetic,
}

impl GroupField {
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "count" | "atoms" => Self::Count,
            "com_x" => Self::Center(0),
            "com_y" => Self::Center(1),
            "com_z" => Self::Center(2),
            "rg" => Self::Radius,
            "temperature" => Self::Temperature,
            "kinetic" => Self::Kinetic,
            _ => return invalid(format!("unknown group field {name:?}")),
        })
    }

    pub fn read(self, g: &Group, state: SpatialState<'_>) -> Result<Number> {
        Number::real(match self {
            Self::Count => return Ok(Number::Int(g.count(state)? as i128)),
            Self::Center(k) => g.moments(state)?.center[k],
            Self::Radius => g.moments(state)?.radius,
            Self::Temperature => g.temperature(state)?,
            Self::Kinetic => g.kinetic(state)?,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) enum Primitive {
    Block,
    Cone,
    Cylinder,
    Ellipsoid,
    Plane,
    Prism,
    Sphere,
}

impl Primitive {
    fn build(self, p: &[f64; 12]) -> Result<Region> {
        let v = |i: usize| [p[i], p[i + 1], p[i + 2]];
        Ok(match self {
            Self::Block => Region::block(v(0), v(3))?,
            Self::Cone => Region::cone(v(0), v(3), p[6], p[7])?,
            Self::Cylinder => Region::cylinder(v(0), v(3), p[6])?,
            Self::Ellipsoid => Region::ellipsoid(v(0), v(3))?,
            Self::Plane => Region::plane(v(0), v(3))?,
            Self::Prism => Region::prism(v(0), [v(3), v(6), v(9)])?,
            Self::Sphere => Region::sphere(v(0), p[3])?,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Union,
    Intersect,
    Difference,
    Complement,
}
pub(super) enum RegionPlan {
    Primitive(Primitive, Vec<Expr>, bool),
    Combine(Operation, Handle, Option<Handle>, bool),
}

fn repeat(r: Geometry, periodic: bool) -> Result<Geometry> {
    if periodic { r.periodic() } else { Ok(r) }
}

impl RegionPlan {
    pub fn need(&self) -> Need {
        match self {
            Self::Primitive(_, x, _) => x.iter().map(Expr::need).max().unwrap_or_default(),
            Self::Combine(_, a, b, _) => a.need.max(b.map_or(Need::Forces, |h| h.need)),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if let Self::Primitive(shape, params, periodic) = self {
            if *periodic && matches!(shape, Primitive::Plane) {
                return invalid("cannot repeat an unbounded plane");
            }
            let mut p = [0.; 12];
            for (dst, x) in p.iter_mut().zip(params) {
                let Some(v) = x.constant() else { return Ok(()) };
                *dst = v.float();
            }
            shape.build(&p)?;
        }
        Ok(())
    }

    pub fn bind(&self, ctx: &Context<'_>) -> Result<Geometry> {
        match *self {
            Self::Primitive(shape, ref params, periodic) => {
                #[cfg(feature = "cuda")]
                if let Some(gpu) = ctx.md.gpu() {
                    use crate::cuda::{Formula, region::*};
                    let mut spec = Spec {
                        code: match shape {
                            Primitive::Block => BLOCK,
                            Primitive::Cone => CONE,
                            Primitive::Cylinder => CYLINDER,
                            Primitive::Ellipsoid => ELLIPSOID,
                            Primitive::Plane => PLANE,
                            Primitive::Prism => PRISM,
                            Primitive::Sphere => SPHERE,
                        },
                        ..Spec::default()
                    };
                    let mut values = Vec::new();
                    for (i, x) in params.iter().enumerate() {
                        if let Some(c) = x.constant() {
                            spec.p[i] = c.float();
                        } else {
                            values.push((i, x.device(ctx)));
                        }
                    }
                    let f = Formula::new(move |b| {
                        let mut op = spec;
                        for (i, x) in &values {
                            op.register[*i] = x.lower(b)? + 1;
                        }
                        Ok(b.shape(op))
                    });
                    if params.iter().all(Expr::fixed_when_captured)
                        && params.iter().any(|x| x.constant().is_none())
                    {
                        gpu.validate_geometry(&f)?;
                    }
                    return repeat(Geometry::device(f), periodic);
                }
                let mut fixed = [0.; 12];
                let mut live: Vec<(usize, expr::Value)> = vec![];
                for (i, x) in params.iter().enumerate() {
                    if x.fixed_when_captured() {
                        fixed[i] = x.eval(ctx)?.float();
                    } else {
                        live.push((i, x.target(ctx)));
                    }
                }
                if live.is_empty() {
                    return repeat(shape.build(&fixed)?.into(), periodic);
                }
                repeat(
                    Geometry::live(move |view| {
                        let mut p = fixed;
                        for (i, evaluate) in &live {
                            p[*i] = evaluate(&view)?.float();
                        }
                        shape.build(&p)
                    }),
                    periodic,
                )
            }
            Self::Combine(op, a, b, periodic) => {
                let left = ctx.env.region(a).clone();
                let right = b.map(|h| ctx.env.region(h).clone());
                repeat(
                    match op {
                        Operation::Union => left.union(right.unwrap()),
                        Operation::Intersect => left.intersect(right.unwrap()),
                        Operation::Difference => left.difference(right.unwrap()),
                        Operation::Complement => left.complement(),
                    },
                    periodic,
                )
            }
        }
    }
}

pub(super) enum Predicate {
    All,
    Element(String),
    Id(Comparison, Expr),
    Property(AtomProperty, Comparison, Expr),
    Member(Handle),
    Inside(Handle),
    Within(Expr, Box<Self>),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Not(Box<Self>),
}

impl Predicate {
    pub fn need(&self) -> Need {
        match self {
            Self::All | Self::Element(_) => Need::Forces,
            Self::Id(_, v) | Self::Property(_, _, v) => v.need(),
            Self::Member(h) | Self::Inside(h) => h.need,
            Self::And(a, b) | Self::Or(a, b) => a.need().max(b.need()),
            Self::Not(a) => a.need(),
            Self::Within(v, a) => v.need().max(a.need()),
        }
    }

    pub fn bind(&self, ctx: &Context<'_>) -> Result<Group> {
        #[cfg(feature = "cuda")]
        if ctx.md.gpu().is_some() {
            use crate::cuda::Formula;
            let compare = |p, op, x: &Expr| {
                let v = x.device(ctx);
                Group::device(Formula::new(move |b| {
                    let k = v.lower(b)?;
                    b.comparison(p, op, k)
                }))
            };
            match self {
                Self::Id(op, x) => return Ok(compare(None, *op, x)),
                Self::Property(p, op, x) => return Ok(compare(Some(*p), *op, x)),
                Self::Within(x, other) => {
                    let v = x.device(ctx);
                    let other = other.bind(ctx)?;
                    return Ok(Group::device(Formula::new(move |b| {
                        let k = v.lower(b)?;
                        b.within(&other, k)
                    })));
                }
                _ => {}
            }
        }
        let param = |v: &Expr,
                     make: Box<dyn Fn(Number) -> Result<Selection> + Send + Sync>|
         -> Result<Group> {
            if v.fixed_when_captured() {
                Ok(Group::dynamic(make(v.eval(ctx)?)?))
            } else {
                let value = v.target(ctx);
                Ok(Group::live(move |s| make(value(&s)?)))
            }
        };
        let bind = |x: &Self| x.bind(ctx);
        Ok(Group::dynamic(match *self {
            Self::All => Selection::All,
            Self::Member(h) => return Ok(ctx.env.group(h).clone()),
            Self::Inside(h) => Selection::Inside(ctx.env.region(h).clone()),
            Self::Element(ref name) => Selection::Element(name.clone()),
            Self::And(ref a, ref b) => Selection::And(bind(a)?, bind(b)?),
            Self::Or(ref a, ref b) => Selection::Or(bind(a)?, bind(b)?),
            Self::Not(ref a) => Selection::Not(bind(a)?),
            Self::Id(op, ref v) => {
                return param(
                    v,
                    Box::new(move |n| Ok(Selection::Id(op, n.integer("atom ID")?))),
                );
            }
            Self::Property(prop, op, ref v) => {
                return param(
                    v,
                    Box::new(move |n| Ok(Selection::Property(prop, op, n.float()))),
                );
            }
            Self::Within(ref v, ref other) => {
                let g = bind(other)?;
                return param(
                    v,
                    Box::new(move |n| Ok(Selection::Within(n.float(), g.clone()))),
                );
            }
        }))
    }
}

#[derive(Clone)]
pub(super) struct RandomInsert {
    pub species: String,
    pub region: Handle,
    pub seed: Expr,
    pub attempts: Expr,
    pub mass: Expr,
    pub velocity: [Expr; 3],
    pub temperature: Option<Expr>,
    pub avoid: Vec<(Handle, Expr)>,
    pub log: Option<PathBuf>,
}

impl RandomInsert {
    pub fn parameters(&self) -> impl Iterator<Item = &Expr> {
        [&self.seed, &self.attempts, &self.mass]
            .into_iter()
            .chain(&self.velocity)
            .chain(&self.temperature)
            .chain(self.avoid.iter().map(|(_, x)| x))
    }
    pub fn need(&self) -> Need {
        let mut need = self.region.need;
        if self.log.is_some() {
            need = need.max(Need::Energy);
        }
        for (h, _) in &self.avoid {
            need = need.max(h.need);
        }
        self.parameters().fold(need, |n, v| n.max(v.need()))
    }
    pub fn resolve(&self, ctx: &Context<'_>) -> Result<Insertion> {
        let mut ins = Insertion::new(
            &self.species,
            ctx.env.region(self.region).clone(),
            self.seed.eval(ctx)?.integer("placement seed")?,
        )?;
        ins.attempts = self.attempts.eval(ctx)?.integer("attempts")?;
        ins.mass = self.mass.eval(ctx)?.float();
        for (v, x) in ins.velocity.iter_mut().zip(&self.velocity) {
            *v = x.eval(ctx)?.float();
        }
        ins.temperature = self
            .temperature
            .as_ref()
            .map(|x| x.eval(ctx).map(Number::float))
            .transpose()?;
        for (h, x) in &self.avoid {
            ins.avoid
                .push((ctx.env.group(*h).clone(), x.eval(ctx)?.float()));
        }
        Ok(ins)
    }
}
