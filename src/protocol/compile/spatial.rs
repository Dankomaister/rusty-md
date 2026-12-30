use super::*;
use crate::spatial::{AtomProperty, Comparison};
use lexer::Word;
use setup::Unit;
use space::{Operation, Primitive};

impl Compiler<'_> {
    fn new_name(&self, name: &str) -> Result<()> {
        expr::check_name(name)?;
        if self.symbols.contains_key(name) {
            return invalid(format!("duplicate name {name:?}"));
        }
        Ok(())
    }

    pub(super) fn region_ref(&self, name: &str) -> Result<Handle> {
        match self.symbols.get(name) {
            Some(&Binding::Region(h)) => Ok(h),
            _ => invalid(format!(
                "unknown region {name:?}; forward or circular dependency"
            )),
        }
    }

    fn group_ref(&self, name: &str) -> Result<Handle> {
        match self.symbols.get(name) {
            Some(&Binding::Group(h)) => Ok(h),
            _ => invalid(format!(
                "unknown group {name:?}; forward or circular dependency"
            )),
        }
    }

    pub(super) fn region(&mut self, args: &mut Args<'_>) -> Result<Instruction> {
        let name = args.take("region name")?;
        self.new_name(name)?;
        let def = self.region_definition(args)?;
        let h = Handle {
            slot: self.regions,
            need: def.need(),
        };
        self.regions += 1;
        self.symbols.insert(name.into(), Binding::Region(h));
        Ok(Instruction::Region(h.slot, def))
    }

    pub(super) fn region_definition(&self, args: &mut Args<'_>) -> Result<RegionPlan> {
        let kind = args.take("region shape or operation")?;
        let def = match kind {
            "union" | "intersect" | "difference" | "complement" => {
                let op = match kind {
                    "union" => Operation::Union,
                    "intersect" => Operation::Intersect,
                    "difference" => Operation::Difference,
                    _ => Operation::Complement,
                };
                let a = self.region_ref(args.take("first region")?)?;
                let b = if kind == "complement" {
                    None
                } else {
                    Some(self.region_ref(args.take("second region")?)?)
                };
                RegionPlan::Combine(op, a, b, args.eat("periodic"))
            }
            _ => {
                // Offsets and arities in the canonical parameter array.
                let (shape, keys): (_, &[(&str, usize, usize)]) = match kind {
                    "sphere" => (Primitive::Sphere, &[("center", 0, 3), ("radius", 3, 1)]),
                    "block" => (Primitive::Block, &[("lo", 0, 3), ("hi", 3, 3)]),
                    "ellipsoid" => (Primitive::Ellipsoid, &[("center", 0, 3), ("axes", 3, 3)]),
                    "plane" => (Primitive::Plane, &[("point", 0, 3), ("normal", 3, 3)]),
                    "cylinder" => (
                        Primitive::Cylinder,
                        &[("from", 0, 3), ("to", 3, 3), ("radius", 6, 1)],
                    ),
                    "cone" => (
                        Primitive::Cone,
                        &[("from", 0, 3), ("to", 3, 3), ("radii", 6, 2)],
                    ),
                    "prism" => (
                        Primitive::Prism,
                        &[("origin", 0, 3), ("a", 3, 3), ("b", 6, 3), ("c", 9, 3)],
                    ),
                    _ => return invalid(format!("unknown region shape {kind:?}")),
                };
                let mut values = vec![None; keys.iter().map(|t| t.2).sum()];
                for _ in keys {
                    let key = args.take("region parameter")?;
                    let &(_, i, n) = keys
                        .iter()
                        .find(|t| t.0 == key)
                        .ok_or_else(|| Error(format!("unexpected {kind} parameter {key:?}")))?;
                    if values[i].is_some() {
                        return invalid(format!("duplicate region parameter {key:?}"));
                    }
                    let entries = &mut values[i..i + n];
                    for x in entries.iter_mut() {
                        *x = Some(self.expr(args)?);
                    }
                    if key != "normal" {
                        let factor = Unit::Distance.factor(args.take("distance unit")?)?;
                        for v in entries.iter_mut() {
                            *v = Some(v.take().unwrap().scaled(factor)?);
                        }
                    }
                }
                RegionPlan::Primitive(
                    shape,
                    values.into_iter().map(Option::unwrap).collect(),
                    args.eat("periodic"),
                )
            }
        };
        def.validate()?;
        Ok(def)
    }

    pub(super) fn group(&mut self, args: &mut Args<'_>) -> Result<Instruction> {
        let dynamic = args.eat("dynamic");
        let name = args.take("group name")?;
        self.new_name(name)?;
        let select = self.selection(std::mem::take(&mut args.0))?;
        let h = Handle {
            slot: self.groups,
            need: if dynamic { select.need() } else { Need::Forces },
        };
        self.groups += 1;
        self.symbols.insert(name.into(), Binding::Group(h));
        Ok(Instruction::Group(h.slot, select, dynamic))
    }

    fn anonymous_group(&mut self, select: Predicate) -> Handle {
        if let Predicate::Member(h) = select {
            return h;
        }
        let h = Handle {
            slot: self.groups,
            need: select.need(),
        };
        self.groups += 1;
        self.anonymous
            .push(Instruction::Group(h.slot, select, true));
        h
    }

    pub(super) fn filter(&mut self, args: &mut Args<'_>) -> Result<Option<Handle>> {
        if args.eat("group") {
            return self.group_ref(args.take("group name")?).map(Some);
        }
        if !args.eat("select") {
            return Ok(None);
        }
        let end = args
            .0
            .iter()
            .position(|w| !w.quoted && matches!(w.text.as_str(), "to" | "every" | "as" | "flush"))
            .unwrap_or(args.0.len());
        let pred = self.selection(&args.0[..end])?;
        args.0 = &args.0[end..];
        Ok(Some(self.anonymous_group(pred)))
    }

    pub(super) fn exclusion(&mut self, args: &mut Args<'_>) -> Result<Handle> {
        if args.eat("group") {
            return self.group_ref(args.take("group name")?);
        }
        let p = if args.eat("select") {
            let source = args.expression()?;
            let words = source
                .split_whitespace()
                .map(|s| Word {
                    text: s.into(),
                    quoted: false,
                })
                .collect::<Vec<_>>();
            self.selection(&words)?
        } else if args.eat("element") {
            Predicate::Element(args.take("element")?.to_owned())
        } else if args.eat("all") {
            Predicate::All
        } else {
            return invalid("avoid expects all, element, group or select (predicate)");
        };
        Ok(self.anonymous_group(p))
    }

    pub(super) fn selection(&self, words: &[Word]) -> Result<Predicate> {
        let mut tokens = Vec::new();
        // Keep function calls like id(0) intact. Parentheses attached to
        // Boolean operands or enclosing a numeric expression become tokens.
        let mut push = |s: &str| {
            tokens.push(Word {
                text: s.into(),
                quoted: false,
            })
        };
        for w in words {
            let mut s = w.text.as_str();
            while let Some(t) = s.strip_prefix('(') {
                push("(");
                s = t;
            }
            let mut depth = 0;
            let mut last = s.len();
            for (i, c) in s.char_indices() {
                if c == '(' {
                    depth += 1;
                }
                if c == ')' {
                    if depth == 0 {
                        last = i;
                        break;
                    }
                    depth -= 1;
                }
            }
            if last != 0 {
                push(&s[..last]);
            }
            for c in s[last..].chars() {
                if c != ')' {
                    return invalid("expected whitespace between selection predicates");
                }
                push(")");
            }
        }
        if tokens.len() > 512 {
            return invalid("selection too large");
        }
        let mut args = Args(&tokens);
        let pred = self.predicate(&mut args, 1, 0)?;
        args.finish()?;
        Ok(pred)
    }

    fn predicate(&self, args: &mut Args<'_>, min: u8, depth: usize) -> Result<Predicate> {
        if depth >= 64 {
            return invalid("selection nesting too deep");
        }
        let mut a = self.primary(args, depth + 1)?;
        while let Some(op @ ("and" | "or")) = args.peek() {
            let prec = if op == "and" { 2 } else { 1 };
            if prec < min {
                break;
            }
            args.eat(op);
            let b = self.predicate(args, prec + 1, depth + 1)?;
            a = if op == "and" {
                Predicate::And(Box::new(a), Box::new(b))
            } else {
                Predicate::Or(Box::new(a), Box::new(b))
            };
        }
        Ok(a)
    }

    pub(super) fn distance(&self, args: &mut Args<'_>) -> Result<Expr> {
        self.expr(args)?
            .scaled(Unit::Distance.factor(args.take("distance unit")?)?)
    }

    fn primary(&self, args: &mut Args<'_>, depth: usize) -> Result<Predicate> {
        if depth > 64 {
            return invalid("selection nesting too deep");
        }
        let name = args.take("selection predicate")?;
        Ok(match name {
            "(" => {
                let p = self.predicate(args, 1, depth)?;
                args.require(")")?;
                p
            }
            "all" => Predicate::All,
            "not" => Predicate::Not(Box::new(self.primary(args, depth + 1)?)),
            "element" => Predicate::Element(args.take("element")?.to_owned()),
            "inside" => Predicate::Inside(self.region_ref(args.take("region name")?)?),
            "group" => Predicate::Member(self.group_ref(args.take("group name")?)?),
            "within" => {
                let radius = self.distance(args)?;
                if radius.constant().is_some_and(|x| !positive(x.float())) {
                    return invalid("within needs a positive distance");
                }
                args.require("of")?;
                Predicate::Within(radius, Box::new(self.primary(args, depth + 1)?))
            }
            _ => {
                use AtomProperty::*;
                let (property, unit) = match name {
                    "id" => (None, None),
                    "mass" => (Some(Mass), Some(Unit::Mass)),
                    "x" | "y" | "z" => (Some(Position(axis(name))), Some(Unit::Distance)),
                    "vx" | "vy" | "vz" => (Some(Velocity(axis(name))), Some(Unit::Speed)),
                    "fx" | "fy" | "fz" => (Some(Force(axis(name))), Some(Unit::Force)),
                    "speed" => (Some(Speed), Some(Unit::Speed)),
                    "force" => (Some(ForceNorm), Some(Unit::Force)),
                    "kinetic" => (Some(Kinetic), Some(Unit::Energy)),
                    _ => return invalid(format!("unknown selection predicate {name:?}")),
                };
                let cmp = match args.peek() {
                    Some("<") => Comparison::Lt,
                    Some("<=") => Comparison::Le,
                    Some("==") => Comparison::Eq,
                    Some(">=") => Comparison::Ge,
                    Some(">") => Comparison::Gt,
                    Some("!=") => Comparison::Ne,
                    _ if property.is_none() => {
                        return Ok(Predicate::Id(Comparison::Eq, self.expr(args)?));
                    }
                    _ => return invalid("expected property comparison"),
                };
                args.take("comparison")?;
                let mut v = self.expr(args)?;
                if let Some(unit) = unit {
                    v = v.scaled(unit.factor(args.take("property unit")?)?)?;
                }
                if let Some(p) = property {
                    Predicate::Property(p, cmp, v)
                } else {
                    Predicate::Id(cmp, v)
                }
            }
        })
    }
}

fn axis(name: &str) -> usize {
    usize::from(name.as_bytes()[name.len() - 1] - b'x')
}
