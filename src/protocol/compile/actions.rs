use super::*;
use setup::{Unit, parameters};

impl Compiler<'_> {
    fn result(&self, name: &str) -> Result<(usize, Need)> {
        if let Some(&Binding::Result { slot, need, .. }) = self.symbols.get(name) {
            Ok((slot, need))
        } else {
            invalid(format!("unknown computation {name:?}"))
        }
    }

    pub fn compute(&mut self, args: &mut Args<'_>) -> Result<Instruction> {
        let kind = args.take("computation")?;
        let calc = match kind {
            "sample" => {
                let (slot, need) = self.result(args.take("computation name")?)?;
                return Ok(Instruction::Act(
                    Action::Sample(slot, need),
                    self.every(args)?,
                ));
            }
            "rdf" => {
                let [bins, cutoff] = parameters(
                    args,
                    &self.symbols,
                    [("bins", Unit::Integer), ("cutoff", Unit::Distance)],
                )?;
                Calculation::Scientific(Analysis::Rdf {
                    bins: bins.integer("RDF bins")?,
                    cutoff: cutoff.float(),
                })
            }
            "msd" => Calculation::Scientific(Analysis::Msd),
            "diffusion" => Calculation::Scientific(Analysis::Diffusion),
            "viscosity" => {
                let [t] = parameters(args, &self.symbols, [("temperature", Unit::Temperature)])?;
                Calculation::Scientific(Analysis::Viscosity {
                    temperature: t.float(),
                })
            }
            "value" => Calculation::Value(self.expr(args)?),
            _ => return invalid(format!("unknown computation {kind:?}")),
        };
        if let Calculation::Scientific(a) = calc {
            a.validate(&self.setup.system.as_ref().unwrap().cell)?;
        }
        let name = if args.eat("as") {
            args.take("result name")?
        } else {
            kind
        };
        expr::check_name(name)?;
        if self.symbols.contains_key(name) {
            return invalid(format!("duplicate name {name:?}"));
        }
        let period = self.every(args)?;
        let slot = self.results;
        self.results += 1;
        let bins = match calc {
            Calculation::Scientific(Analysis::Rdf { bins, .. }) => Some(bins),
            _ => None,
        };
        self.symbols.insert(
            name.into(),
            Binding::Result {
                slot,
                bins,
                need: calc.need(),
            },
        );
        Ok(Instruction::Define(slot, calc, period))
    }

    pub fn output(&mut self, args: &mut Args<'_>, at: At) -> Result<Instruction> {
        let format = match args.take("output format")? {
            "xyz" => Format::Xyz,
            "thermo" => Format::Thermo,
            "result" => {
                let name = args.take("result name")?;
                Format::Result(self.result(name)?.0, name.into())
            }
            "print" => {
                let mut cols = Vec::new();
                while !args.is_empty() && !matches!(args.peek(), Some("to" | "every")) {
                    if args.0[0].quoted {
                        cols.push(Column::Text(args.0[0].text.clone()));
                        args.0 = &args.0[1..];
                    } else {
                        cols.push(Column::Numeric(self.expr(args)?));
                    }
                }
                if cols.is_empty() {
                    return invalid("output print needs at least one argument");
                }
                Format::Print(cols)
            }
            f => return invalid(format!("unknown output format {f:?}")),
        };
        let xyz = matches!(format, Format::Xyz);
        let path = if args.eat("to") || (xyz && !args.is_empty() && args.peek() != Some("every")) {
            let path = self.base.join(args.take("output path")?);
            Some(self.files.output(&path, xyz, at)?)
        } else {
            None
        };
        Ok(Instruction::Act(
            Action::Write(format, path),
            self.every(args)?,
        ))
    }

    fn vector(&self, args: &mut Args<'_>, unit: Unit) -> Result<[Expr; 3]> {
        let [a, b, c] = [self.expr(args)?, self.expr(args)?, self.expr(args)?];
        let scale = unit.factor(args.take("vector unit")?)?;
        Ok([a.scaled(scale)?, b.scaled(scale)?, c.scaled(scale)?])
    }

    pub fn modify(&self, args: &mut Args<'_>) -> Result<Instruction> {
        let change = match args.take("modification")? {
            "insert" => {
                let symbol = args.take("element")?;
                self.setup.check_species(symbol)?;
                args.require("at")?;
                let position = self.vector(args, Unit::Distance)?;
                let (mut velocity, mut mass) = (None, None);
                while !args.is_empty() && args.peek() != Some("every") {
                    match args.take("insertion parameter")? {
                        "velocity" if velocity.is_none() => {
                            velocity = Some(self.vector(args, Unit::Speed)?)
                        }
                        "mass" if mass.is_none() => {
                            let expr = self.expr(args)?;
                            Unit::Mass.factor(args.take("mass unit")?)?;
                            if expr.constant().is_some_and(|x| !positive(x.float())) {
                                return invalid("mass must be positive");
                            }
                            mass = Some(expr);
                        }
                        key => {
                            return invalid(format!(
                                "unknown or duplicate insertion parameter {key:?}"
                            ));
                        }
                    }
                }
                let mass = match mass {
                    Some(x) => x,
                    None => Expr::literal(Number::Real(
                        crate::atomic_mass(symbol)
                            .ok_or_else(|| Error(format!("unknown element {symbol:?}")))?,
                    )),
                };
                Change::Insert {
                    species: symbol.into(),
                    position,
                    mass,
                    velocity: velocity
                        .unwrap_or_else(|| std::array::from_fn(|_| Expr::literal(Number::Int(0)))),
                }
            }
            "delete" => {
                args.require("id")?;
                let id = self.expr(args)?;
                if let Some(n) = id.constant() {
                    n.integer::<i64>("atom ID")?;
                }
                Change::Delete(id)
            }
            key => return invalid(format!("unknown modification {key:?}")),
        };
        Ok(Instruction::Act(Action::Modify(change), self.every(args)?))
    }
}
