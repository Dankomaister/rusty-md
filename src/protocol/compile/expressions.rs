//! Rust entry points for the protocol expression and spatial grammars.
//! Group names are lexical and never become simulation-global state.
use super::*;

fn bindings(
    groups: &[(&str, Group)],
    regions: &[(&str, Geometry)],
) -> Result<(Compiler<'static>, Environment)> {
    let mut c = Compiler::new(
        Path::new("."),
        &[],
        None,
        Default::default(),
        Default::default(),
    );
    let mut env = Environment::default();
    Expr::rust_fields(&mut c.symbols)?;
    let mut declare = |name: &str, binding| {
        expr::check_name(name)?;
        if c.symbols.insert(name.to_owned(), binding).is_some() {
            return invalid(format!("duplicate name {name:?}"));
        }
        Ok(())
    };
    for (name, g) in groups {
        declare(
            name,
            Binding::Group(Handle {
                slot: env.groups.len(),
                need: g.1,
            }),
        )?;
        env.groups.push(Some(g.clone()));
    }
    for (name, r) in regions {
        declare(
            name,
            Binding::Region(Handle {
                slot: env.regions.len(),
                need: r.1,
            }),
        )?;
        env.regions.push(Some(r.clone()));
    }
    Ok((c, env))
}

fn words(text: &str) -> Result<Vec<lexer::Word>> {
    let mut lines = lexer::lines(text)?;
    if lines.len() != 1 {
        return invalid("expected one spatial expression");
    }
    Ok(lines.pop().unwrap().words)
}

impl Simulation {
    /// Set a live NVT target in K using a protocol expression. For example
    /// `md.set_temperature_expression("300 + fe.rg", &[("fe", iron)])?`.
    /// Expressions run on the chosen backend, including CUDA, before each
    /// subsequent step. The required reductions are inferred and must be
    /// available at this boundary. In addition to protocol fields, Rust
    /// callers can read `virial_xx` through `virial_zz`, `has_virial` and
    /// `has_chain`. The two flags describe this consumer's sample.
    pub fn set_temperature_expression(
        &mut self,
        text: &str,
        groups: &[(&str, Group)],
    ) -> Result<()> {
        self.require_valid()?;
        let (c, env) = bindings(groups, &[])?;
        let x = Expr::parse(text, &c.symbols)?;
        let ctx = Context {
            md: self,
            env: &env,
            subset: None,
        };
        let need = x.need().max(Need::Kinetic);
        #[cfg(feature = "cuda")]
        if self.gpu().is_some() {
            let formula = x.device(&ctx);
            return self
                .gpu_mut()
                .unwrap()
                .prescribe(formula, need, None, true, None);
        }
        let evaluate = x.target(&ctx);
        self.program_temperature(need, None, move |s| evaluate(&s).map(Number::float))
    }

    /// Compile a protocol expression for [Self::trial_if]. A nonzero
    /// result accepts the proposal. Fields and named groups refer to the
    /// proposed state. Use the same backend for compilation and execution.
    /// For example, `"potential < 0 and fe.count > 1"`.
    pub fn trial_expression(
        &self,
        text: &str,
        groups: &[(&str, Group)],
    ) -> Result<crate::TrialCondition> {
        self.require_valid()?;
        let (c, env) = bindings(groups, &[])?;
        let x = Expr::parse(text, &c.symbols)?;
        let ctx = Context {
            md: self,
            env: &env,
            subset: None,
        };
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            let test = crate::cuda::TrialTest::new(g, x.device(&ctx))?;
            return Ok(crate::TrialCondition::device(test));
        }
        let evaluate = x.target(&ctx);
        Ok(crate::TrialCondition::host(move |s| {
            evaluate(&s).map(Number::truth)
        }))
    }

    /// Compile one live primitive using the protocol's region syntax after
    /// the name. For example `"sphere center fe.com_x fe.com_y fe.com_z A
    /// radius (0.5 * sqrt(5 / 3) * fe.rg) A"`. Combine the returned
    /// geometries with [Geometry::intersect], [Geometry::union] and other
    /// set operations. Cloned dependencies retain their original bindings.
    pub fn geometry_expression(&self, text: &str, groups: &[(&str, Group)]) -> Result<Geometry> {
        self.require_valid()?;
        let (c, env) = bindings(groups, &[])?;
        let tokens = words(text)?;
        let mut args = Args(&tokens);
        let definition = c.region_definition(&mut args)?;
        args.finish()?;
        let mut geometry = definition.bind(&Context {
            md: self,
            env: &env,
            subset: None,
        })?;
        geometry.1 = definition.need();
        Ok(geometry)
    }

    /// Compile a dynamic selection, e.g. `"element C and inside feed"`.
    /// The two slices bind group and region names. Use [Group::capture] to
    /// retain just the matching IDs at one boundary.
    pub fn group_expression(
        &self,
        text: &str,
        groups: &[(&str, Group)],
        regions: &[(&str, Geometry)],
    ) -> Result<Group> {
        self.require_valid()?;
        let (c, env) = bindings(groups, regions)?;
        let selection = c.selection(&words(text)?)?;
        let mut group = selection.bind(&Context {
            md: self,
            env: &env,
            subset: None,
        })?;
        group.1 = selection.need();
        Ok(group)
    }
}
