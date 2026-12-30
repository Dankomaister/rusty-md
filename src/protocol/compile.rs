//! Statement grammar, lexical binding, unit normalization and preflight.
use super::{
    lexer::{Args, Line},
    *,
};
use std::collections::BTreeSet;
mod actions;
mod expressions;
mod setup;
mod spatial;
use setup::Setup;

struct Compiler<'a> {
    base: &'a Path,
    source: &'a [Line],
    cursor: usize,
    setup: Setup,
    active: bool,
    files: files::Files,
    symbols: Symbols,
    // The setup prefix has no control flow. A variable that will later
    // change still has a known value here, in source order.
    initial_values: Symbols,
    declarations: BTreeMap<String, usize>,
    variables: usize,
    results: usize,
    groups: usize,
    regions: usize,
    anonymous: Vec<Instruction>,
}

pub(super) fn protocol(
    source: &str,
    path: &Path,
    spec: Option<SimulationSpec>,
) -> Result<Protocol> {
    let source = lexer::lines(source)?;
    let base = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut files = files::Files::default();
    if path.try_exists()? {
        files.input(path)?;
    }
    let mut declarations = BTreeMap::new();
    for line in &source {
        if line.keyword() == "let"
            && let Some(name) = line.words.get(1)
        {
            *declarations.entry(name.text.clone()).or_default() += 1;
        }
    }
    let mut compiler = Compiler::new(base, &source, spec, files, declarations);
    let mut code = compiler.block(0, 0)?;
    let setup = compiler.setup.at;
    let initialization = compiler.setup.initialization;
    let original_cell = compiler.setup.original_cell;
    let mut spec = compiler.setup.finish()?;
    compiler.files.check()?;
    preflight::resolve(&mut code, &spec, &mut vec![None; compiler.variables])?;
    preflight::check(
        &code,
        &spec,
        initialization.repeats,
        compiler.results,
        compiler.variables,
    )?;
    if let Some(cell) = original_cell {
        spec.system.cell = cell;
    }
    let exports = compiler
        .symbols
        .into_iter()
        .filter_map(|(name, b)| {
            if let Binding::Result { slot, .. } = b {
                Some((name, slot))
            } else {
                None
            }
        })
        .collect();
    let initial = plan::analyze(&mut code);
    Ok(Protocol {
        spec,
        initialization,
        materialized: Default::default(),
        path: path.into(),
        files: compiler.files,
        setup,
        code,
        variables: compiler.variables,
        results: compiler.results,
        groups: compiler.groups,
        regions: compiler.regions,
        exports,
        initial,
    })
}

impl<'a> Compiler<'a> {
    fn new(
        base: &'a Path,
        source: &'a [Line],
        spec: Option<SimulationSpec>,
        files: files::Files,
        declarations: BTreeMap<String, usize>,
    ) -> Self {
        Self {
            base,
            source,
            cursor: 0,
            setup: Setup::new(spec),
            active: false,
            files,
            symbols: Symbols::new(),
            initial_values: Symbols::new(),
            declarations,
            variables: 0,
            results: 0,
            groups: 0,
            regions: 0,
            anonymous: Vec::new(),
        }
    }
    fn slot(&mut self) -> usize {
        self.variables += 1;
        self.variables - 1
    }
    fn expr(&self, args: &mut Args<'_>) -> Result<Expr> {
        Expr::parse(&args.expression()?, &self.symbols)
    }

    fn duration(&self, args: &mut Args<'_>, every: bool) -> Result<Length> {
        let value = self.expr(args)?;
        let unit = match args.take("steps or time unit")? {
            "step" | "steps" => None,
            u => Some(setup::Unit::Time.factor(u)?),
        };
        Length::new(value, unit, self.setup.dt, every)
    }
    fn every(&self, args: &mut Args<'_>) -> Result<Option<Length>> {
        if args.eat("every") {
            self.duration(args, true).map(Some)
        } else {
            Ok(None)
        }
    }

    fn declaration(&mut self, args: &mut Args<'_>) -> Result<Option<Instruction>> {
        let dynamic = args.eat("dynamic");
        let name = args.take("variable name")?;
        expr::check_name(name)?;
        args.require("=")?;
        let names = if dynamic || self.active {
            &self.symbols
        } else {
            &self.initial_values
        };
        let x = Expr::parse(&args.rest(), names)?;
        if !self.active {
            self.initial_values
                .insert(name.into(), Binding::Alias(x.clone()));
        }
        if dynamic || (x.constant().is_some() && self.declarations.get(name) == Some(&1)) {
            if self.symbols.contains_key(name) {
                return invalid(format!("duplicate name {name:?}"));
            }
            self.symbols.insert(name.into(), Binding::Alias(x));
            return Ok(None);
        }
        if x.constant().is_none() {
            self.setup.ready()?;
            self.active = true;
        }
        let slot = match self.symbols.get(name) {
            Some(Binding::Slot(slot)) => *slot,
            Some(_) => return invalid(format!("cannot assign to {name:?}")),
            None => {
                let slot = self.slot();
                self.symbols.insert(name.into(), Binding::Slot(slot));
                slot
            }
        };
        Ok(Some(Instruction::Store(slot, x)))
    }

    fn block(&mut self, depth: usize, loops: usize) -> Result<Block> {
        if depth > 64 {
            return invalid("block nesting exceeds 64 levels");
        }
        let mut code = Vec::new();
        while let Some(line) = self.source.get(self.cursor) {
            self.cursor += 1;
            if line.keyword() == "}" {
                if depth == 0 {
                    return Err(line.at.error("unmatched closing brace"));
                }
                return Ok(code);
            }
            if let Some(instruction) = self
                .statement(line, depth, loops)
                .map_err(|e| line.at.annotate(e))?
            {
                for definition in self.anonymous.drain(..) {
                    code.push(Statement {
                        at: line.at,
                        instruction: definition,
                        after: Need::Forces,
                    });
                }
                code.push(Statement {
                    at: line.at,
                    instruction,
                    after: Need::Forces,
                });
            }
        }
        if depth > 0 {
            return invalid("unclosed block, expected '}'");
        }
        Ok(code)
    }

    fn body(&mut self, depth: usize, loops: usize) -> Result<Block> {
        if self.source.get(self.cursor).map(Line::keyword) != Some("{") {
            return invalid("expected '{' to open block");
        }
        self.cursor += 1;
        let outer = self.symbols.clone();
        let body = self.block(depth + 1, loops)?;
        self.symbols = outer;
        Ok(body)
    }

    fn conditional(
        &mut self,
        args: &mut Args<'_>,
        depth: usize,
        loops: usize,
    ) -> Result<Instruction> {
        let condition = Expr::parse(&args.rest(), &self.symbols)?;
        let yes = self.body(depth, loops)?;
        let mut no = Vec::new();
        if let Some(line) = self
            .source
            .get(self.cursor)
            .filter(|line| line.keyword() == "else")
        {
            self.cursor += 1;
            let mut args = Args(&line.words[1..]);
            if args.eat("if") {
                let instruction = self
                    .conditional(&mut args, depth + 1, loops)
                    .map_err(|e| line.at.annotate(e))?;
                no.push(Statement {
                    at: line.at,
                    instruction,
                    after: Need::Forces,
                });
            } else {
                args.finish().map_err(|e| line.at.annotate(e))?;
                no = self.body(depth, loops).map_err(|e| line.at.annotate(e))?;
            }
        }
        Ok(Instruction::If(condition, yes, no))
    }

    fn for_loop(&mut self, args: &mut Args<'_>, depth: usize, loops: usize) -> Result<Instruction> {
        let name = args.take("loop variable")?;
        expr::check_name(name)?;
        args.require("in")?;
        let source = args.rest();
        let (range, stride) = source.split_once(" by ").unwrap_or((&source, "1"));
        let (start, stop) = range
            .split_once("..")
            .ok_or_else(|| Error("expected range start..stop or start..=stop".into()))?;
        let inclusive = stop.starts_with('=');
        let start = Expr::parse(start, &self.symbols)?;
        let stop = Expr::parse(stop.strip_prefix('=').unwrap_or(stop), &self.symbols)?;
        let stride = Expr::parse(stride, &self.symbols)?;
        for arg in [&start, &stop, &stride] {
            if let Some(n) = arg.constant() {
                n.integer::<i128>("loop bound or stride")?;
            }
        }
        if stride.constant().is_some_and(|x| !x.truth()) {
            return invalid("loop stride must be nonzero");
        }
        let index = self.slot();
        let old = self.symbols.insert(name.into(), Binding::Index(index));
        let body = self.body(depth, loops + 1)?;
        match old {
            Some(binding) => {
                self.symbols.insert(name.into(), binding);
            }
            None => {
                self.symbols.remove(name);
            }
        }
        Ok(Instruction::For {
            index,
            start,
            stop,
            stride,
            inclusive,
            body,
        })
    }

    fn statement(
        &mut self,
        line: &'a Line,
        depth: usize,
        loops: usize,
    ) -> Result<Option<Instruction>> {
        let mut args = Args(&line.words[1..]);
        let key = line.keyword();
        match key {
            "ensemble" => {
                let prefix = !self.active && !self.setup.ensemble_set;
                let names = if prefix {
                    &self.initial_values
                } else {
                    &self.symbols
                };
                let bath = setup::ensemble(&mut args, names, self.setup.dt)?;
                args.finish()?;
                if let Bath::Fixed(start) | Bath::Ramp { start, .. } = bath {
                    if prefix {
                        self.setup.ensemble_set = true;
                        self.setup.bath_at = line.at;
                        self.setup.ensemble = start;
                        if matches!(bath, Bath::Fixed(_)) {
                            return Ok(None);
                        }
                    } else {
                        start.validate_parameters(self.setup.dt)?;
                    }
                }
                self.setup.ready()?;
                self.active = true;
                return Ok(Some(Instruction::Switch(bath)));
            }
            "system" | "potential" | "timestep" => {
                if self.active || depth != 0 {
                    return invalid("setup commands must precede the protocol at top level");
                }
                self.setup(key, line.at, &mut args)?;
                return Ok(None);
            }
            "let" => return self.declaration(&mut args),
            "break" | "continue" if loops == 0 => return invalid(format!("{key} outside a loop")),
            "if" | "for" | "while" | "break" | "continue" | "compute" | "output" | "modify"
            | "run" | "group" | "region" => (),
            _ => {
                return invalid(format!(
                    "unknown or misplaced command {:?}",
                    line.words[0].text
                ));
            }
        }
        self.setup.ready()?;
        self.active = true;
        let instruction = match key {
            "group" => self.group(&mut args)?,
            "region" => self.region(&mut args)?,
            "run" => Instruction::Run(self.duration(&mut args, false)?),
            "compute" => self.compute(&mut args)?,
            "output" => self.output(&mut args, line.at)?,
            "modify" => self.modify(&mut args, line.at)?,
            "if" => self.conditional(&mut args, depth, loops)?,
            "for" => self.for_loop(&mut args, depth, loops)?,
            "while" => {
                let cond = Expr::parse(&args.rest(), &self.symbols)?;
                Instruction::While(cond, self.body(depth, loops + 1)?)
            }
            "break" => Instruction::Break,
            "continue" => Instruction::Continue,
            _ => unreachable!(),
        };
        args.finish()?;
        Ok(Some(instruction))
    }
}
