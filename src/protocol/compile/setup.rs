use super::*;
use crate::{
    Ensemble, Nep4, Potential, Settings, System,
    pair::{Lj, Morse},
};

#[derive(Clone, Copy)]
pub(super) enum Unit {
    Distance,
    InverseDistance,
    Energy,
    Time,
    Temperature,
    Speed,
    Force,
    Mass,
    Integer,
}

impl Unit {
    pub fn factor(self, unit: &str) -> Result<f64> {
        use Unit::*;
        Ok(match (self, unit) {
            (Distance, "A" | "Å")
            | (InverseDistance, "1/A" | "1/Å")
            | (Energy, "eV")
            | (Time, "fs")
            | (Temperature, "K")
            | (Speed, "A/fs" | "Å/fs")
            | (Force, "eV/A" | "eV/Å")
            | (Mass, "amu") => 1.,
            (Distance, "nm") => 10.,
            (InverseDistance, "1/nm") => 0.1,
            (Time, "ps") => 1e3,
            (Time, "ns") => 1e6,
            (Speed, "nm/ps") => 0.01,
            (Speed, "A/ps" | "Å/ps") | (Energy, "meV") => 0.001,
            _ => {
                return invalid(format!(
                    "expected {}, got {unit:?}",
                    match self {
                        Distance => "A, Å or nm",
                        InverseDistance => "1/A, 1/Å or 1/nm",
                        Energy => "eV or meV",
                        Time => "fs, ps or ns",
                        Temperature => "K",
                        Speed => "A/fs, Å/fs, A/ps, Å/ps or nm/ps",
                        Force => "eV/A or eV/Å",
                        Mass => "amu",
                        Integer => "an integer",
                    }
                ));
            }
        })
    }
}

pub(super) fn parameters<const N: usize>(
    args: &mut Args<'_>,
    names: &Symbols,
    keys: [(&str, Unit); N],
) -> Result<[Number; N]> {
    let mut values = [None; N];
    for _ in 0..N {
        let key = args.take("named parameter")?;
        let i = keys
            .iter()
            .position(|&(k, _)| k == key)
            .ok_or_else(|| Error(format!("unexpected parameter {key:?}")))?;
        if values[i].is_some() {
            return invalid(format!("duplicate parameter {key:?}"));
        }
        values[i] = Some(constant(args, names, keys[i].1)?);
    }
    Ok(values.map(Option::unwrap))
}

pub(super) fn constant(args: &mut Args<'_>, names: &Symbols, unit: Unit) -> Result<Number> {
    let value = Expr::parse(&args.expression()?, names)?
        .constant()
        .ok_or_else(|| Error("expected a constant expression".into()))?;
    if matches!(unit, Unit::Integer) {
        return Ok(value);
    }
    Number::real(value.float() * unit.factor(args.take("physical unit")?)?)
}

pub(super) struct Setup {
    pub initialization: crate::Initialization,
    pub original_cell: Option<crate::Cell>,
    pub system: Option<System>,
    pub potential: Option<Potential>,
    pub dt: f64,
    pub skin: f64,
    pub ensemble: Ensemble,
    timestep_set: bool,
    pub ensemble_set: bool,
    pub at: At,
    model_at: At,
    pub bath_at: At,
}

impl Setup {
    pub fn new(spec: Option<SimulationSpec>) -> Self {
        let defaults = Settings::default();
        let loc = At { line: 1, column: 1 };
        if let Some(s) = spec {
            return Self {
                initialization: Default::default(),
                original_cell: None,
                system: Some(s.system),
                potential: Some(s.potential),
                dt: s.dt,
                skin: s.skin,
                ensemble: s.ensemble,
                timestep_set: true,
                ensemble_set: true,
                at: loc,
                model_at: loc,
                bath_at: loc,
            };
        }
        Self {
            initialization: Default::default(),
            original_cell: None,
            system: None,
            potential: None,
            dt: defaults.dt,
            skin: defaults.skin,
            ensemble: defaults.ensemble,
            timestep_set: false,
            ensemble_set: false,
            at: loc,
            model_at: loc,
            bath_at: loc,
        }
    }

    pub fn ready(&self) -> Result<()> {
        if self.system.is_none() {
            return invalid("missing system definition");
        }
        if self.potential.is_none() {
            return invalid("missing potential definition");
        }
        Ok(())
    }

    pub fn check_species(&self, symbol: &str) -> Result<()> {
        if let Some(Potential::Nep4(model)) = &self.potential
            && !model.species().iter().any(|name| name == symbol)
        {
            return invalid(format!("element {symbol:?} missing in NEP4 model"));
        }
        Ok(())
    }

    pub fn finish(self) -> Result<SimulationSpec> {
        self.ready().map_err(|e| self.at.annotate(e))?;
        let s = self.system.as_ref().unwrap();
        s.validate().map_err(|e| self.at.annotate(e))?;
        if !positive(self.dt) || !self.skin.is_finite() || self.skin < 0. {
            return Err(self
                .at
                .error("expected a positive finite timestep and a finite nonnegative skin"));
        }
        // Reject unrepresentable input rows without doing a kinetic reduction
        // or generating any Maxwell draws during compilation.
        if self.initialization.thermal.is_none()
            && s.velocities.iter().zip(&s.masses).any(|(&v, &m)| {
                !(0.5 * crate::MASS_VELOCITY_TO_EV * (m * crate::geometry::dot(v, v))).is_finite()
            })
        {
            return Err(self.at.error("non-finite initial kinetic energy"));
        }
        match *self.potential.as_ref().unwrap() {
            Potential::LennardJones {
                epsilon,
                sigma,
                cutoff,
            } => {
                Lj::new(epsilon, sigma, cutoff).map_err(|e| self.model_at.annotate(e))?;
            }
            Potential::Morse {
                depth,
                alpha,
                equilibrium,
                cutoff,
            } => {
                Morse::new(depth, alpha, equilibrium, cutoff)
                    .map_err(|e| self.model_at.annotate(e))?;
            }
            Potential::Nep4(_) => {
                for symbol in &s.species {
                    self.check_species(symbol)
                        .map_err(|e| self.model_at.annotate(e))?;
                }
            }
        }
        self.ensemble
            .validate_parameters(self.dt)
            .map_err(|e| self.bath_at.annotate(e))?;
        if matches!(self.ensemble, Ensemble::Svr { .. })
            && self.initialization.thermal.is_none()
            && s.velocities.iter().flatten().all(|&x| x == 0.)
        {
            return Err(self.bath_at.error("SVR needs nonzero initial velocities"));
        }
        Ok(SimulationSpec {
            system: self.system.unwrap(),
            potential: self.potential.unwrap(),
            dt: self.dt,
            skin: self.skin,
            ensemble: self.ensemble,
        })
    }
}

impl Compiler<'_> {
    fn input(&mut self, args: &mut Args<'_>) -> Result<PathBuf> {
        let file = self.base.join(args.take("input path")?);
        self.files.input(&file)?;
        Ok(file)
    }

    pub fn setup(&mut self, key: &str, at: At, args: &mut Args<'_>) -> Result<()> {
        use Unit::*;
        match key {
            "system" => {
                if self.setup.system.is_some() {
                    return invalid("duplicate system");
                }
                args.eat("xyz");
                let path = self.input(args)?;
                let mut s = System::read_xyz(&path)
                    .map_err(|e| Error(format!("{}: {e}", path.display())))?;
                let mut seen = BTreeSet::new();
                let (mut temp, mut seed) = (None, None);
                while !args.is_empty() {
                    let key = args.take("system parameter")?;
                    if !seen.insert(key) {
                        return invalid(format!("duplicate system parameter {key}"));
                    }
                    match key {
                        "temperature" => {
                            temp = Some(constant(args, &self.initial_values, Temperature)?.float())
                        }
                        "seed" => {
                            seed = Some(
                                constant(args, &self.initial_values, Integer)?
                                    .integer("thermalization seed")?,
                            )
                        }
                        "skin" => {
                            self.setup.skin =
                                constant(args, &self.initial_values, Distance)?.float();
                            if self.setup.skin < 0. {
                                return invalid("skin must be nonnegative");
                            }
                        }
                        "repeat" => {
                            let mut reps = [0; 3];
                            for n in &mut reps {
                                *n = constant(args, &self.initial_values, Integer)?
                                    .integer("replication factor")?;
                            }
                            // Only static metadata is needed for validating later
                            // analysis ranges and folding the volume expression.
                            self.setup.original_cell = Some(s.cell);
                            s.cell = s.replication_shape(reps)?.0;
                            self.setup.initialization.repeats = Some(reps);
                        }
                        _ => return invalid(format!("unknown system parameter {key:?}")),
                    }
                }
                match (temp, seed) {
                    (Some(t), Some(key)) => {
                        s.check_variance(t)?;
                        self.setup.initialization.thermal = Some((t, key));
                    }
                    (None, None) => (),
                    _ => return invalid("thermalization requires both temperature and seed"),
                }
                self.setup.system = Some(s);
                self.setup.at = at;
            }
            "potential" => {
                if self.setup.potential.is_some() {
                    return invalid("duplicate potential");
                }
                let family = args.take("potential family")?;
                let p = match family {
                    "lj" | "lennard_jones" => {
                        let [epsilon, sigma, cutoff] = parameters(
                            args,
                            &self.initial_values,
                            [
                                ("epsilon", Energy),
                                ("sigma", Distance),
                                ("cutoff", Distance),
                            ],
                        )?
                        .map(Number::float);
                        Potential::LennardJones {
                            epsilon,
                            sigma,
                            cutoff,
                        }
                    }
                    "morse" => {
                        let [depth, alpha, equilibrium, cutoff] = parameters(
                            args,
                            &self.initial_values,
                            [
                                ("depth", Energy),
                                ("alpha", InverseDistance),
                                ("equilibrium", Distance),
                                ("cutoff", Distance),
                            ],
                        )?
                        .map(Number::float);
                        Potential::Morse {
                            depth,
                            alpha,
                            equilibrium,
                            cutoff,
                        }
                    }
                    "nep4" | "nep4_zbl" => {
                        let path = self.input(args)?;
                        let model = Nep4::read(&path)
                            .map_err(|e| Error(format!("{}: {e}", path.display())))?;
                        if family == "nep4_zbl" && model.zbl().is_none() {
                            return invalid("expected a nep4_zbl model");
                        }
                        model.into()
                    }
                    _ => return invalid(format!("unknown potential {family:?}")),
                };
                self.setup.potential = Some(p);
                self.setup.model_at = at;
            }
            "timestep" => {
                if self.setup.timestep_set {
                    return invalid("duplicate timestep");
                }
                self.setup.timestep_set = true;
                self.setup.dt = constant(args, &self.initial_values, Time)?.float();
                if !positive(self.setup.dt) {
                    return invalid("timestep must be positive");
                }
            }
            _ => unreachable!(),
        }
        args.finish()
    }
}

pub(super) fn ensemble(args: &mut Args<'_>, names: &Symbols, dt: f64) -> Result<Bath> {
    let nvt = args.eat("nvt");
    let svr = match args.take("ensemble or thermostat")? {
        "nve" if !nvt => return Ok(Bath::Fixed(Ensemble::Nve)),
        "nhc" => false,
        "svr" => true,
        other => return invalid(format!("unsupported ensemble or thermostat {other:?}")),
    };
    let (mut value, mut tau, mut seed, mut ramp) = (None, None, None, None);
    while !args.is_empty() {
        match args.take("thermostat parameter")? {
            "temperature" if value.is_none() => {
                let x = Expr::parse(&args.expression()?, names)?;
                Unit::Temperature.factor(args.take("temperature unit")?)?;
                if args.eat("to") {
                    let end = constant(args, names, Unit::Temperature)?.float();
                    args.require("over")?;
                    let duration = constant(args, names, Unit::Time)?.float();
                    if !positive(duration) {
                        return invalid("temperature ramp duration must be positive and finite");
                    }
                    if x.constant().is_none() {
                        return invalid("a temperature ramp needs constant endpoints");
                    }
                    ramp = Some((end, duration));
                }
                value = Some(x);
            }
            "tau" if tau.is_none() => tau = Some(constant(args, names, Unit::Time)?.float()),
            "seed" if svr && seed.is_none() => {
                seed = Some(constant(args, names, Unit::Integer)?.integer("SVR seed")?)
            }
            key => return invalid(format!("unknown or duplicate thermostat parameter {key:?}")),
        }
    }
    let value = value.ok_or_else(|| Error("missing target temperature".into()))?;
    let tau = tau.ok_or_else(|| Error("missing thermostat coupling time tau".into()))?;
    if !positive(tau) || !positive(dt / tau) {
        return invalid("thermostat coupling time must be positive and finite");
    }
    let thermostat = if svr {
        Thermostat::Svr(tau, seed.ok_or_else(|| Error("missing SVR seed".into()))?)
    } else {
        Thermostat::Chain(tau)
    };
    let Some(t) = value.constant() else {
        return Ok(Bath::Function { thermostat, value });
    };
    let start = thermostat.at(t.float());
    if let Some((end, duration)) = ramp {
        thermostat.at(end).validate_parameters(dt)?;
        Ok(Bath::Ramp {
            start,
            end,
            duration,
        })
    } else {
        Ok(Bath::Fixed(start))
    }
}
