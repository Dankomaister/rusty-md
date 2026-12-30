//! Boundary configuration and the separately specialized driven NVT loop.
use super::*;
use crate::thermostat::Thermostat;

/// Inputs available to a [Simulation::set_temperature_function] callback.
/// These determine the force reductions required *regardless* of output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetInputs {
    /// Time, step, atomic state, forces and kinetic quantities.
    Kinetic,
    /// Also compute the potential energy at every step.
    Energy,
    /// Also compute the configurational virial at every step.
    Full,
}

// None is the ordinary constant-temperature integrator. Only feedback
// owns a function. The ramp is a small, entirely inline value.
pub(super) enum Target {
    Ramp(Ramp),
    Function(Function),
}

pub(super) struct Ramp {
    start: f64,
    end: f64,
    origin: u64,
    duration: f64,
}

pub(super) struct Function {
    need: Need,
    location: Option<String>,
    evaluate: Box<dyn Fn(SpatialState<'_>) -> Result<f64> + Send>,
}

impl Simulation {
    /// Currently configured temperature in K, or None in NVE. During a
    /// program this is the target applied to the last completed step.
    pub fn target_temperature(&self) -> Option<f64> {
        self.try_target_temperature()
            .expect("reading the thermostat target")
    }

    /// Request the current target in K, returning any device error.
    pub fn try_target_temperature(&self) -> Result<Option<f64>> {
        Ok(self.try_settings()?.ensemble.temperature())
    }

    /// Ramp linearly from the current NVT target to `end` K over
    /// `duration` fs starting now, then hold. Each step uses the value at
    /// its start for both thermostat operations. See [Self::set_ensemble]
    /// to replace the program with a constant or change ensembles.
    pub fn set_temperature_ramp(&mut self, end: f64, duration: f64) -> Result<()> {
        let start = self
            .options()
            .ensemble
            .temperature()
            .ok_or_else(|| Error("ramp requires NVT".into()))?;
        if !positive(duration) {
            return invalid("temperature ramp duration must be positive and finite");
        }
        let dt = self.options().dt;
        self.options()
            .ensemble
            .with_temperature(end)?
            .validate_parameters(dt)?;
        let origin = self.step();
        let steps = duration / dt;
        // Use the scheduling convention at decimal endpoints on the grid.
        let duration = if steps.is_finite()
            && steps.round() > 0.
            && (steps.round() - steps).abs() <= 8. * f64::EPSILON * steps
        {
            steps.round() * dt
        } else {
            duration
        };
        self.require_valid()?;
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu_mut() {
            return g.set_ramp(end, duration);
        }
        self.host_mut().temperature = Some(Target::Ramp(Ramp {
            start,
            end,
            origin,
            duration,
        }));
        Ok(())
    }

    /// Prescribe a temperature in K from the current completed state.
    /// The function runs once before each step, including after any edits.
    /// It must return a positive finite value. It remains active across
    /// run splits until replaced by another program or [Self::set_ensemble].
    /// If additional energy or virial input is requested, it must already
    /// be available here, e.g. by selecting [Sampling::Full] for this step.
    /// The configured output schedule is unaffected.
    pub fn set_temperature_function(
        &mut self,
        inputs: TargetInputs,
        function: impl Fn(Frame<'_>) -> f64 + Send + 'static,
    ) -> Result<()> {
        self.set_spatial_temperature_function(inputs, move |state| {
            Ok(function(Frame {
                sample: state.sample.unwrap(),
                system: state.system(),
                forces: state.forces(),
            }))
        })
    }

    /// Prescribe a temperature in K using live groups or regions.
    /// The callback sees the same start-of-step state and requested
    /// observables as [Self::set_temperature_function]. Resolve all group
    /// dependencies against this view. A callback error stops the segment
    /// before the next integration step.
    pub fn set_spatial_temperature_function(
        &mut self,
        inputs: TargetInputs,
        function: impl Fn(SpatialState<'_>) -> Result<f64> + Send + 'static,
    ) -> Result<()> {
        let need = match inputs {
            TargetInputs::Kinetic => Need::Kinetic,
            TargetInputs::Energy => Need::Energy,
            TargetInputs::Full => Need::Full,
        };
        self.program_temperature(need, None, function)
    }

    pub(crate) fn program_temperature(
        &mut self,
        need: Need,
        location: Option<String>,
        function: impl Fn(SpatialState<'_>) -> Result<f64> + Send + 'static,
    ) -> Result<()> {
        self.require_valid()?;
        #[cfg(feature = "cuda")]
        if self.gpu().is_some() {
            return invalid(
                "CUDA cannot execute a host temperature closure. Use a device temperature expression",
            );
        }
        if self.target_temperature().is_none() {
            return invalid("temperature program requires NVT");
        }
        let available = self.sample().as_ref().map_or(Need::Kinetic, Sample::level);
        if need > available.max(self.target_need()) {
            return invalid("sample the required energy or virial before installing this target");
        }
        self.host_mut().temperature = Some(Target::Function(Function {
            need,
            location,
            evaluate: Box::new(function),
        }));
        Ok(())
    }

    pub(super) fn target_need(&self) -> Need {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu() {
            return g.target_need;
        }
        match &self.host().temperature {
            None => Need::Forces,
            Some(Target::Ramp(_)) => Need::Kinetic,
            Some(Target::Function(f)) => f.need,
        }
    }
}

// The prescription is chosen once per segment. In particular a ramp
// constructs no sample or callback frame, even when output is disabled.
trait Prescription {
    fn value<T: Thermostat>(&self, state: &State, control: &T, workers: Workers<'_>)
    -> Result<f64>;
    fn need(&self) -> Need;
    fn location(&self) -> &str {
        ""
    }
}

impl Prescription for Ramp {
    #[inline(always)]
    fn value<T: Thermostat>(&self, s: &State, _: &T, _: Workers<'_>) -> Result<f64> {
        // Integer offsets keep late origins accurate. Interpolate from the
        // nearer endpoint, preserving small positive targets on cooling.
        let elapsed = (s.step - self.origin) as f64 * s.options.dt;
        Ok(if elapsed >= self.duration {
            self.end
        } else {
            let t = elapsed / self.duration;
            if t <= 0.5 {
                self.start + (self.end - self.start) * t
            } else {
                self.end + (self.start - self.end) * (1. - t)
            }
        })
    }

    fn need(&self) -> Need {
        Need::Kinetic
    }
}

impl Prescription for Function {
    fn value<T: Thermostat>(&self, s: &State, control: &T, workers: Workers<'_>) -> Result<f64> {
        let sample = match self.need {
            Need::Full => s.record::<3>(control.bath_energy())?,
            Need::Energy => s.record::<2>(control.bath_energy())?,
            _ => s.record::<1>(control.bath_energy())?,
        };
        (self.evaluate)(s.spatial(Some(sample), workers))
    }

    fn need(&self) -> Need {
        self.need
    }

    fn location(&self) -> &str {
        self.location.as_deref().unwrap_or_default()
    }
}

impl<K: Kernel> Evaluator<K> {
    pub(super) fn driven<T: Thermostat>(
        &mut self,
        control: &mut T,
        s: &mut State,
        target: u64,
        sampling: Sampling,
        observe: &mut Callback<'_>,
        program: &Target,
    ) -> Result<()> {
        match program {
            Target::Ramp(p) => self.prescribed(control, s, target, sampling, observe, p),
            Target::Function(p) => self.prescribed(control, s, target, sampling, observe, p),
        }
    }

    fn prescribed<T: Thermostat, P: Prescription>(
        &mut self,
        control: &mut T,
        s: &mut State,
        target: u64,
        sampling: Sampling,
        observe: &mut Callback<'_>,
        program: &P,
    ) -> Result<()> {
        // Feedback and output share the force evaluation. Only a sampling
        // deadline can require extra reductions beyond those for feedback.
        let mut current = s.options.ensemble.temperature().unwrap();
        let tau = s.options.ensemble.tau().unwrap();
        while s.step < target {
            let step = s.step + 1;
            let next = program
                .value(s, control, Workers::Feedback(&self.team))
                .and_then(|next| {
                    if next != current {
                        s.options.ensemble =
                            control.retarget(next, tau, s.options.dt, s.kinetic)?;
                    }
                    Ok(next)
                });
            current = next.map_err(|e| {
                Error(format!(
                    "{}{e} at step {} before integrating step {step}",
                    program.location(),
                    s.step
                ))
            })?;
            let requested = sampling.at(step);
            match requested.max(program.need()) {
                Need::Full => self.verlet::<T, 3>(control, s, step, true)?,
                Need::Energy => self.verlet::<T, 2>(control, s, step, true)?,
                _ => self.verlet::<T, 0>(control, s, step, false)?,
            }
            s.capture(requested, control.bath_energy())?;
            if let Some(sample) = s.sample {
                observe(s.frame(sample));
            }
        }
        Ok(())
    }
}

#[test]
fn ordinary_temperature_captures_use_constant_segments() {
    let mut gas = System::new(
        crate::Cell::orthorhombic([40.; 3]).unwrap(),
        ["Ar"],
        vec![[0.; 3]],
    )
    .unwrap();
    gas.thermalize(100., 1).unwrap();
    let spec = SimulationSpec::new(
        gas,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 2.,
        },
    );
    for kind in ["nhc", "svr seed 123"] {
        let body = format!(
            "let base = 100
             ensemble {kind} temperature (100 + time) K tau 10 fs
             run 1 step
             for stage in 1..=2 {{
                 let dynamic target = base + 50 * stage
                 ensemble {kind} temperature target K tau 10 fs
                 let base = base + 10
                 run 4 steps
                 output print target_temperature
             }}"
        );
        let protocol = crate::Protocol::from_spec(spec.clone(), &body, "capture.rmd").unwrap();
        for backend in crate::test_hardware::backends() {
            let mut out = vec![];
            let md = protocol.execute(backend, 1, &mut out).unwrap().simulation;
            assert_eq!(out, b"150\n210\n");
            #[cfg(feature = "cuda")]
            if let Some(g) = md.gpu() {
                assert_eq!(g.driven, 0);
            } else {
                assert!(md.host().temperature.is_none());
            }
            #[cfg(not(feature = "cuda"))]
            assert!(md.host().temperature.is_none());
            assert_eq!(md.statistics().force_evaluations, 10);
        }
    }
}

#[test]
fn driven_svr_matches_signed_conditional_law_at_absolute_steps() {
    use crate::{Cell, random::Stream};
    let (dt, tau, seed) = (0.25, 0.4, 577);
    let law = Potential::LennardJones {
        epsilon: 0.,
        sigma: 1.,
        cutoff: 2.,
    };
    for backend in crate::test_hardware::backends() {
        let mut gas =
            System::new(Cell::orthorhombic([40.; 3]).unwrap(), ["Ar"], vec![[0.; 3]]).unwrap();
        gas.thermalize(10., 17).unwrap();
        let mut md = Simulation::new(
            gas,
            law.clone(),
            Settings {
                backend,
                dt,
                ..Settings::default()
            },
        )
        .unwrap();
        md.advance(9).unwrap();
        md.set_ensemble(Ensemble::Svr {
            temperature: 300.,
            tau,
            seed,
        })
        .unwrap();
        let temperature = |step: u64| 1300. + 1200. * (step as f64 * 1.7).sin();
        if matches!(backend, Backend::Cuda(_)) {
            md.set_temperature_expression("1300 + 1200*sin(step*1.7)", &[])
                .unwrap();
        } else {
            md.set_temperature_function(TargetInputs::Kinetic, move |f| temperature(f.sample.step))
                .unwrap();
        }
        let decay = (-dt / tau).exp();
        let mut negatives = 0;
        for step in 10..500 {
            let initial = md.system().kinetic_energy();
            let velocity = md.system().velocities[0];
            let mut rng = Stream::new(seed, step);
            let variance = KB * temperature(step - 1) * (1. - decay) / 2.;
            let signed = (decay * initial).sqrt() + variance.sqrt() * rng.normal();
            let expected = signed.powi(2) + variance * rng.chi_squared(2);
            let alpha = (expected / initial).sqrt().copysign(signed);
            negatives += usize::from(alpha < 0.);
            md.advance(1).unwrap();
            assert!((md.sample().unwrap().kinetic - expected).abs() < 2e-15);
            for (v, w) in velocity.into_iter().zip(md.system().velocities[0]) {
                assert!((w - alpha * v).abs() < 1e-16);
            }
        }
        assert!(negatives > 10);
    }
}
