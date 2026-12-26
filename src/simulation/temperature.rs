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

pub(super) struct Target {
    pub need: Need,
    location: Option<String>,
    evaluate: Box<dyn Fn(Frame<'_>) -> Result<f64> + Send>,
}

impl Simulation {
    /// Currently configured temperature in K, or None in NVE. During a
    /// program this is the target applied to the last completed step.
    pub fn target_temperature(&self) -> Option<f64> {
        self.state.options.ensemble.temperature()
    }

    /// Ramp linearly from the current NVT target to `end` K over
    /// `duration` fs starting now, then hold. Each step uses the value at
    /// its start for both thermostat operations. See [Self::set_ensemble]
    /// to replace the program with a constant or change ensembles.
    pub fn set_temperature_ramp(&mut self, end: f64, duration: f64) -> Result<()> {
        let start = self
            .target_temperature()
            .ok_or_else(|| Error("ramp requires NVT".into()))?;
        if !positive(duration) {
            return invalid("temperature ramp duration must be positive and finite");
        }
        let dt = self.settings().dt;
        self.settings()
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
        // Compute elapsed time from the integer offset. Subtracting two
        // rounded absolute times loses precision late in a trajectory.
        self.program_temperature(Need::Kinetic, None, move |frame| {
            let elapsed = (frame.sample.step - origin) as f64 * dt;
            Ok(if elapsed >= duration {
                end
            } else {
                let t = elapsed / duration;
                if t <= 0.5 {
                    start + (end - start) * t
                } else {
                    end + (start - end) * (1. - t)
                }
            })
        })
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
        let need = match inputs {
            TargetInputs::Kinetic => Need::Kinetic,
            TargetInputs::Energy => Need::Energy,
            TargetInputs::Full => Need::Full,
        };
        self.program_temperature(need, None, move |frame| Ok(function(frame)))
    }

    pub(crate) fn program_temperature(
        &mut self,
        need: Need,
        location: Option<String>,
        function: impl Fn(Frame<'_>) -> Result<f64> + Send + 'static,
    ) -> Result<()> {
        if self.failed {
            return invalid("simulation stopped after a numerical error");
        }
        if self.target_temperature().is_none() {
            return invalid("temperature program requires NVT");
        }
        let available = match self.sample() {
            Some(s) if s.virial.is_some() => Need::Full,
            Some(s) if s.potential.is_some() => Need::Energy,
            _ => Need::Kinetic,
        };
        if need > available.max(self.target_need()) {
            return invalid("sample the required energy or virial before installing this target");
        }
        self.temperature = Some(Target {
            need,
            location,
            evaluate: Box::new(function),
        });
        Ok(())
    }

    pub(super) fn target_need(&self) -> Need {
        self.temperature.as_ref().map_or(Need::Forces, |x| x.need)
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
        // Feedback and output share the force evaluation. Only a sampling
        // deadline can require extra reductions beyond those for feedback.
        let mut current = s.options.ensemble.temperature().unwrap();
        let tau = s.options.ensemble.tau().unwrap();
        while s.step < target {
            let step = s.step + 1;
            let sample = match program.need {
                Need::Full => s.record::<3>(control.bath_energy())?,
                Need::Energy => s.record::<2>(control.bath_energy())?,
                _ => s.record::<1>(control.bath_energy())?,
            };
            let next = (program.evaluate)(s.frame(sample)).and_then(|next| {
                if next != current {
                    s.options.ensemble = control.retarget(next, tau, s.options.dt, s.kinetic)?;
                }
                Ok(next)
            });
            current = next.map_err(|e| {
                Error(format!(
                    "{}{e} at step {} before integrating step {step}",
                    program.location.as_deref().unwrap_or_default(),
                    s.step
                ))
            })?;
            let requested = sampling.at(step);
            match requested.max(program.need) {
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
        let mut out = vec![];
        let md = protocol
            .execute(Backend::Portable, 1, &mut out)
            .unwrap()
            .simulation;
        assert_eq!(out, b"150\n210\n");
        assert!(md.temperature.is_none());
        assert_eq!(md.statistics().force_evaluations, 10);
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
    for backend in [Backend::Portable, Backend::Avx512] {
        if !backend.is_available() {
            continue;
        }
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
        md.set_temperature_function(TargetInputs::Kinetic, move |f| temperature(f.sample.step))
            .unwrap();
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
