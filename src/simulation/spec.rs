//! Backend-independent initial state and physical parameters.
use super::*;

/// Optional setup operations executed by the selected backend before MD.
/// Replication precedes a requested Maxwell draw. Supplied velocities are
/// preserved when no draw is requested.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Initialization {
    /// Number of copies along each lattice vector.
    pub repeats: Option<[usize; 3]>,
    /// Temperature in K and the seed for the initial velocity stream.
    pub thermal: Option<(f64, u64)>,
}

impl Initialization {
    pub(crate) fn prepare(self, system: &mut System) -> Result<()> {
        if let Some(repeats) = self.repeats {
            *system = system.replicate(repeats)?;
        }
        if let Some((t, seed)) = self.thermal {
            system.thermalize(t, seed)?;
        }
        Ok(())
    }
}

/// Physical specification shared by Rust trajectories and input protocols.
/// Execution choices are supplied when starting the simulation.
#[derive(Clone, Debug)]
pub struct SimulationSpec {
    /// Initial conditions, including atom IDs and velocities.
    pub system: System,
    /// Interaction model.
    pub potential: Potential,
    /// Integration step in fs.
    pub dt: f64,
    /// Neighbor buffer in Å.
    pub skin: f64,
    /// Initial ensemble. See [Simulation::set_ensemble] for subsequent segments.
    pub ensemble: Ensemble,
}

impl SimulationSpec {
    /// Start with the same physical defaults as [Settings].
    pub fn new(system: System, potential: impl Into<Potential>) -> Self {
        let options = Settings::default();
        Self {
            system,
            potential: potential.into(),
            dt: options.dt,
            skin: options.skin,
            ensemble: options.ensemble,
        }
    }

    /// Compile the program for the selected backend.
    pub fn start(self, backend: Backend, workers: usize, sampling: Sampling) -> Result<Simulation> {
        self.start_with(backend, workers, sampling, Initialization::default())
    }

    /// Run initial replication and velocity generation on the chosen backend.
    pub fn start_with(
        self,
        backend: Backend,
        workers: usize,
        sampling: Sampling,
        initial: Initialization,
    ) -> Result<Simulation> {
        Simulation::build(
            self.system,
            self.potential,
            Settings {
                dt: self.dt,
                skin: self.skin,
                ensemble: self.ensemble,
                backend,
                workers,
                sampling,
            },
            initial,
        )
    }

    // Shared by compiler preflight, trajectory setup and candidate edits.
    pub(crate) fn check_state(system: &System, dt: f64, skin: f64) -> Result<f64> {
        if !positive(dt) || !skin.is_finite() || skin < 0. {
            return invalid("expected a positive finite timestep and a finite nonnegative skin");
        }
        system.validate()?;
        let kinetic = system.kinetic_energy();
        if !kinetic.is_finite() {
            return invalid("non-finite initial kinetic energy");
        }
        Ok(kinetic)
    }
}

/// Nested observable dependencies, resolved at a segment boundary.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub(crate) enum Need {
    #[default]
    Forces,
    Kinetic,
    Energy,
    Full,
}

impl Sampling {
    pub(crate) fn at(self, step: u64) -> Need {
        match self {
            Self::Kinetic(n) if step.is_multiple_of(n) => Need::Kinetic,
            Self::Energy(n) if step.is_multiple_of(n) => Need::Energy,
            Self::Full(n) if step.is_multiple_of(n) => Need::Full,
            _ => Need::Forces,
        }
    }
}

#[test]
fn one_observation_per_requested_boundary() {
    let mut system = System::read_xyz(crate::corpus::xyz("FeC_set_5")).unwrap();
    system.thermalize(80., 7).unwrap();
    let mut spec = SimulationSpec::new(
        system,
        crate::Nep4::read(crate::corpus::model("FeC_set_5")).unwrap(),
    );
    spec.dt = 0.1;
    spec.ensemble = Ensemble::Svr {
        temperature: 120.,
        tau: 50.,
        seed: 319,
    };
    for backend in crate::test_hardware::backends() {
        let workers = crate::test_hardware::workers_for(backend, 3);
        let mut a = spec
            .clone()
            .start(backend, workers, Sampling::None)
            .unwrap();
        let mut b = spec
            .clone()
            .start(backend, workers, Sampling::Full(1))
            .unwrap();
        for need in [Need::Kinetic, Need::Forces, Need::Energy, Need::Full] {
            a.segment(7, Some(need)).unwrap();
            b.advance(7).unwrap();
            assert_eq!(a.system(), b.system());
            assert_eq!(a.forces(), b.forces());
            if let Some(s) = a.sample() {
                let t = b.sample().unwrap();
                assert_eq!(s.temperature, t.temperature);
                assert_eq!(
                    s.potential,
                    (need >= Need::Energy).then_some(t.potential.unwrap())
                );
                assert_eq!(s.virial, (need == Need::Full).then_some(t.virial.unwrap()));
            } else {
                assert_eq!(need, Need::Forces);
            }
        }
        let stats = a.statistics();
        assert_eq!(stats.force_evaluations, 29);
        assert_eq!(stats.energy_evaluations, 2);
        assert_eq!(stats.virial_evaluations, 1);
    }
}
