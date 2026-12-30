use super::{Geometry, Group, SpatialState};
use crate::random::Stream;
use crate::simulation::Need;
use crate::{
    Atom, AtomId, Edit, Error, KB, MASS_VELOCITY_TO_EV, Result, Simulation, Vec3, invalid, positive,
};

/// One random insertion. Proposals are uniform by volume conditional on
/// all exclusions. A seed and event ordinal determine the two independent
/// streams for position trials and velocity. No external RNG is advanced.
#[derive(Clone)]
pub struct Insertion {
    /// Element to insert.
    pub species: String,
    /// Mass in amu, initially the standard atomic weight.
    pub mass: f64,
    /// Region resolved once before all placement trials.
    pub region: Geometry,
    /// Seed for this stream of events.
    pub seed: u64,
    /// Prescribed velocity or drift of the Maxwell distribution in Å/fs.
    pub velocity: Vec3,
    /// Optional positive kinetic temperature in K for a Maxwell draw.
    pub temperature: Option<f64>,
    /// Maximum total proposals, including misses in a Boolean construction.
    pub attempts: usize,
    /// Minimum distances in Å to any periodic image of the specified groups.
    pub avoid: Vec<(Group, f64)>,
}

/// Accepted placement, with contacts measured *before* inserting the atom.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// Fresh stable ID.
    pub id: AtomId,
    /// One-based proposal count.
    pub attempts: usize,
    /// Unwrapped position in Å.
    pub position: Vec3,
    /// Velocity in Å/fs.
    pub velocity: Vec3,
    /// Center and radius of a spherical source, when applicable.
    pub sphere: Option<(Vec3, f64)>,
    /// Nearest distance to each exclusion group, absent for empty groups.
    pub closest: Vec<Option<f64>>,
}

impl Insertion {
    /// Stationary proposals of the given element with 1,000 trials and
    /// no minimum distances beyond rejecting coincidences.
    pub fn new(element: &str, region: impl Into<Geometry>, seed: u64) -> Result<Self> {
        let atom = Atom::new(element, [0.; 3])?;
        Ok(Self {
            species: atom.species,
            mass: atom.mass,
            region: region.into(),
            seed,
            velocity: [0.; 3],
            temperature: None,
            attempts: 1000,
            avoid: Vec::new(),
        })
    }

    fn propose(&self, state: SpatialState<'_>, event: u64) -> Result<Placement> {
        if self.attempts == 0
            || !positive(self.mass)
            || !self.velocity.iter().all(|v| v.is_finite())
        {
            return invalid("insertion needs positive attempts and mass and finite velocity");
        }
        let mut velocity = self.velocity;
        if let Some(t) = self.temperature {
            let variance = KB * t / (self.mass * MASS_VELOCITY_TO_EV);
            if !positive(variance) {
                return invalid("Maxwell insertion needs a positive representable temperature");
            }
            // Domain separation keeps retries, SVR and initial thermalization
            // from changing the velocity for this event.
            let mut rng = Stream::new(self.seed ^ 0x56454c4f43495459, event);
            for v in &mut velocity {
                *v += variance.sqrt() * rng.normal();
            }
        }
        let s = state.system();
        let shape = self.region.resolve(state)?;
        let sampler = shape.sampler(&s.cell)?;
        let sphere = shape.sphere_parameters();
        let masks = self
            .avoid
            .iter()
            .map(|(g, min)| {
                if !min.is_finite() || *min < 0. {
                    return invalid("minimum separation must be finite and nonnegative");
                }
                g.mask(state)
            })
            .collect::<Result<Vec<_>>>()?;
        let direct_radius2 = s.cell.direct_radius2();
        let mut distances = vec![f64::INFINITY; masks.len()];
        let mut rng = Stream::new(self.seed ^ 0x504f534954494f4e, event);
        let mut inside = 0;
        'trial: for attempts in 1..=self.attempts {
            let Some(position) = sampler.propose(&mut rng)? else {
                continue;
            };
            inside += 1;
            if state.contacts(position, &masks, &mut distances, direct_radius2)? {
                continue;
            }
            for ((&r2, (_, min)), mask) in distances.iter().zip(&self.avoid).zip(&masks) {
                let distance = r2.sqrt();
                if (distance - min).abs() <= 16. * f64::EPSILON * min {
                    // A strict minimum admits equality. Only at a possible
                    // tie revisit the selected rows before rounding.
                    for (&p, &keep) in s.positions.iter().zip(mask.iter()) {
                        if keep != 0 && s.cell.contact_at_edge(position, p, *min, false)? {
                            continue 'trial;
                        }
                    }
                } else if distance < *min {
                    continue 'trial;
                }
            }
            let closest = distances
                .into_iter()
                .map(|r| r.is_finite().then(|| r.sqrt()))
                .collect();
            return Ok(Placement {
                id: 0,
                attempts,
                position,
                velocity,
                sphere,
                closest,
            });
        }
        let last = distances.iter().map(|r| r.sqrt()).collect::<Vec<_>>();
        let minima = self.avoid.iter().map(|(_, r)| r).collect::<Vec<_>>();
        Err(Error(format!(
            "failed to place {} at step {} in {} attempts ({inside} inside region, sphere {sphere:?}, last contacts {last:?} A, minima {minima:?} A); check positive volume and available space",
            self.species, state.step, self.attempts
        )))
    }
}

impl Simulation {
    /// Draw one point uniformly in a fixed or live region on the selected
    /// backend. The seed and draw number have the semantics of
    /// [super::Region::sample]. This does not edit the trajectory, advance
    /// its clock, or consume an insertion event.
    pub fn sample_region(
        &mut self,
        region: &Geometry,
        seed: u64,
        draw: u64,
        attempts: usize,
    ) -> Result<Vec3> {
        self.require_valid()?;
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu_mut() {
            return g.sample_region(region, seed, draw, attempts);
        }
        region
            .resolve(self.spatial()?)?
            .sample(&self.system().cell, seed, draw, attempts)
    }

    /// Insert one atom with an explicit event ordinal, independent of MD
    /// sampling and absolute step. A failure consumes no ID or random draw
    /// in any other event, and preserves the complete starting state.
    pub fn insert_in(&mut self, spec: &Insertion, event: u64) -> Result<Placement> {
        self.place(spec, event, self.options().sampling.at(self.step()))
    }

    pub(crate) fn place(&mut self, spec: &Insertion, event: u64, need: Need) -> Result<Placement> {
        self.require_valid()?;
        #[cfg(feature = "cuda")]
        if let Some(g) = self.gpu_mut() {
            return g.place(spec, event, need);
        }
        let mut proposal = spec.propose(self.spatial()?, event)?;
        let atom = Atom {
            species: spec.species.clone(),
            position: proposal.position,
            velocity: proposal.velocity,
            mass: spec.mass,
        };
        proposal.id = self.change(Edit::Insert(atom), need, None)?.unwrap();
        Ok(proposal)
    }
}
