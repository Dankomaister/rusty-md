//! Between-segment transactions. No atom-count checks in the integrator.
use super::*;
use crate::{AtomId, atomic_mass};

/// A proposed insertion. The trajectory supplies the ID on acceptance.
#[derive(Clone, Debug, PartialEq)]
pub struct Atom {
    /// Case-sensitive chemical symbol.
    pub species: String,
    /// Unwrapped position in Å.
    pub position: Vec3,
    /// Velocity in Å/fs.
    pub velocity: Vec3,
    /// Mass in amu.
    pub mass: f64,
}

impl Atom {
    /// Create a stationary atom with its default elemental mass.
    pub fn new(species: impl Into<String>, position: Vec3) -> Result<Self> {
        let species = species.into();
        let mass =
            atomic_mass(&species).ok_or_else(|| Error(format!("unknown element {species}")))?;
        Ok(Self {
            species,
            mass,
            position,
            velocity: [0.; 3],
        })
    }
}

/// A change to the set of atoms, between completed MD steps.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    /// Append a new atom.
    Insert(Atom),
    /// Remove one atom by ID. The system must remain nonempty.
    Delete(AtomId),
}

enum Proposal<'a> {
    One(Edit),
    Remove(&'a [u8]),
}

pub(super) type Decision<'a> = dyn FnMut(Frame<'_>) -> bool + 'a;

impl Simulation {
    /// Insert one atom and return its fresh ID. The force at this same
    /// absolute step is ready for the next velocity Verlet kick.
    pub fn insert(&mut self, atom: Atom) -> Result<AtomId> {
        Ok(self
            .change(
                Edit::Insert(atom),
                self.settings().sampling.at(self.step()),
                None,
            )?
            .unwrap())
    }

    /// Remove one atom by ID without changing the order of the survivors.
    pub fn delete(&mut self, id: AtomId) -> Result<()> {
        self.change(
            Edit::Delete(id),
            self.settings().sampling.at(self.step()),
            None,
        )?;
        Ok(())
    }

    /// Evaluate a proposed change, including energy and virial, and let
    /// `accept` inspect the candidate once. Return the affected ID on
    /// acceptance or None on rejection. A rejected or invalid trial leaves
    /// the trajectory, force cache, ID stream and statistics untouched.
    pub fn trial(
        &mut self,
        edit: Edit,
        mut accept: impl FnMut(Frame<'_>) -> bool,
    ) -> Result<Option<AtomId>> {
        self.change(
            edit,
            self.settings().sampling.at(self.step()),
            Some(&mut accept),
        )
    }

    pub(crate) fn change(
        &mut self,
        edit: Edit,
        need: Need,
        decide: Option<&mut Decision<'_>>,
    ) -> Result<Option<AtomId>> {
        self.apply(Proposal::One(edit), need, decide)
    }

    /// Remove all current members atomically. An empty group is a no-op.
    /// The count is returned, and removing the final atom is forbidden.
    pub fn delete_group(&mut self, group: &crate::spatial::Group) -> Result<usize> {
        self.remove_group(group, self.settings().sampling.at(self.step()))
    }

    pub(crate) fn remove_group(
        &mut self,
        group: &crate::spatial::Group,
        need: Need,
    ) -> Result<usize> {
        let mask = group.mask(self.spatial()?)?;
        let n = mask.iter().map(|&m| m as usize).sum();
        if n != 0 {
            self.apply(Proposal::Remove(&mask), need, None)?;
        }
        Ok(n)
    }

    fn apply(
        &mut self,
        edit: Proposal<'_>,
        need: Need,
        decide: Option<&mut Decision<'_>>,
    ) -> Result<Option<AtomId>> {
        self.require_valid()?;
        let evaluation = need.max(self.target_need());
        let current = &self.state;
        let s = &current.system;
        let candidate = self
            .candidate
            .get_or_insert_with(|| Box::new(State::new(s.clone(), current.options, current.cpu)));
        let atoms = &mut candidate.system;
        atoms.positions.clone_from(&s.positions);
        atoms.velocities.clone_from(&s.velocities);
        atoms.species.clone_from(&s.species);
        atoms.masses.clone_from(&s.masses);
        atoms.ids.clone_from(&s.ids);
        let id = match edit {
            Proposal::One(Edit::Insert(atom)) => {
                if atom.species.is_empty() || atom.species.contains(char::is_whitespace) {
                    return invalid("atom species must be a nonempty word");
                }
                let id = self.ids.peek()?;
                atoms.ids.push(id);
                atoms.positions.push(atom.position);
                atoms.velocities.push(atom.velocity);
                atoms.species.push(atom.species);
                atoms.masses.push(atom.mass);
                id
            }
            Proposal::Remove(mask) => {
                let first = atoms.ids[mask.iter().position(|&x| x != 0).unwrap()];
                atoms.retain_mask(mask, 0);
                if atoms.ids.is_empty() {
                    return invalid("cannot delete the last atom");
                }
                first
            }
            Proposal::One(Edit::Delete(id)) => {
                let i = atoms
                    .ids
                    .iter()
                    .position(|&x| x == id)
                    .ok_or_else(|| Error(format!("no atom with ID {id}")))?;
                if atoms.ids.len() == 1 {
                    return invalid("cannot delete the last atom");
                }
                atoms.ids.remove(i);
                atoms.positions.remove(i);
                atoms.velocities.remove(i);
                atoms.species.remove(i);
                atoms.masses.remove(i);
                id
            }
        };
        // A reusable candidate may predate a change of ensemble.
        candidate.options = current.options;
        candidate.prepare()?;
        candidate.trajectory = current.trajectory;
        candidate.results = current.results;
        candidate.step = current.step;
        candidate.stats = current.stats;
        candidate.stats.particle_edits += 1;
        // The previous per-site cost estimates describe unrelated rows.
        candidate.stats.active_workers = 0;
        if !self.program.get_mut().edit(candidate, evaluation, decide)? {
            return Ok(None);
        }
        // Feedback may have needed more reductions than the public sample.
        if evaluation > need {
            if need == Need::Forces {
                candidate.sample = None;
            } else if let Some(sample) = &mut candidate.sample {
                sample.virial = None;
                if need == Need::Kinetic {
                    sample.potential = None;
                }
            }
        }
        if candidate.system.ids.len() > s.ids.len() {
            self.ids.consume();
        }
        std::mem::swap(&mut self.state, candidate);
        #[cfg(feature = "profile-workers")]
        self.update_profiles();
        Ok(Some(id))
    }
}

impl<K: Kernel> Verlet<K> {
    pub(super) fn try_change(
        &mut self,
        s: &mut State,
        need: Need,
        decide: Option<&mut Decision<'_>>,
    ) -> Result<bool> {
        let mut control = self.control;
        control.resize(
            3 * s.system.ids.len(),
            s.kinetic,
            s.options.dt,
            s.options.ensemble,
        );
        let trial = self.evaluator.trial(&s.system)?;
        let evaluator = &mut *trial.evaluator;
        evaluator.rebuild(&s.system, &mut s.stats)?;
        let bath = control.bath_energy();
        evaluator.observe(s, if decide.is_some() { Need::Full } else { need }, bath)?;
        if !s.output.force.iter().flatten().all(|f| f.is_finite()) {
            return invalid("non-finite force after particle edit");
        }
        if let Some(accept) = decide {
            let sample = s.sample.unwrap();
            if !accept(Frame {
                sample,
                system: &s.system,
                forces: &s.output.force,
            }) {
                return Ok(false);
            }
            s.capture(need, bath)?;
        }
        trial.accept();
        self.control = control;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cell, random::Stream};

    #[test]
    fn svr_uses_absolute_draw_and_updated_chi_square_dimension() {
        let (temperature, tau, seed, dt) = (200., 55., 417, 0.3);
        for backend in [Backend::Portable, Backend::Avx512] {
            if !backend.is_available() {
                continue;
            }
            let mut s =
                System::new(Cell::orthorhombic([50.; 3]).unwrap(), ["Ar"], vec![[0.; 3]]).unwrap();
            s.thermalize(100., 5).unwrap();
            let law = Potential::Morse {
                depth: 0.2,
                equilibrium: 3.,
                alpha: 1.1,
                cutoff: 5.,
            };
            let options = Settings {
                backend,
                dt,
                workers: 3,
                sampling: Sampling::Full(1),
                ensemble: Ensemble::Svr {
                    temperature,
                    tau,
                    seed,
                },
                ..Settings::default()
            };
            let mut md = Simulation::new(s, law.clone(), options).unwrap();
            md.advance(17).unwrap();
            for count in [2, 3, 2, 1] {
                if count > md.system().ids.len() {
                    md.insert(Atom::new("Ar", [3.3 * (count - 1) as f64, 0., 0.]).unwrap())
                        .unwrap();
                } else {
                    md.delete(*md.system().ids.last().unwrap()).unwrap();
                }
                let mut nve = Simulation::new(
                    md.system().clone(),
                    law.clone(),
                    Settings {
                        ensemble: Ensemble::Nve,
                        ..options
                    },
                )
                .unwrap();
                nve.advance(1).unwrap();
                let mut rng = Stream::new(seed, md.step() + 1);
                let c = (-dt / tau).exp();
                let noise = (1. - c) * temperature * KB / 2.;
                let k = nve.sample().unwrap().kinetic;
                let x = (c * k).sqrt() + noise.sqrt() * rng.normal();
                let expected = x * x + noise * rng.chi_squared(3 * count - 1);
                md.advance(1).unwrap();
                assert_eq!(md.system().positions, nve.system().positions);
                assert_eq!(md.forces(), nve.forces());
                assert!((md.sample().unwrap().kinetic - expected).abs() < 1e-14);
            }
        }
    }
}
