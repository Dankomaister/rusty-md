//! Single-origin positions aligned to the simulation rows. IDs are matched
//! only after a population change. Leaving a dynamic selection temporarily
//! does not remove a surviving atom from the original cohort.
use crate::{AtomId, Simulation, Vec3};

#[derive(Debug)]
pub(super) struct Cohort {
    population: (u64, u64),
    ids: Vec<AtomId>,
    points: Vec<Vec3>,
    // Empty represents a dense origin, otherwise 1 marks a surviving ID.
    present: Vec<u8>,
}

impl Cohort {
    pub fn new(md: &Simulation, mask: Option<&[u8]>) -> Self {
        Self {
            population: md.population_revision(),
            ids: md.system().ids.clone(),
            points: md.system().positions.clone(),
            present: mask.unwrap_or_default().to_vec(),
        }
    }

    fn align(&mut self, md: &Simulation) {
        self.population = md.population_revision();
        let ids = &md.system().ids;
        if self.ids == *ids {
            return;
        }
        let mut old: Vec<_> = self
            .ids
            .iter()
            .copied()
            .zip(self.points.iter().copied())
            .enumerate()
            .filter_map(|(i, entry)| {
                (self.present.is_empty() || self.present[i] != 0).then_some(entry)
            })
            .collect();
        if !old.is_sorted_by_key(|x| x.0) {
            old.sort_unstable_by_key(|x| x.0);
        }
        self.ids.clone_from(ids);
        self.points.resize(ids.len(), [0.; 3]);
        self.present.clear();
        // Ordered populations need a single merge. Signed, reordered IDs
        // use the same origin with an indexed lookup on the edit boundary.
        let ordered = ids.is_sorted();
        let mut cursor = 0;
        for (i, &id) in ids.iter().enumerate() {
            let found = if ordered {
                while cursor < old.len() && old[cursor].0 < id {
                    cursor += 1;
                }
                old.get(cursor).filter(|x| x.0 == id)
            } else {
                old.binary_search_by_key(&id, |x| x.0).ok().map(|j| &old[j])
            };
            self.present.push(u8::from(found.is_some()));
            self.points[i] = found.map_or([0.; 3], |x| x.1);
        }
        if !self.present.contains(&0) {
            self.present.clear();
        }
    }

    pub fn displacement(&mut self, md: &Simulation, selected: Option<&[u8]>) -> (usize, f64) {
        if md.population_revision() != self.population {
            self.align(md);
        }
        let cohort = (!self.present.is_empty()).then_some(self.present.as_slice());
        md.cpu()
            .displacement(&md.system().positions, &self.points, cohort, selected)
    }
}
