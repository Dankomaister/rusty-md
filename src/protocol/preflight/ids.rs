//! Static ID and population checks without expanding a repeated system.
use crate::AtomId;
use std::collections::BTreeSet;

pub struct Ids {
    input: Vec<AtomId>,
    issued: Option<usize>,
    removed: BTreeSet<AtomId>,
}

impl Ids {
    pub(super) fn new(input: &[AtomId], repeats: Option<[usize; 3]>) -> Self {
        // The setup compiler already checked the full population against
        // i32::MAX. We count only the IDs generated after the input rows.
        let copies = repeats.map_or(1, |r| r.iter().product());
        let issued = Some((copies - 1) * input.len());
        let mut input = input.to_vec();
        input.sort_unstable();
        Self {
            input,
            issued,
            removed: BTreeSet::new(),
        }
    }

    pub(super) fn forget(&mut self) {
        self.issued = None;
    }

    pub fn len(&self) -> Option<usize> {
        self.issued
            .map(|n| self.input.len() + n - self.removed.len())
    }

    pub(super) fn insert(&mut self) {
        if let Some(n) = &mut self.issued {
            *n += 1;
        }
    }

    pub(super) fn remove(&mut self, id: AtomId) -> bool {
        // Even after an uncertain edit, a deleted ID cannot be reused.
        self.possible(id) && self.removed.insert(id)
    }

    pub fn possible(&self, id: AtomId) -> bool {
        let Some(n) = self.issued else { return true };
        if self.removed.contains(&id) {
            return false;
        }
        let Err(i) = self.input.binary_search(&id) else {
            return true;
        };
        if id <= 0 {
            return false;
        }
        // Invert IdSource's traversal. IDs above the original maximum
        // form a contiguous suffix. After wrapping, subtract the number
        // of original positive IDs passed on the way to this candidate.
        // Deletions do not change this one-based rank. Reinitializing
        // IdSource after replication produces the same remaining order.
        let start = self.input.last().copied().unwrap_or(0).max(0);
        let rank = if id > start {
            (id - start) as u64
        } else {
            let skipped = i - self.input.partition_point(|&x| x <= 0);
            (AtomId::MAX - start + id) as u64 - skipped as u64
        };
        rank <= n as u64
    }
}

#[test]
fn assigned_ids_match_enumeration() {
    use crate::system::IdSource;
    let m = AtomId::MAX;
    let pool = [m - 2, 0, 3, -7, 1, m, AtomId::MIN, 8, m - 1];
    let probes = (-9..=30).chain(m - 5..=m).chain([AtomId::MIN]);
    for mask in 1..1 << pool.len() {
        let input: Vec<_> = pool
            .iter()
            .enumerate()
            .filter_map(|(i, &id)| (mask & (1 << i) != 0).then_some(id))
            .collect();
        for copies in [1, 2, 4] {
            let mut ids = Ids::new(&input, Some([copies, 1, 1]));
            let mut source = IdSource::new(&input);
            let mut live = input.clone();
            for _ in input.len()..input.len() * copies {
                live.push(source.peek().unwrap());
                source.consume();
            }
            // Simulation restarts its allocator from the expanded system.
            // Neither original nor assigned IDs become free on deletion.
            let mut source = IdSource::new(&live);
            for _ in 0..4 {
                assert_eq!(ids.len(), Some(live.len()));
                for id in probes.clone() {
                    assert_eq!(
                        ids.possible(id),
                        live.contains(&id),
                        "{input:?} {id} {live:?}"
                    );
                }
                let old = live.remove(0);
                assert!(ids.remove(old));
                assert!(!ids.remove(old));
                ids.insert();
                live.push(source.peek().unwrap());
                source.consume();
            }
        }
    }
}
