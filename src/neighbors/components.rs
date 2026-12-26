//! Avoid common cell translations in disconnected groups of packed points.
use super::{Builder, ID_MASK, Neighbors, Point};

const UNUSED: u32 = u32::MAX;

// Only slots occurring in an edge need a parent. Link to the
// grandparent on the walk up so subsequent lookups are cheaper.
#[inline]
fn root(parent: &mut [u32], mut k: u32) -> u32 {
    if parent[k as usize] == UNUSED {
        parent[k as usize] = k;
        return k;
    }
    while parent[k as usize] != k {
        let p = parent[parent[k as usize] as usize];
        parent[k as usize] = p;
        k = p;
    }
    k
}

impl Neighbors {
    fn remove_shift(&mut self, i: usize) {
        if self.images[i] != [0.; 3] {
            let p = Point::from(self.reference[self.owners[i]]);
            self.coords[i] = p;
            self.images[i] = [0.; 3];
            // Rebased lists refresh by adding motion to an absolute
            // build position. Other lists add a shift to the owner.
            self.shifts[i] = if self.rebased { p } else { Point([0.; 4]) };
        }
    }

    // Zero entries in parent are fixed. A nonempty center can
    // be dropped from pending only if there is a path connecting
    // it to a zero-shift point or an edge with unequal shifts.
    #[inline]
    fn mark_fixed(&self, parent: &mut [u32], pending: &mut Vec<usize>) {
        // Inspect two edges of every nonempty row. A slot touching
        // a different shift or a fixed slot must keep its translation.
        // Mark both witnesses too. This small subgraph is often enough
        // to certify an entire dense periodic list.
        pending.clear();
        for (i, span) in self.offsets.windows(2).enumerate() {
            if span[0] == span[1] {
                continue;
            }
            let a = (self.edges[span[0]] & ID_MASK) as usize;
            let b = (self.edges[span[1] - 1] & ID_MASK) as usize;
            if parent[i + 1] == 0
                || parent[a + 1] == 0
                || parent[b + 1] == 0
                || self.images[i] == [0.; 3]
                || self.images[a] != self.images[i]
                || self.images[b] != self.images[i]
            {
                parent[i + 1] = 0;
                parent[a + 1] = 0;
                parent[b + 1] = 0;
            } else {
                pending.push(i);
            }
        }
        // Repeat for any undecided centers, this time using every neighbor.
        pending.retain(|&i| {
            if parent[i + 1] == 0 {
                return false;
            }
            for &id in &self.edges[self.offsets[i]..self.offsets[i + 1]] {
                let j = (id & ID_MASK) as usize;
                if parent[j + 1] == 0 || self.images[j] != self.images[i] {
                    parent[i + 1] = 0;
                    return false;
                }
            }
            true
        });
    }

    // A group of packed positions with one common translation can
    // use its unwrapped coordinates throughout the list lifetime. This
    // avoids subtracting two rounded sums when a layer in vacuum sits
    // just outside a cell face. Two images of one owner can belong
    // to different connected components of the packed list.
    #[inline(never)]
    pub(crate) fn remove_common_shifts(&mut self, workspace: &mut Builder) {
        let n = self.reference.len();
        if self.direct || self.edges.is_empty() {
            return;
        }
        // A removable component needs at least one translated center
        // with a nonempty row and the same shift throughout.
        if !self.images[..n].iter().enumerate().any(|(i, m)| {
            if *m == [0.; 3] {
                return false;
            }
            let row = &self.edges[self.offsets[i]..self.offsets[i + 1]];
            !row.is_empty()
                && row
                    .iter()
                    .all(|&id| self.images[(id & ID_MASK) as usize] == *m)
        }) {
            return;
        }

        // Reuse the padded counting-sort map. Zero denotes a group
        // which must keep its shifts. All other roots are one-based.
        let parent = &mut workspace.packed.id[..=self.images.len()];
        parent.fill(UNUSED);
        parent[0] = 0;
        // Reuse the bin indices for the unresolved rows in order.
        let pending = &mut workspace.packed.bin;
        self.mark_fixed(parent, pending);
        if pending.is_empty() {
            return;
        }
        // The gaps in the ordered row list belong to fixed centers.
        // Propagate these constraints before joining pending slots.
        let mut start = 0;
        for &i in pending.iter().chain(std::iter::once(&n)) {
            for &id in &self.edges[start..self.offsets[i]] {
                parent[(id & ID_MASK) as usize + 1] = 0;
            }
            start = self.offsets[(i + 1).min(n)];
        }
        // Within each unresolved row the shifts all agree. Join
        // all of its slots so that a fixed member fixes the group.
        for &i in pending.iter() {
            let mut a = root(parent, i as u32 + 1);
            for &id in &self.edges[self.offsets[i]..self.offsets[i + 1]] {
                let j = (id & ID_MASK) + 1;
                if parent[j as usize] == a {
                    continue;
                }
                let b = root(parent, j);
                let join = a.min(b);
                parent[a as usize] = join;
                parent[b as usize] = join;
                a = join;
            }
        }
        // Lower IDs win, so this forward pass visits parents first.
        for i in 0..self.images.len() {
            if parent[i + 1] == UNUSED {
                continue;
            }
            let k = parent[parent[i + 1] as usize];
            parent[i + 1] = k;
            if k != 0 {
                self.remove_shift(i);
            }
        }
    }
}
