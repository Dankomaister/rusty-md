//! Fractional linked cells with explicit periodic replicas. Each entry is
//! a compact index into a packed array of real atoms and live image atoms.
//! Translations are fixed until the next rebuild, even across a cell face.
use crate::geometry::{add, dot, sub};
use crate::{Cell, Result, Vec3, invalid, team::Team};

mod components;
#[cfg(target_arch = "x86_64")]
mod wrapping;
pub(crate) trait Range: Sync {
    /// A half list retains exactly one representative of (i,j,n) ~ (j,i,-n).
    const HALF: bool;
    /// On sparse pair lists, batch edges across centers up to this
    /// mean number of edges per nonempty row. Zero keeps whole rows.
    const SHORT_ROW_LIMIT: usize = 0;
    fn maximum(&self) -> f64;
    /// Guaranteed coverage for *every* species pair, excluding the skin.
    fn minimum(&self) -> f64 {
        0.
    }
    #[cfg(target_arch = "x86_64")]
    fn uniform_avx(&self) -> Option<crate::avx512::Avx512> {
        None
    }
    /// An optional second, uniform radius used only to order the list.
    /// Returned only for kernels which consume grouped rows.
    #[cfg(target_arch = "x86_64")]
    fn grouping_cutoff(&self) -> Option<f64> {
        None
    }
    fn cutoff(&self, i: usize, j: usize) -> f64;
}

// All 32 bytes are initialized, including the unused last double.
// The vector gather relies on this exact layout and alignment.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct Point(pub [f64; 4]);

impl From<Vec3> for Point {
    #[inline]
    fn from([x, y, z]: Vec3) -> Self {
        Self([x, y, z, 0.])
    }
}

// Grid::new keeps packed indices below 2^27. The two high bits of a
// grouped edge distinguish the angular sphere, its skin, any remaining
// outer sphere and the rest of the buffer, in that order.
// Contact and worker-local arrays always contain bare point IDs.
const GROUP_SHIFT: u32 = 30;
const ID_MASK: u32 = (1 << GROUP_SHIFT) - 1;

/// Real and ghost positions share a compact index. Padding the fourth
/// slot permits a single 256-bit load for each neighbor's coordinates.
#[derive(Default)]
pub(crate) struct Neighbors {
    pub coords: Vec<Point>,
    pub owners: Vec<usize>,
    edges: Vec<u32>,
    grouped: bool,
    pub offsets: Vec<usize>,
    pub reference: Vec<Vec3>,
    // Sorted, unique packed IDs needed by a sparse, compacted list.
    // Empty selects ordinary contiguous refresh. Recomputed at rebuild.
    live: Vec<u32>,
    // Per-center prefix into live. Excludes the appended ghost IDs.
    live_offsets: Vec<u32>,
    // Real center of each edge in a pair list with short rows.
    // Remapping and compaction preserve the order of the edges.
    sources: Vec<u32>,
    // Ordinarily, add the translation to the unwrapped owner. Rebased
    // lists store each image position at build time and add only motion
    // since then. Both representations survive compaction and remapping.
    shifts: Vec<Point>,
    rebased: bool,
    // Cartesian bins contain just the owners, in system order.
    direct: bool,
    // On local lists, workers refresh their centers and all their
    // neighbors together. Global coordinates then stay at build time.
    pub local: bool,
    pub distance_guard: f64,
    // Physical pair decisions also protect the representable neighbors
    // of an endpoint in the original, unwrapped coordinate system.
    pub pair_guard: f64,
    // Integer lattice coordinates behind shifts. Each component of a
    // relative translation is exact in f64 under the bounds in rebuild.
    images: Vec<Vec3>,
    lattice: crate::Tensor,
    // Only edges within one skin (plus roundoff protection) can
    // collapse before the next rebuild. IDs are global packed indices.
    contacts: Vec<(u32, u32)>,
    contact_limit2: f64,
    corrections: Vec<(u32, u32, Vec3)>,
}

impl Neighbors {
    // A real endpoint can own an empty half-list row. Include those
    // endpoints too, so both kernels can share the refresh indices.
    #[inline]
    pub fn sparse_rows(&self, rows: &std::ops::Range<usize>) -> Option<&[u32]> {
        if self.live.is_empty() {
            return None;
        }
        let first = self.live_offsets[rows.start] as usize;
        let last = self.live_offsets[rows.end] as usize;
        Some(&self.live[first..last])
    }

    // Directed pairs in tight clusters can have many more edges
    // than occupied centers. With few centers, a shared sparse
    // refresh avoids packing all rows into private arrays.
    pub fn few_centers(&self) -> bool {
        let n = self.reference.len();
        if self.rebased || self.edges.len() > n {
            return false;
        }

        self.offsets.windows(2).filter(|w| w[0] != w[1]).count() <= n / 8
    }

    pub fn has_short_edges(&self) -> bool {
        !self.sources.is_empty()
    }

    pub fn len(&self) -> usize {
        self.edges.len()
    }
    #[inline]
    pub fn empty_rows(&self, rows: &std::ops::Range<usize>) -> bool {
        self.offsets[rows.start] == self.offsets[rows.end]
    }
    #[inline]
    pub fn row(&self, i: usize) -> &[u32] {
        debug_assert!(!self.grouped);
        &self.edges[self.offsets[i]..self.offsets[i + 1]]
    }
    #[cfg(target_arch = "x86_64")]
    pub fn grouped_row(&self, i: usize) -> Option<impl Iterator<Item = (u32, usize)>> {
        self.grouped.then(|| {
            self.edges[self.offsets[i]..self.offsets[i + 1]]
                .iter()
                .map(|&edge| (edge & ID_MASK, (edge >> GROUP_SHIFT) as usize))
        })
    }
    /// Iterate packed destinations, stripping any NEP grouping bits.
    pub fn destinations(&self, i: usize) -> impl Iterator<Item = usize> {
        self.edges[self.offsets[i]..self.offsets[i + 1]]
            .iter()
            .map(|edge| (edge & ID_MASK) as usize)
    }

    pub fn image_difference(&self, i: usize, j: usize) -> Vec3 {
        sub(self.images[j], self.images[i])
    }

    /// The global coordinates are current except when force workers
    /// maintain their own compact copies. Never modify force scratch.
    pub fn analysis_points<'a>(
        &'a self,
        positions: &[Vec3],
        temp: &'a mut Vec<Point>,
    ) -> &'a [Point] {
        if !self.local {
            return &self.coords;
        }
        temp.resize(self.coords.len(), Point([0.; 4]));
        refresh_points(
            temp,
            &self.owners,
            &self.shifts,
            positions,
            self.rebased.then_some(&self.reference),
        );
        temp
    }
    #[inline]
    pub fn delta(&self, i: usize, j: usize) -> Vec3 {
        std::array::from_fn(|a| self.coords[j].0[a] - self.coords[i].0[a])
    }
    pub fn has_contacts(&self) -> bool {
        !self.contacts.is_empty()
    }

    /// Check for exact coincidences before any force call. The same
    /// displacement can be tiny and nonzero even when the packed positions
    /// coincide. Retain such differences for the NEP direction vectors.
    pub fn check_contacts(&mut self, positions: &[Vec3]) -> Result<()> {
        self.corrections.clear();
        for &(i, j) in &self.contacts {
            let d = self.delta(i as usize, j as usize);
            if dot(d, d) <= self.distance_guard {
                let (order, delta) = self.exact_distance(positions, i as usize, j as usize, 0., 0.);
                if order.is_eq() {
                    return invalid("overlapping atoms or periodic images");
                }
                self.corrections.push((i, j, delta));
            }
        }
        Ok(())
    }

    pub fn has_corrections(&self) -> bool {
        !self.corrections.is_empty()
    }

    #[cold]
    pub fn corrected(&self, i: usize, j: u32, ordinary: Vec3) -> Vec3 {
        debug_assert!(!self.local);
        self.corrections
            .iter()
            .find(|&&(a, b, _)| a as usize == i && b == j)
            .map_or(ordinary, |&(_, _, delta)| delta)
    }

    pub fn refresh(&mut self, positions: &[Vec3]) {
        // Without any edges, even NEP only needs the cached energies
        // at zero descriptors. The drift check still visits every atom.
        if self.local || self.edges.is_empty() {
            return;
        }
        if !self.live.is_empty() {
            self.refresh_sparse(positions);
            return;
        }
        if self.direct {
            for (dst, &p) in self.coords.iter_mut().zip(positions) {
                *dst = Point::from(p);
            }
            return;
        }
        refresh_points(
            &mut self.coords,
            &self.owners,
            &self.shifts,
            positions,
            self.rebased.then_some(&self.reference),
        );
    }

    #[inline(never)]
    fn refresh_sparse(&mut self, positions: &[Vec3]) {
        for &id in &self.live {
            let i = id as usize;
            let [x, y, z] = positions[self.owners[i]];
            let [a, b, c, _] = self.shifts[i].0;
            self.coords[i] = Point([x + a, y + b, z + c, 0.]);
        }
    }

    // Keep both translations in integer lattice coordinates. The bounds
    // on wrapping and replication make their difference exact in f64.
    #[cold]
    fn exact_distance(
        &self,
        positions: &[Vec3],
        i: usize,
        j: usize,
        cutoff: f64,
        skin: f64,
    ) -> (std::cmp::Ordering, Vec3) {
        let owner = self.owners[j];
        let n = self.image_difference(i, j);
        crate::exact::distance(
            positions[i],
            positions[owner],
            n,
            &self.lattice,
            cutoff,
            skin,
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    fn borderline(&self, i: usize, ids: &[u32], mut near: u8, cutoff: f64, skin: f64) -> u8 {
        let mut mask = 0;
        while near != 0 {
            let lane = near.trailing_zeros() as usize;
            near &= near - 1;
            let (order, _) =
                self.exact_distance(&self.reference, i, ids[lane] as usize, cutoff, skin);
            if !order.is_gt() {
                mask |= 1 << lane;
            }
        }
        mask
    }

    #[cfg(test)]
    fn build<P: Range>(
        &mut self,
        cell: &Cell,
        positions: &[Vec3],
        model: &P,
        skin: f64,
    ) -> Result<()> {
        self.rebuild(
            &mut Builder::default(),
            &mut Team::new(1).unwrap(),
            cell,
            positions,
            model,
            skin,
        )
    }

    pub fn rebuild<P: Range>(
        &mut self,
        builder: &mut Builder,
        team: &mut Team,
        cell: &Cell,
        positions: &[Vec3],
        model: &P,
        skin: f64,
    ) -> Result<()> {
        #[cfg(feature = "profile-workers")]
        {
            builder.profile = crate::Profile::default();
        }
        start_clock!(binning);
        let radius = model.maximum() + skin;
        let n = positions.len();
        let grid = Grid::new(cell, radius, positions)?;
        #[cfg(target_arch = "x86_64")]
        let wide = model.uniform_avx();
        let mut rebase = false;
        self.live.clear();
        self.contacts.clear();
        self.corrections.clear();
        self.lattice = cell.vectors();
        let Builder { packed, blocks, .. } = builder;
        packed.reset(&grid);
        // Borrow just the counting-sort fields. Replica generation below
        // reads wrapped coordinates in lockstep with the positions.
        // A primary atom owns itself. Keep only the real prefix
        // from the last build even if the number of atoms grows.
        self.owners.truncate(n.min(self.reference.len()));
        self.owners.extend(self.owners.len()..n);
        self.reference.clear();
        self.reference.extend_from_slice(positions);
        self.images.resize(n, [0.; 3]);
        self.shifts.resize(n, Point([0.; 4]));
        self.coords.resize(n, Point([0.; 4]));
        let local_extent = if let Some(lo) = grid.direct {
            self.images.fill([0.; 3]);
            self.shifts.fill(Point([0.; 4]));
            if P::HALF {
                packed.positive.resize(n, false);
            }
            for (dst, &p) in self.coords.iter_mut().zip(positions) {
                if !p.iter().all(|v| v.is_finite()) {
                    return invalid("position is outside representable periodic image range");
                }
                *dst = Point::from(p);
                let bin = grid.home(sub(p, lo));
                packed.bin.push(bin);
                packed.offsets[bin] += 1;
            }
            0.
        } else {
            packed.wrapped.resize(n, [0.; 3]);
            #[cfg(not(target_arch = "x86_64"))]
            let first = 0;
            #[cfg(target_arch = "x86_64")]
            let first = if let Some(cpu) = wide {
                // SAFETY: the capability is established at setup.
                rebase = unsafe { wrapping::primary(cpu, self, packed, &grid, cell)? };
                n / 8 * 8
            } else {
                0
            };
            let mut insert = |bin: usize| {
                packed.bin.push(bin);
                packed.offsets[bin] += 1;
            };
            for ((((&p, index), coord), translation), wrapped) in positions[first..]
                .iter()
                .zip(&mut self.images[first..])
                .zip(&mut self.coords[first..])
                .zip(&mut self.shifts[first..])
                .zip(&mut packed.wrapped[first..])
            {
                let frac = cell.fractional(p);
                let (unit, image, shift) = if frac.iter().all(|v| (0.0..1.0).contains(v)) {
                    (frac, [0.; 3], [0.; 3])
                } else {
                    if frac.iter().any(|f| !f.is_finite() || f.abs() > 4.5e15) {
                        return invalid("position is outside representable periodic image range");
                    }
                    let wrap = frac.map(f64::floor);
                    // Beyond adjacent cells, rounding a multiple of even
                    // one lattice vector can lose significant local motion.
                    rebase |= wrap.into_iter().any(|n| n.abs() > 1.);
                    let image = wrap.map(|v| -v);
                    (sub(frac, wrap), image, cell.cartesian(image))
                };
                *index = image;
                *coord = Point::from(add(p, shift));
                *translation = Point::from(shift);
                *wrapped = unit;
                insert(grid.home(unit));
            }

            // Resolve the large translations before creating any ghosts.
            // All replicas of an owner share that one rounded position.
            let local_extent = if rebase {
                start_clock!(rebasing);
                let extent = self.rebase(
                    #[cfg(target_arch = "x86_64")]
                    wide,
                );
                charge!(builder.profile.rebasing, rebasing);
                extent
            } else {
                0.
            };
            if P::HALF {
                packed.positive.resize(n, false);
            }
            // An image can contribute only inside all three reciprocal slabs
            // around the primary cell. Build these replicas once, sharing
            // packed positions and contiguous search ranges among all centers.
            for (i, (&p, &unit)) in positions.iter().zip(&packed.wrapped).enumerate() {
                // Both sums are nonnegative and below 100002. Truncation
                // gives the floor, and ceil(-x) = -floor(x).
                let low: [i32; 3] = std::array::from_fn(|a| -((grid.widths[a] + unit[a]) as i32));
                let high: [i32; 3] =
                    std::array::from_fn(|a| (1. + grid.widths[a] - unit[a]) as i32);
                if low == high {
                    continue;
                }
                // Both slab faces are inclusive. The grid bounds let the
                // loops use one-past-the-end indices without overflow.
                let primary = self.images[i];
                for x in low[0]..high[0] + 1 {
                    let bx = grid.ghost(0, unit[0] + x as f64);
                    for y in low[1]..high[1] + 1 {
                        let by = grid.ghost(1, unit[1] + y as f64);
                        let base = grid.index([bx, by, 0]);
                        for z in low[2]..high[2] + 1 {
                            if [x, y, z] == [0; 3] {
                                continue;
                            }
                            let shift = [x as f64, y as f64, z as f64];
                            let bin = base + grid.ghost(2, unit[2] + z as f64);
                            let image = add(primary, shift);
                            if rebase {
                                let [x, y, z, _] = self.coords[i].0;
                                // Undoing a primary wrap should recover the original
                                // bits, even when the primary point rounded.
                                let q = if image == [0.; 3] {
                                    p
                                } else {
                                    add([x, y, z], cell.cartesian(shift))
                                };
                                self.push_point(i, image, q, q);
                            } else {
                                self.push(cell, i, image, p);
                            }
                            if P::HALF {
                                packed.positive.push([x, y, z] > [0; 3]);
                            }
                            insert(bin);
                        }
                    }
                }
            }
            local_extent
        };
        // Conservative bound for identifying uncertain comparisons only.
        // The slow path applies the original strict or inclusive cutoff.
        let bound = cell
            .vectors()
            .into_iter()
            .flatten()
            .map(f64::abs)
            .sum::<f64>()
            + radius;
        // The extra replica shift is bounded by 1 + width. Include two
        // 3-term dot products, both positions, subtraction and norm.
        let halo = 1. + grid.widths.into_iter().fold(0., f64::max);
        let e = if grid.direct.is_some() {
            32. * f64::EPSILON * radius
        } else if rebase {
            // The large translations have already canceled. The center
            // rounded once. On reuse, each motion is at most skin/2.
            32. * f64::EPSILON * (local_extent + bound * halo)
        } else {
            32. * f64::EPSILON * bound * (grid.image_bound + halo)
        };
        self.rebased = rebase;
        self.direct = grid.direct.is_some();
        // For absolute displacement error e, |d² - r²| at the boundary
        // is bounded by (2r + e)e. Also cover forming (cutoff + skin)².
        let guard = |error: f64| {
            (2. * radius + error) * error
                + 8. * (f64::EPSILON * radius * radius + f64::from_bits(1))
        };
        self.distance_guard = guard(e);
        // Rebased coordinates are much finer than the stored positions.
        // Recover both orientations of a near-cutoff pair from a single
        // exact displacement even when moving either input by one ULP
        // changes its class. Two endpoint perturbations of at most one
        // spacing per axis have length at most 2 sqrt(3) spacings.
        self.pair_guard = if rebase {
            let x = grid.extent + radius;
            guard(e + 4. * (x.next_up() - x))
        } else {
            self.distance_guard
        };
        // Each endpoint can travel at most skin/2 without a rebuild.
        // Include possible coordinate roundoff at both instants.
        self.contact_limit2 = (skin + 2. * self.distance_guard.sqrt()).powi(2);
        charge!(builder.profile.binning, binning);
        start_clock!(packing);
        packed.pack::<P>(self);
        charge!(builder.profile.packing, packing);
        start_clock!(search);
        // A mean population across all bins severely underestimates
        // work in a cluster surrounded by vacuum. The previous row
        // lengths give a second, local estimate. Neither controls which
        // candidates are tested or the order within a row.
        #[cfg(target_arch = "x86_64")]
        let vector = wide.is_some();
        #[cfg(target_arch = "x86_64")]
        let grouping = wide.and_then(|_| model.grouping_cutoff());
        #[cfg(target_arch = "x86_64")]
        {
            self.grouped = grouping.is_some();
        }
        #[cfg(not(target_arch = "x86_64"))]
        let vector = false;
        let grain = if vector { 4096 } else { 1024 };
        let candidates =
            n as u64 * 27 * self.owners.len() as u64 / (packed.offsets.len() - 1) as u64;
        let previous = self.offsets.last().copied().unwrap_or(0) as u64;
        let count = candidates
            .max(4 * previous)
            .div_ceil(grain)
            .clamp(1, team.len().min(n) as u64) as usize;
        if blocks.len() < count {
            blocks.resize_with(count, Block::default);
        }
        let parts = &mut blocks[..count];
        // The fixed charge covers visiting the stencil even when few
        // pairs are retained. The other orientation in a half list still
        // has to be examined, so those rows are closer to equal cost.
        if count > 1 && self.offsets.len() == n + 1 {
            let fixed = if P::HALF {
                64
            } else if vector {
                16
            } else {
                4
            };
            let cost = |i: usize| i as u64 * fixed + self.offsets[i] as u64;
            crate::team::partition(parts, n, cost, |part, r| part.rows = r);
        } else {
            for (index, part) in parts.iter_mut().enumerate() {
                let bound = |i| (n / count) * i + (n % count) * i / count;
                part.rows = bound(index)..bound(index + 1);
            }
        }
        self.offsets.clear();
        if count == 1 {
            std::mem::swap(&mut self.edges, &mut parts[0].edges);
            std::mem::swap(&mut self.offsets, &mut parts[0].offsets);
        }
        team.run(parts, |_, part| {
            part.edges.clear();
            part.contacts.clear();
            part.offsets.clear();
            #[cfg(target_arch = "x86_64")]
            if let Some(cpu) = wide {
                // SAFETY: the capability is returned only by checked kernels.
                unsafe {
                    if let Some(inner) = grouping {
                        packed.search_wide::<true>(
                            self,
                            &grid,
                            [model.maximum(), inner],
                            skin,
                            cpu,
                            part,
                        );
                    } else {
                        packed.search_wide::<false>(
                            self,
                            &grid,
                            [model.maximum(), 0.],
                            skin,
                            cpu,
                            part,
                        );
                    }
                }
                return;
            }
            packed.search(self, &grid, model, skin, part);
        });
        charge!(builder.profile.search, search);
        start_clock!(assembly);
        for part in parts.iter() {
            self.contacts.extend_from_slice(&part.contacts);
        }
        self.corrections.reserve(self.contacts.len());
        if count == 1 {
            std::mem::swap(&mut self.edges, &mut parts[0].edges);
            std::mem::swap(&mut self.offsets, &mut parts[0].offsets);
        } else {
            self.concatenate(team, parts);
        }
        self.offsets.push(self.edges.len());
        // A flat pass fills packets across centers. It costs one
        // extra ID per edge and scalar force updates. Keep the row
        // loop for dense pockets, even if most atoms are isolated.
        self.sources.clear();
        if P::SHORT_ROW_LIMIT != 0 && !self.edges.is_empty() && self.edges.len() <= positions.len()
        {
            self.sources.reserve(self.edges.len());
            let mut active = 0usize;
            for (i, w) in self.offsets.windows(2).enumerate() {
                if w[0] != w[1] {
                    active += 1;
                    self.sources.resize(w[1], i as u32);
                }
            }
            if self.edges.len() > active * P::SHORT_ROW_LIMIT {
                self.sources.clear();
            }
        }
        charge!(builder.profile.assembly, assembly);
        Ok(())
    }

    // Keep concatenation in atom order, independent of how the
    // search was partitioned or which worker finished first.
    #[inline(never)]
    fn concatenate(&mut self, team: &mut Team, parts: &[Block]) {
        let mut total = 0;
        for part in parts {
            self.offsets.extend(part.offsets.iter().map(|o| total + o));
            total += part.edges.len();
        }
        // Below 16 KiB the extra dispatch can cost more than the copy.
        // Cap the temporary borrows at 512 bytes on 64-bit machines.
        const MAX_BLOCKS: usize = 32;
        if total < 4096 || parts.len() > MAX_BLOCKS {
            self.edges.clear();
            self.edges.reserve(total);
            for part in parts {
                self.edges.extend_from_slice(&part.edges);
            }
            return;
        }
        // Keep initialized storage across builds, zeroing only growth.
        // Each worker copies the edges it just found to its final slice.
        self.edges.resize(total, 0);
        let mut tasks: [&mut [u32]; MAX_BLOCKS] = std::array::from_fn(|_| Default::default());
        let mut tail = self.edges.as_mut_slice();
        for (task, part) in tasks.iter_mut().zip(parts) {
            let (chunk, rest) = tail.split_at_mut(part.edges.len());
            *task = chunk;
            tail = rest;
        }
        team.run(&mut tasks[..parts.len()], |i, chunk| {
            chunk.copy_from_slice(&parts[i].edges);
        });
    }

    // Retain every real atom and exactly those ghosts referenced by
    // the list. Reuse the now-dead counting-sort permutation as a map.
    pub fn compact(&mut self, workspace: &mut Builder) {
        let remap = &mut workspace.packed.id;
        let n = self.reference.len();
        let size = self.owners.len();
        // Index only when there are few edges. Piggyback on the
        // compaction marks, which already include all destinations.
        let sparse = !self.rebased && !self.edges.is_empty() && self.edges.len() <= n;
        if size == n && !sparse {
            return;
        }
        remap[..size].fill(0);
        for &id in &self.edges {
            remap[(id & ID_MASK) as usize] = 1;
        }
        if sparse {
            // Zero is also used to pad the last SIMD packet.
            remap[0] = 1;
            self.live_offsets.clear();
            self.live_offsets.reserve(n + 1);
            for (i, w) in self.offsets.windows(2).enumerate() {
                self.live_offsets.push(self.live.len() as u32);
                if w[0] != w[1] || remap[i] != 0 {
                    self.live.push(i as u32);
                }
            }
            self.live_offsets.push(self.live.len() as u32);
        }
        for (i, key) in remap[..n].iter_mut().enumerate() {
            *key = i as u32;
        }
        let mut dest = n;
        for (i, key) in remap[..size].iter_mut().enumerate().skip(n) {
            if *key == 0 {
                continue;
            }
            *key = dest as u32;
            self.owners[dest] = self.owners[i];
            self.shifts[dest] = self.shifts[i];
            self.images[dest] = self.images[i];
            self.coords[dest] = self.coords[i];
            dest += 1;
        }
        if sparse {
            // Every retained ghost is used. If most positions are
            // needed, streaming the dense arrays beats indirect access.
            self.live.extend(n as u32..dest as u32);
            if self.live.len() > n / 2 {
                self.live.clear();
            }
        }
        self.owners.truncate(dest);
        self.shifts.truncate(dest);
        self.images.truncate(dest);
        self.coords.truncate(dest);
        for id in &mut self.edges {
            *id = (*id & !ID_MASK) | remap[(*id & ID_MASK) as usize];
        }
        for (_, id) in &mut self.contacts {
            *id = remap[*id as usize];
        }
    }

    // Undo large translations once per build. Adding a separately
    // rounded translation to a distant unwrapped position can leave
    // substantial error even for bonds far from the cutoff.
    #[cold]
    fn rebase(
        &mut self,
        #[cfg(target_arch = "x86_64")] wide: Option<crate::avx512::Avx512>,
    ) -> f64 {
        debug_assert_eq!(self.coords.len(), self.reference.len());
        let grid = crate::exact::TranslationGrid::new(&self.lattice);
        #[cfg(not(target_arch = "x86_64"))]
        let (first, mut extent) = (0, 0.0_f64);
        #[cfg(target_arch = "x86_64")]
        let (first, mut extent) = if let Some(token) = wide {
            // SAFETY: the capability is established at setup.
            unsafe {
                wrapping::restore(
                    token,
                    &self.reference,
                    &self.images,
                    &mut self.coords,
                    &self.lattice,
                    grid.as_ref(),
                )
            }
        } else {
            (0, 0.0_f64)
        };
        for (i, dst) in self.coords.iter_mut().enumerate().skip(first) {
            let (p, image) = (self.reference[i], self.images[i]);
            let q = grid
                .as_ref()
                .and_then(|g| g.translate(p, image))
                .unwrap_or_else(|| crate::exact::translated(p, image, &self.lattice));
            for v in q {
                extent = extent.max(v.abs());
            }
            *dst = Point::from(q);
        }
        self.shifts.copy_from_slice(&self.coords);
        extent
    }

    // Both insertions are on the serial path before parallel search.
    // Keep lattice products and point fields in the caller's registers.
    #[inline(always)]
    fn push(&mut self, cell: &Cell, owner: usize, image: Vec3, p: Vec3) {
        let shift = cell.cartesian(image);
        self.push_point(owner, image, add(p, shift), shift);
    }

    #[inline(always)]
    fn push_point(&mut self, owner: usize, image: Vec3, p: Vec3, shift: Vec3) {
        self.images.push(image);
        self.coords.push(Point::from(p));
        self.owners.push(owner);
        self.shifts.push(Point::from(shift));
    }
}

// Inline into the chosen backend so the point additions can use the
// same instruction set as the force kernel. This is the only refresh
// pass on either path. Real atoms and ghosts use identical arithmetic.
#[inline(always)]
fn refresh_points(
    dst: &mut [Point],
    owners: &[usize],
    shifts: &[Point],
    positions: &[Vec3],
    reference: Option<&[Vec3]>,
) {
    debug_assert_eq!(dst.len(), owners.len());
    debug_assert_eq!(dst.len(), shifts.len());
    if let Some(start) = reference {
        for ((p, &owner), &base) in dst.iter_mut().zip(owners).zip(shifts) {
            let [x, y, z] = sub(positions[owner], start[owner]);
            *p = Point([base.0[0] + x, base.0[1] + y, base.0[2] + z, 0.]);
        }
        return;
    }
    for ((p, &owner), &shift) in dst.iter_mut().zip(owners).zip(shifts) {
        let [x, y, z] = positions[owner];
        let real = [x, y, z, 0.];
        *p = Point(std::array::from_fn(|k| real[k] + shift.0[k]));
    }
}

/// Compact worker-local subset of the list. Only image IDs change.
#[derive(Default)]
pub(crate) struct LocalImages {
    remap: Vec<u32>,
    owners: Vec<usize>,
    shifts: Vec<Point>,
    coords: Vec<Point>,
}
impl LocalImages {
    /// Reindex a worker's private edge array after any sorting. Every
    /// output ID indexes exactly one local copy of its global Point.
    pub fn reindex(&mut self, list: &Neighbors, rows: std::ops::Range<usize>, edges: &mut [u32]) {
        self.remap.clear();
        self.remap.resize(list.coords.len(), u32::MAX);
        self.owners.clear();
        self.shifts.clear();
        // Lay out all centers first, including those with no neighbors.
        // Their dense IDs then equal the global row minus rows.start.
        self.owners.extend(rows.clone());
        self.shifts.extend_from_slice(&list.shifts[rows.clone()]);
        for (id, r) in self.remap[rows].iter_mut().enumerate() {
            *r = id as u32;
        }
        for id in edges {
            let j = *id as usize;
            if self.remap[j] == u32::MAX {
                self.remap[j] = self.owners.len() as u32;
                self.owners.push(list.owners[j]);
                self.shifts.push(list.shifts[j]);
            }
            *id = self.remap[j];
        }
        self.coords.resize(self.owners.len(), Point([0.; 4]));
    }

    #[inline(always)]
    fn refresh(&mut self, list: &Neighbors, positions: &[Vec3]) {
        refresh_points(
            &mut self.coords,
            &self.owners,
            &self.shifts,
            positions,
            list.rebased.then_some(&list.reference),
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub fn positions<'a>(&'a mut self, list: &'a Neighbors, positions: &[Vec3]) -> &'a [Point] {
        if list.local {
            self.refresh(list, positions);
            &self.coords
        } else {
            &list.coords
        }
    }
}

#[derive(Default)]
pub(crate) struct PairImages {
    images: LocalImages,
    edges: Vec<u32>,
}

impl PairImages {
    pub fn prepare(&mut self, list: &Neighbors, rows: std::ops::Range<usize>) {
        debug_assert!(!list.grouped);
        self.edges.clear();
        self.edges
            .extend_from_slice(&list.edges[list.offsets[rows.start]..list.offsets[rows.end]]);
        self.images.reindex(list, rows, &mut self.edges);
    }

    #[inline(always)]
    pub fn refresh<'a>(
        &'a mut self,
        list: &'a Neighbors,
        positions: &'a [Vec3],
        first: usize,
    ) -> PairView<'a> {
        debug_assert!(!list.grouped);
        let base = list.offsets[first];
        if list.local {
            self.images.refresh(list, positions);
            PairView {
                list,
                positions,
                base,
                start: first,
                coords: &self.images.coords,
                owners: &self.images.owners,
                edges: &self.edges,
            }
        } else {
            PairView {
                list,
                positions,
                base,
                start: 0,
                coords: &list.coords,
                owners: &list.owners,
                edges: &list.edges[base..],
            }
        }
    }
}

/// Center indices always refer to real atoms. Neighbor IDs index the
/// current view, which may contain a private copy of a real atom.
pub(crate) struct PairView<'a> {
    list: &'a Neighbors,
    positions: &'a [Vec3],
    base: usize,
    start: usize,
    pub coords: &'a [Point],
    pub owners: &'a [usize],
    edges: &'a [u32],
}
impl PairView<'_> {
    // The global offset is also the origin of any worker-local slice.
    // Center IDs stay global, while the paired neighbors address this view.
    #[inline]
    pub fn short_edges(&self, end: usize) -> Option<(&[u32], &[u32])> {
        if !self.list.has_short_edges() {
            return None;
        }
        let end = self.list.offsets[end];
        Some((
            &self.list.sources[self.base..end],
            &self.edges[..end - self.base],
        ))
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[u32] {
        let start = self.list.offsets[i] - self.base;
        let end = self.list.offsets[i + 1] - self.base;
        &self.edges[start..end]
    }
    #[inline]
    #[cfg(target_arch = "x86_64")]
    pub fn center_origin(&self) -> u32 {
        self.start as u32
    }

    #[inline]
    pub fn center(&self, i: usize) -> Point {
        self.coords[i - self.start]
    }
    #[inline]
    pub fn delta(&self, i: usize, j: usize) -> Vec3 {
        std::array::from_fn(|k| self.coords[j].0[k] - self.center(i).0[k])
    }
    // Remapping preserves row order. Recover the exact image from the
    // original edge by row offset, even when local IDs index private copies.
    #[cold]
    pub fn inside(&self, i: usize, offset: usize, cutoff: f64) -> Option<Vec3> {
        let id = self.list.row(i)[offset];
        let (order, delta) = self
            .list
            .exact_distance(self.positions, i, id as usize, cutoff, 0.);
        order.is_lt().then_some(delta)
    }
}

struct Grid {
    direct: Option<Vec3>,
    dims: [usize; 3],
    widths: Vec3,
    scale: Vec3,
    image_bound: f64,
    extent: f64,
}

impl Grid {
    fn new(cell: &Cell, radius: f64, positions: &[Vec3]) -> Result<Self> {
        let n = positions.len();
        // Bound cancellation in the two ways of computing fractional
        // separations. Binning uses Bp - floor(Bp), while Cartesian tests
        // translate positions by whole cells first. A fixed epsilon on
        // wrapped coordinates can lose a bin after many cell crossings.
        use crate::geometry::INVERSE_PAD as PAD;
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in positions {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let extent = std::array::from_fn(|a| lo[a].abs().max(hi[a].abs()));
        let (images, defect) = cell.image_bounds(extent);
        if defect >= 1. {
            return invalid("lattice inverse is too inaccurate for periodic search");
        }
        // Cauchy-Schwarz bounds the projection of a displacement by
        // R |b|. The guard covers both wrapping translations and a ghost
        // translation h satisfying |h|∞ <= 1 + max(widths) + defect |h|∞.
        let widths = cell
            .reciprocal
            .map(|row| radius * dot(row, row).sqrt() * (1. + PAD) + (PAD + 2. * defect) * images);
        let ghost = (1. + widths.into_iter().fold(0., f64::max)) / (1. - defect);
        let widths = widths.map(|w| w + ghost * defect);
        if n > i32::MAX as usize || widths.iter().any(|&v| !v.is_finite() || v <= 0. || v > 1e5) {
            return invalid("neighbor search range or system size is not representable");
        }
        let max_images = widths
            .map(|r| (2. * r + 2.).ceil() as u64)
            .into_iter()
            .product::<u64>();
        if max_images > (1 << 27) / n as u64 {
            return invalid("too many candidate periodic images for a packed neighbor list");
        }
        // A compact cloud may not need periodic replicas. Restrict
        // this shortcut to inputs safely inside the ordinary image
        // range. Very large coordinates still get the per-atom check.
        const CAP: f64 = 65536.;
        let radius = radius.next_up();
        let size: Vec3 = std::array::from_fn(|a| (hi[a] - lo[a]).next_up());
        let (direct, span, mut scale) = if images * (1. + PAD) <= 4.5e15
            && radius.is_normal()
            && radius.recip().is_normal()
            && Self::isolated(cell.vectors(), size, radius)
        {
            // Each Cartesian bin coordinate uses one subtraction and
            // one product. Its magnitude is at most CAP up to rounding.
            // PAD * CAP covers the scale and both endpoints, including
            // absolute error in subnormal differences for a normal radius.
            let step = (1. - CAP * PAD) / radius;
            (Some(lo), size, size.map(|w| step.min(CAP / w)))
        } else {
            (None, [1.; 3], widths.map(|w| w.recip().min(CAP)))
        };
        let length = |a: usize, s: f64| ((span[a] * s).ceil() as usize).max(1) + 2;
        let mut dims: [usize; 3] = std::array::from_fn(|a| length(a, scale[a]));
        // Keep the grid small in vacuum regions.
        while dims.map(|d| d as u64).iter().product::<u64>() > (8 * n as u64).max(64) {
            let a = (0..3).max_by_key(|&a| dims[a]).unwrap();
            scale[a] *= 0.5;
            dims[a] = length(a, scale[a]);
        }
        Ok(Self {
            direct,
            dims,
            widths,
            scale,
            image_bound: images,
            extent: extent.into_iter().fold(0., f64::max),
        })
    }

    // For any nonzero image take an axis a where its integer
    // coefficient has greatest magnitude. On that axis the absolute
    // lattice displacement is at least the diagonal magnitude less
    // the two other magnitudes in that column. If that still exceeds
    // the full coordinate span plus the buffered radius, no edge of
    // the list can use the image. All upper bounds round outwards.
    fn isolated(h: crate::Tensor, span: Vec3, radius: f64) -> bool {
        (0..3).all(|a| {
            let mut bound = (span[a] + radius).next_up();
            for (b, row) in h.iter().enumerate() {
                if b != a {
                    bound = (bound + row[a].abs()).next_up();
                }
            }
            bound < h[a][a].abs()
        })
    }

    fn index(&self, [x, y, z]: [usize; 3]) -> usize {
        (x * self.dims[1] + y) * self.dims[2] + z
    }
    // Both fractional and Cartesian grid products are bounded by
    // 65536 up to rounding. Neighboring bin indices fit in i32.
    fn home(&self, f: Vec3) -> usize {
        self.index(std::array::from_fn(|a| {
            ((f[a] * self.scale[a]) as i32 + 1).min(self.dims[a] as i32 - 2) as usize
        }))
    }
    fn ghost(&self, a: usize, f: f64) -> usize {
        // Clamp floor(x) + 1 to the padded grid. Below zero every
        // possible floor maps to the outer bin, including -1 < x < 0.
        let x = f * self.scale[a];
        let index = (x as i32 + 1).min(self.dims[a] as i32 - 1);
        (index * i32::from(x >= 0.)) as usize
    }
    #[inline]
    fn stencil(&self, home: usize) -> impl Iterator<Item = usize> {
        let pitch = self.dims[2];
        let plane = self.dims[1] * pitch;
        let first = home - 1 - pitch - plane;
        (0..3).flat_map(move |x| (0..3).map(move |y| first + x * plane + y * pitch))
    }
}

/// Reusable broad-phase workspace. Never touched by a force evaluation.
#[derive(Default)]
pub(crate) struct Builder {
    #[cfg(feature = "profile-workers")]
    pub profile: crate::Profile,
    packed: Bins,
    blocks: Vec<Block>,
}

#[derive(Default)]
#[repr(align(128))]
struct Block {
    contacts: Vec<(u32, u32)>,
    rows: std::ops::Range<usize>,
    offsets: Vec<usize>,
    edges: Vec<u32>,
}

#[cfg(target_arch = "x86_64")]
impl Block {
    #[cold]
    fn record_contacts(&mut self, i: usize, ids: &[u32], mut bits: u8) {
        while bits != 0 {
            let lane = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            self.contacts.push((i as u32, ids[lane]));
        }
    }
}

#[derive(Default)]
struct Bins {
    wrapped: Vec<Vec3>,
    bin: Vec<usize>,
    positive: Vec<bool>,
    order: Vec<u32>,
    offsets: Vec<usize>,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    id: Vec<u32>,
}
// Sixteen lanes gave the best overall balance of vectorization and
// tail work on the portable path. Pad for both this scan and AVX-512.
const SEARCH_WIDTH: usize = 16;

impl Bins {
    fn reset(&mut self, grid: &Grid) {
        self.bin.clear();
        self.positive.clear();
        self.offsets.clear();
        self.offsets
            .resize(grid.dims.iter().product::<usize>() + 1, 0);
    }
    fn pack<P: Range>(&mut self, list: &Neighbors) {
        let mut total = 0;
        for offset in &mut self.offsets {
            total += *offset;
            *offset = total;
        }
        // Counting sort. Allow the last packet of a search interval
        // to be loaded without crossing the allocation.
        let padded = total + SEARCH_WIDTH - 1;
        self.x.resize(padded, 0.);
        self.y.resize(padded, 0.);
        self.z.resize(padded, 0.);
        self.id.resize(padded, 0);
        if P::HALF {
            self.order.resize(padded, 0);
        }
        for (i, &bin) in self.bin.iter().enumerate().rev() {
            self.offsets[bin] -= 1;
            let k = self.offsets[bin];
            self.x[k] = list.coords[i].0[0];
            self.y[k] = list.coords[i].0[1];
            self.z[k] = list.coords[i].0[2];
            self.id[k] = i as u32;
            if P::HALF {
                // One comparison against twice the center index selects
                // all j > i and just the positive translations for j == i.
                // Real and image IDs are below the 2^27 packing bound.
                self.order[k] = 2 * list.owners[i] as u32 + u32::from(self.positive[i]);
            }
        }
    }
    fn search<P: Range>(
        &self,
        list: &Neighbors,
        grid: &Grid,
        model: &P,
        skin: f64,
        part: &mut Block,
    ) {
        // Fixed-size slices over the packed coordinates let the portable
        // compiler vectorize the broad test. Bins::pack pads for a full
        // final load. Limit the mask to the actual range before using IDs.
        const WIDTH: usize = SEARCH_WIDTH;
        let upper = (model.maximum() + skin).powi(2) + list.distance_guard;
        for i in part.rows.clone() {
            part.offsets.push(part.edges.len());
            let [x, y, z, _] = list.coords[i].0;
            for bin in grid.stencil(self.bin[i]) {
                let from = self.offsets[bin];
                let end = self.offsets[bin + 3];
                for k in (from..end).step_by(WIDTH) {
                    let x1 = &self.x[k..k + WIDTH];
                    let y1 = &self.y[k..k + WIDTH];
                    let z1 = &self.z[k..k + WIDTH];
                    let norms: [f64; WIDTH] = std::array::from_fn(|lane| {
                        let d = [x1[lane] - x, y1[lane] - y, z1[lane] - z];
                        dot(d, d)
                    });
                    let order = if P::HALF {
                        &self.order[k..k + WIDTH]
                    } else {
                        &self.id[k..k + WIDTH]
                    };
                    let mut mask = 0u32;
                    for lane in 0..WIDTH {
                        let live = if P::HALF {
                            order[lane] > 2 * i as u32
                        } else {
                            order[lane] != i as u32
                        };
                        mask |= u32::from(live & (norms[lane] <= upper)) << lane;
                    }
                    mask &= (1 << ((end - k).min(WIDTH))) - 1;
                    while mask != 0 {
                        let j = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let id = self.id[k + j] as usize;
                        // Resolve the pair-specific cutoff on the surviving
                        // lanes. The outer bound only rejected candidates
                        // beyond the largest cutoff plus the rounding guard.
                        let owner = list.owners[id];
                        let d2 = norms[j];
                        let cutoff = model.cutoff(i, owner);
                        let r2 = (cutoff + skin).powi(2);
                        if d2 > r2 + list.distance_guard {
                            continue;
                        }
                        if d2 >= r2 - list.distance_guard
                            && list
                                .exact_distance(&list.reference, i, id, cutoff, skin)
                                .0
                                .is_gt()
                        {
                            continue;
                        }
                        part.edges.push(id as u32);
                        if d2 <= list.contact_limit2 {
                            part.contacts.push((i as u32, id as u32));
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma,popcnt")]
    fn search_wide<const GROUP: bool>(
        &self,
        list: &Neighbors,
        grid: &Grid,
        [cutoff, inner]: [f64; 2],
        skin: f64,
        _cpu: crate::avx512::Avx512,
        part: &mut Block,
    ) {
        use std::arch::x86_64::*;
        let max2 = _mm512_set1_pd((cutoff + skin).powi(2));
        let inner2 = _mm512_set1_pd(inner * inner);
        let outer2 = _mm512_set1_pd(cutoff * cutoff);
        // Includes every packet which could enter the inner cutoff
        // before any atom moves more than half the skin. This bounds
        // scratch storage only. Physical radii are tested on every step.
        let shell2 = _mm512_set1_pd((inner + skin).powi(2) + list.distance_guard);
        for i in part.rows.clone() {
            part.offsets.push(part.edges.len());
            let x = _mm512_set1_pd(list.coords[i].0[0]);
            let y = _mm512_set1_pd(list.coords[i].0[1]);
            let z = _mm512_set1_pd(list.coords[i].0[2]);
            let exclude = _mm256_set1_epi32(i as i32);
            for bin in grid.stencil(self.bin[i]) {
                let from = self.offsets[bin];
                let end = self.offsets[bin + 3];
                part.edges.reserve(end - from);
                let mut n = part.edges.len();
                for k in (from..end).step_by(8) {
                    // SAFETY: k is below total and each packed array has
                    // at least seven extra readable elements. Stores include only
                    // the live lanes of this range, whose maximum output
                    // length was reserved above.
                    unsafe {
                        let dx = _mm512_sub_pd(_mm512_loadu_pd(self.x.as_ptr().add(k)), x);
                        let dy = _mm512_sub_pd(_mm512_loadu_pd(self.y.as_ptr().add(k)), y);
                        let dz = _mm512_sub_pd(_mm512_loadu_pd(self.z.as_ptr().add(k)), z);
                        let ids = _mm256_loadu_si256(self.id.as_ptr().add(k).cast());
                        let d2 = _mm512_add_pd(
                            _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                            _mm512_mul_pd(dz, dz),
                        );
                        let live = ((1u16 << ((end - k).min(8))) - 1) as u8;
                        let eligible = live & _mm256_cmpneq_epi32_mask(ids, exclude);
                        let mut mask = eligible & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(d2, max2);
                        let near = eligible
                            & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(
                                _mm512_abs_pd(_mm512_sub_pd(d2, max2)),
                                _mm512_set1_pd(list.distance_guard),
                            );
                        let close = eligible
                            & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(
                                d2,
                                _mm512_set1_pd(list.contact_limit2),
                            );
                        // Keep both exceptional masks off the common
                        // compress-store path. In particular Vec growth
                        // while recording a contact must stay cold.
                        if (near | close) != 0 {
                            if near != 0 {
                                mask = (mask & !near)
                                    | list.borderline(i, &self.id[k..], near, cutoff, skin);
                            }
                            if close != 0 {
                                part.record_contacts(i, &self.id[k..], close & mask);
                            }
                        }
                        let ids = if GROUP {
                            let middle = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(d2, inner2);
                            let outer = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(d2, shell2);
                            let bits = |m| _mm256_maskz_set1_epi32(m, 1 << GROUP_SHIFT);
                            // If the two skins overlap, the angular
                            // class takes precedence for scratch sizing.
                            let far = outer & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(d2, outer2);
                            _mm256_or_si256(
                                ids,
                                _mm256_add_epi32(
                                    bits(middle),
                                    _mm256_add_epi32(bits(outer), bits(far)),
                                ),
                            )
                        } else {
                            ids
                        };
                        _mm256_mask_compressstoreu_epi32(
                            part.edges.as_mut_ptr().add(n).cast(),
                            mask,
                            ids,
                        );
                        n += mask.count_ones() as usize;
                    }
                }
                // SAFETY: the masked compress stores initialize exactly
                // n - old_len consecutive u32 values inside the allocation.
                unsafe {
                    part.edges.set_len(n);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod reduced;
