//! Share a sufficiently wide force list, or search at the independent
//! analysis radius without touching the force evaluator's list or buffers.
use super::*;
use crate::{simulation::Cpu, spatial::SpatialState};
#[cfg(target_arch = "x86_64")]
mod wide;
use crate::neighbors::{Builder, ID_MASK, Neighbors, PairOrder, Point, Range};
use crate::team::{Team, ranges};

pub(crate) struct Histogram {
    cutoff: f64,
    bins: usize,
    parts: Vec<Part>,
    points: Vec<Point>,
    grid: Option<Box<Grid>>,
    sites: Vec<Site>,
}

impl std::fmt::Debug for Histogram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Histogram")
            .field("cutoff", &self.cutoff)
            .field("bins", &self.bins)
            .finish_non_exhaustive()
    }
}

struct Work {
    centers: usize,
    candidates: u64,
    directed: bool,
}

#[derive(Default)]
struct Part {
    rows: std::ops::Range<usize>,
    end_rows: std::ops::Range<usize>,
    counts: Vec<u64>,
}

#[derive(Default)]
struct Grid {
    builder: Builder,
    list: Neighbors,
}

struct Radius {
    cutoff: f64,
    #[cfg(target_arch = "x86_64")]
    cpu: Cpu,
}
impl Range for Radius {
    const ORDER: PairOrder = PairOrder::ByImage;
    #[cfg(target_arch = "x86_64")]
    fn search_cpu(&self) -> Option<crate::avx512::Avx512> {
        match self.cpu {
            Cpu::Wide(token) => Some(token),
            Cpu::Portable => None,
        }
    }
    fn maximum(&self) -> f64 {
        self.cutoff
    }
    fn cutoff(&self, _: usize, _: usize) -> f64 {
        self.cutoff
    }
}

impl Grid {
    fn build(&mut self, state: SpatialState<'_>, team: &mut Team, cutoff: f64) -> Result<()> {
        self.list.rebuild(
            &mut self.builder,
            team,
            &state.system().cell,
            &state.system().positions,
            &Radius {
                cutoff,
                #[cfg(target_arch = "x86_64")]
                cpu: state.cpu(),
            },
            0.,
        )
    }
}

struct Shells {
    cutoff: f64,
    upper: f64,
    scale: f64,
    interior: f64,
}

impl Shells {
    fn new(bins: usize, cutoff: f64, guard: f64) -> Self {
        let scale = bins as f64 / cutoff;
        // The list guard includes twice the buffered radius times the
        // Cartesian position error. Inflate only the *uncertainty test*.
        // Shell membership in that region is decided exactly.
        let uncertain = (guard / cutoff) * scale + 16. * f64::EPSILON * bins as f64;
        Self {
            cutoff,
            upper: cutoff * cutoff + guard,
            scale,
            interior: 0.5 - uncertain,
        }
    }

    #[inline(always)]
    fn add(&self, counts: &mut [u64], d: Vec3, exact: impl FnOnce() -> usize) {
        let r2 = dot(d, d);
        if r2 > self.upper {
            return;
        }
        let scaled = r2.sqrt() * self.scale;
        let bin = scaled as u32;
        let k = if ((scaled - bin as f64) - 0.5).abs() < self.interior {
            bin as usize
        } else {
            exact()
        };
        if let Some(count) = counts.get_mut(k) {
            *count += 1;
        }
    }
}

impl Histogram {
    pub fn new(bins: usize, cutoff: f64) -> Self {
        Self {
            cutoff,
            bins,
            parts: Vec::new(),
            points: Vec::new(),
            grid: None,
            sites: Vec::new(),
        }
    }

    pub fn counts_mut(&mut self) -> &mut [u64] {
        &mut self.parts[0].counts
    }

    pub fn sample(
        &mut self,
        state: SpatialState<'_>,
        team: &mut Team,
        force: &Neighbors,
        half: bool,
        minimum: f64,
        mask: Option<&[u8]>,
    ) -> Result<()> {
        let system = state.system();
        let n = system.ids.len();
        if n < 2 {
            return invalid("RDF needs at least two atoms");
        }
        let cutoff = self.cutoff;
        let bins = self.bins;
        let shared = cutoff <= minimum;
        let (list, half) = if shared {
            (force, half)
        } else {
            let extent = image_extent(&system.cell, cutoff)?;
            // A 3x3x3 linked-cell stencil covers the entire population
            // when the cutoff is comparable to the cell heights. Stream
            // the candidate slabs instead of materializing dense images.
            if 27. * extent.iter().product::<f64>() >= 1. || extent.iter().any(|&r| r > 1.) {
                return self.slabs(state, team, extent, mask);
            }
            let grid = self.grid.get_or_insert_with(Box::default);
            // Independent searches need just one orientation of each pair.
            if grid.build(state, team, cutoff).is_err() {
                // Very large translations can exceed the packing limit at
                // this radius even though the original force list fits.
                return self.slabs(state, team, extent, mask);
            }
            (&grid.list, true)
        };
        let coords = list.analysis_points(&system.positions, &mut self.points);
        let shells = Shells::new(bins, cutoff, list.distance_guard);
        let rows = Rows {
            system,
            list,
            coords,
            mask,
            shells,
            bins,
        };
        let cpu = state.cpu();
        let real = list.owners.len() == n;
        // A directed list contributes only neighbors with greater owner
        // indices. Pair ranges from opposite ends to share the early rows
        // (more increments) as well as late rows (mostly tests). Half lists
        // have already selected the contributing orientation. Charge half
        // a packet per center for row setup and partially filled packets.
        let cost = |i: usize| list.offsets[i] as u64 + 4 * i as u64;
        Self::accumulate(
            &mut self.parts,
            bins,
            team,
            Work {
                centers: n,
                // A half list has removed reverse pairs. Keep a larger
                // grain for freshly packed images to limit traffic between
                // the writer and readers of the coordinate and owner arrays.
                candidates: list.len() as u64 * if half && (real || shared) { 2 } else { 1 },
                directed: !half,
            },
            cost,
            |part| {
                // All real points keep their atom index. If the list
                // contains no replicas the owner mapping is the identity.
                if real {
                    rows.histogram::<true, false>(cpu, part);
                } else if !shared {
                    rows.histogram::<false, true>(cpu, part);
                } else {
                    rows.histogram::<false, false>(cpu, part);
                }
            },
        );
        Ok(())
    }

    fn accumulate(
        parts: &mut Vec<Part>,
        bins: usize,
        team: &mut Team,
        work: Work,
        cost: impl Fn(usize) -> u64,
        fill: impl Fn(&mut Part) + Sync,
    ) {
        let n = work.centers;
        let limit = if work.directed { n.div_ceil(2) } else { n };
        let workers = (work.candidates / bins.max(2048) as u64)
            .clamp(1, limit.min(team.len()) as u64) as usize;
        let chunks = if work.directed && workers > 1 {
            n.min(2 * workers)
        } else {
            workers
        };
        if workers > parts.len() {
            parts.resize_with(workers, Part::default);
        }
        let parts = &mut parts[..workers];
        // Pair equal-cost ranges, which may have very different lengths.
        // When the number of ranges is odd the middle one stands alone.
        let mut ranges = ranges(chunks, n, cost);
        for part in &mut *parts {
            part.rows = ranges.next().unwrap();
            part.end_rows = 0..0;
        }
        for (part, rows) in parts[..chunks - workers].iter_mut().rev().zip(ranges) {
            part.end_rows = rows;
        }
        team.run(parts, |_, part| {
            part.counts.resize(bins, 0);
            part.counts.fill(0);
            fill(part);
        });
        let (first, rest) = parts.split_first_mut().unwrap();
        for part in rest {
            for (sum, &v) in first.counts.iter_mut().zip(&part.counts) {
                *sum += v;
            }
        }
    }
}

struct Rows<'a> {
    system: &'a System,
    list: &'a Neighbors,
    coords: &'a [Point],
    mask: Option<&'a [u8]>,
    shells: Shells,
    bins: usize,
}

impl Rows<'_> {
    fn histogram<const REAL: bool, const BY_IMAGE: bool>(&self, cpu: Cpu, part: &mut Part) {
        match cpu {
            Cpu::Portable => {
                if let Some(mask) = self.mask {
                    self.portable::<REAL, BY_IMAGE>(part, |i| mask[i] != 0);
                } else {
                    self.portable::<REAL, BY_IMAGE>(part, |_| true);
                }
            }
            #[cfg(target_arch = "x86_64")]
            Cpu::Wide(token) => {
                // SAFETY: the trajectory carries the checked ISA capability.
                unsafe { wide::histogram::<REAL, BY_IMAGE>(token, self, part) }
            }
        }
    }

    fn portable<const REAL: bool, const BY_IMAGE: bool>(
        &self,
        part: &mut Part,
        member: impl Fn(usize) -> bool,
    ) {
        for i in part.rows.clone().chain(part.end_rows.clone()) {
            if member(i) {
                self.scalar::<REAL, BY_IMAGE>(
                    &mut part.counts,
                    i,
                    self.list.tagged_row(i),
                    &member,
                );
            }
        }
    }

    #[inline(always)]
    fn owner<const REAL: bool>(&self, id: usize) -> usize {
        if REAL { id } else { self.list.owners[id] }
    }

    #[cold]
    fn exact(&self, i: usize, j: usize) -> usize {
        crate::exact::shell(
            self.system.positions[i],
            self.system.positions[self.list.owners[j]],
            self.list.image_difference(i, j),
            &self.system.cell.vectors(),
            self.shells.cutoff,
            self.bins,
        )
    }

    #[inline(always)]
    fn scalar<const REAL: bool, const BY_IMAGE: bool>(
        &self,
        counts: &mut [u64],
        i: usize,
        row: &[u32],
        member: impl Fn(usize) -> bool,
    ) {
        let [x, y, z, _] = self.coords[i].0;
        for &edge in row {
            let j = (edge & ID_MASK) as usize;
            let owner = self.owner::<REAL>(j);
            // Image ordering already chose the orientation. With a borrowed
            // list, owner order also drops the reverse of each directed pair.
            if owner == i || (!BY_IMAGE && owner < i) || !member(owner) {
                continue;
            }
            let [a, b, c, _] = self.coords[j].0;
            self.shells
                .add(counts, [a - x, b - y, c - z], || self.exact(i, j));
        }
    }
}

struct Site {
    position: Vec3,
    fraction: Vec3,
    image: Vec3,
}

impl Histogram {
    // At large radii a linked-cell list could take quadratic space. For
    // d = q - p, any admissible lattice offset k satisfies
    // |fraction(d)[a] + k[a]| <= cutoff * |reciprocal[a]|.
    fn slabs(
        &mut self,
        state: SpatialState<'_>,
        team: &mut Team,
        extent: Vec3,
        mask: Option<&[u8]>,
    ) -> Result<()> {
        use crate::geometry::INVERSE_PAD;
        let s = state.system();
        let h = s.cell.vectors();
        let cutoff = self.cutoff;
        let bins = self.bins;
        let mut bound = [0_f64; 3];
        let mut primary = 0_f64;
        self.sites.clear();
        for &p in &s.positions {
            let f = s.cell.fractional(p);
            let image = f.map(|x| -x.floor());
            let position = if image == [0.; 3] {
                p
            } else {
                crate::exact::translated(p, image, &h)
            };
            for a in 0..3 {
                bound[a] = bound[a].max(p[a].abs());
                primary = primary.max(position[a].abs());
            }
            self.sites.push(Site {
                position,
                fraction: add(f, image),
                image,
            });
        }
        let (images, defect) = s.cell.image_bounds(bound);
        let width = extent.map(|w| w * (1. + INVERSE_PAD) + (INVERSE_PAD + 2. * defect) * images);
        let halo = (1. + width.into_iter().fold(0., f64::max)) / (1. - defect);
        let width = width.map(|w| w + halo * defect);
        let span = h.iter().flatten().map(|x| x.abs()).sum::<f64>();
        let error = 32. * f64::EPSILON * (primary + span * halo + cutoff);
        let shells = Shells::new(bins, cutoff, (2. * cutoff + error) * error);
        let search = Slabs {
            s,
            sites: &self.sites,
            mask,
            width,
            shells,
            bins,
        };
        let cpu = state.cpu();
        let pairs = |i: usize| i as u64 * i.saturating_sub(1) as u64 / 2;
        Self::accumulate(
            &mut self.parts,
            bins,
            team,
            Work {
                centers: search.sites.len(),
                candidates: pairs(search.sites.len()),
                directed: false,
            },
            pairs,
            |part| match cpu {
                #[cfg(target_arch = "x86_64")]
                Cpu::Wide(token) if search.sites.len() >= 8 => {
                    // SAFETY: token was checked at simulation setup.
                    unsafe { wide::slabs(token, &search, part) }
                }
                _ => match search.mask {
                    Some(m) => search.scalar(part, |i| m[i] != 0),
                    None => search.scalar(part, |_| true),
                },
            },
        );
        Ok(())
    }
}

struct Slabs<'a> {
    s: &'a System,
    sites: &'a [Site],
    mask: Option<&'a [u8]>,
    width: Vec3,
    shells: Shells,
    bins: usize,
}

impl Slabs<'_> {
    #[cold]
    fn exact(&self, i: usize, j: usize, offset: Vec3) -> usize {
        let image = add(sub(self.sites[j].image, self.sites[i].image), offset);
        crate::exact::shell(
            self.s.positions[i],
            self.s.positions[j],
            image,
            &self.s.cell.vectors(),
            self.shells.cutoff,
            self.bins,
        )
    }

    fn scalar(&self, part: &mut Part, member: impl Fn(usize) -> bool) {
        use crate::geometry::mul;
        let h = self.s.cell.vectors();
        for i in part.rows.clone() {
            if !member(i) {
                continue;
            }
            let p = &self.sites[i];
            for (j, q) in self.sites[..i].iter().enumerate() {
                if !member(j) {
                    continue;
                }
                let d = sub(q.position, p.position);
                let f = sub(q.fraction, p.fraction);
                // f lies in [-1,1]. Translating both nonnegative
                // endpoints by one lets truncation implement floor.
                let range = |a: usize| {
                    let lo = 1 - ((1. + self.width[a] + f[a]) as i32);
                    let end = (1. + self.width[a] - f[a]) as i32;
                    lo..end
                };
                for a in range(0) {
                    let da = add(d, mul(h[0], a as f64));
                    for b in range(1) {
                        let db = add(da, mul(h[1], b as f64));
                        for c in range(2) {
                            let delta = add(db, mul(h[2], c as f64));
                            self.shells.add(&mut part.counts, delta, || {
                                self.exact(i, j, [a as f64, b as f64, c as f64])
                            });
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn paired_ranges_share_uneven_work_and_visit_every_center_once() {
    // Each group below costs 4096 units, but has one, two or four rows.
    let mut weights = vec![4096; 2];
    weights.extend([2048; 4]);
    weights.extend([1024; 16]);
    let mut team = Team::new(4).unwrap();
    let mut parts = Vec::new();
    for (weights, directed, expected) in [
        (weights.as_slice(), true, Some(8192)),
        (&[2048; 7], true, None), // one unpaired center
        (&[2048; 7], false, None),
        (&[16; 3], true, Some(48)), // one worker
        (&[2048; 8], true, Some(4096)),
    ] {
        let n = weights.len();
        let cost = |i| weights[..i].iter().sum::<u64>();
        Histogram::accumulate(
            &mut parts,
            n,
            &mut team,
            Work {
                centers: n,
                candidates: cost(n),
                directed,
            },
            cost,
            |part| {
                let mut load = 0;
                for i in part.rows.clone().chain(part.end_rows.clone()) {
                    load += weights[i];
                    part.counts[i] += 1;
                }
                if let Some(expected) = expected {
                    assert_eq!(load, expected);
                }
                if !directed {
                    assert!(part.end_rows.is_empty());
                }
            },
        );
        assert_eq!(parts[0].counts, vec![1; n]);
    }
}
