//! Share a sufficiently wide force list, or search at the independent
//! analysis radius without touching the force evaluator's list or buffers.
use super::*;
use crate::{simulation::Cpu, spatial::SpatialState};
#[cfg(target_arch = "x86_64")]
mod wide;
use crate::neighbors::{Builder, ID_MASK, Neighbors, Point, Range};
use crate::team::{Team, partition};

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

#[derive(Default)]
struct Part {
    rows: std::ops::Range<usize>,
    counts: Vec<u64>,
}

#[derive(Default)]
struct Grid {
    builder: Builder,
    list: Neighbors,
}

struct Radius<const HALF: bool> {
    cutoff: f64,
    #[cfg(target_arch = "x86_64")]
    cpu: Cpu,
}
impl<const HALF: bool> Range for Radius<HALF> {
    const HALF: bool = HALF;
    #[cfg(target_arch = "x86_64")]
    fn uniform_avx(&self) -> Option<crate::avx512::Avx512> {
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
    fn build<const HALF: bool>(
        &mut self,
        state: SpatialState<'_>,
        team: &mut Team,
        cutoff: f64,
    ) -> Result<bool> {
        self.list.rebuild(
            &mut self.builder,
            team,
            &state.system.cell,
            &state.system.positions,
            &Radius::<HALF> {
                cutoff,
                #[cfg(target_arch = "x86_64")]
                cpu: state.cpu,
            },
            0.,
        )?;
        Ok(HALF)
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

    pub fn counts(&self) -> &[u64] {
        &self.parts[0].counts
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
        let system = state.system;
        let n = system.ids.len();
        if n < 2 {
            return invalid("RDF needs at least two atoms");
        }
        let cutoff = self.cutoff;
        let bins = self.bins;
        let (list, half) = if cutoff <= minimum {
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
            // The portable grid stores half lists. The vector stencil
            // writes full rows, just like the AVX-512 pair force kernel.
            let built = match state.cpu {
                Cpu::Portable => grid.build::<true>(state, team, cutoff),
                #[cfg(target_arch = "x86_64")]
                Cpu::Wide(_) => grid.build::<false>(state, team, cutoff),
            };
            let Ok(half) = built else {
                // Very large translations can exceed the packing limit at
                // this radius even though the original force list fits.
                return self.slabs(state, team, extent, mask);
            };
            (&grid.list, half)
        };
        let coords = list.analysis_points(&system.positions, &mut self.points);
        let shells = Shells::new(bins, cutoff, list.distance_guard);
        let rows = Rows {
            system,
            list,
            coords,
            half,
            mask,
            shells,
            bins,
        };
        let cpu = state.cpu;
        Self::accumulate(
            &mut self.parts,
            bins,
            team,
            n,
            |i| list.offsets[i] as u64,
            |part| match cpu {
                Cpu::Portable => rows.portable(part),
                #[cfg(target_arch = "x86_64")]
                Cpu::Wide(token) => {
                    // SAFETY: the trajectory carries the checked ISA capability.
                    unsafe { wide::histogram(token, &rows, part) }
                }
            },
        );
        Ok(())
    }

    fn accumulate(
        parts: &mut Vec<Part>,
        bins: usize,
        team: &mut Team,
        n: usize,
        cost: impl Fn(usize) -> u64,
        fill: impl Fn(&mut Part) + Sync,
    ) {
        let workers = (cost(n) as usize / bins.max(2048)).clamp(1, n.min(team.len()));
        if workers > parts.len() {
            parts.resize_with(workers, Part::default);
        }
        let parts = &mut parts[..workers];
        partition(parts, n, cost, |p, r| p.rows = r);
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
    half: bool,
    mask: Option<&'a [u8]>,
    shells: Shells,
    bins: usize,
}

impl Rows<'_> {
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

    #[inline]
    fn scalar(&self, counts: &mut [u64], i: usize, row: &[u32]) {
        let [x, y, z, _] = self.coords[i].0;
        for &edge in row {
            let j = (edge & ID_MASK) as usize;
            let owner = self.list.owners[j];
            if owner == i || (!self.half && owner < i) || self.mask.is_some_and(|m| m[owner] == 0) {
                continue;
            }
            let [a, b, c, _] = self.coords[j].0;
            self.shells
                .add(counts, [a - x, b - y, c - z], || self.exact(i, j));
        }
    }

    fn portable(&self, part: &mut Part) {
        for i in part.rows.clone() {
            if self.mask.is_none_or(|m| m[i] != 0) {
                self.scalar(&mut part.counts, i, self.list.tagged_row(i));
            }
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
        let s = state.system;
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
        let cpu = state.cpu;
        Self::accumulate(
            &mut self.parts,
            bins,
            team,
            search.sites.len(),
            |i| i as u64 * i.saturating_sub(1) as u64 / 2,
            |part| match cpu {
                #[cfg(target_arch = "x86_64")]
                Cpu::Wide(token) if search.sites.len() >= 8 => {
                    // SAFETY: token was checked at simulation setup.
                    unsafe { wide::slabs(token, &search, part) }
                }
                _ => search.scalar(part),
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

    fn scalar(&self, part: &mut Part) {
        use crate::geometry::mul;
        let h = self.s.cell.vectors();
        for i in part.rows.clone() {
            if self.mask.is_some_and(|m| m[i] == 0) {
                continue;
            }
            let p = &self.sites[i];
            for (j, q) in self.sites[..i].iter().enumerate() {
                if self.mask.is_some_and(|m| m[j] == 0) {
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
