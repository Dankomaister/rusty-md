//! Split expensive spatial predicates across disjoint output ranges. No
//! per-query pool or heap task storage, including inside temperature feedback.
use super::{SpatialState, group::Mask};
use crate::geometry::{dot, sub};
use crate::simulation::Cpu;
use crate::team::{MAX_WORKERS, Team};
use crate::{Cell, Error, Result, System, Vec3};

impl SpatialState<'_> {
    pub(super) fn select_rows(
        self,
        out: &mut [u8],
        work: usize,
        apply: impl Fn(usize, &mut [u8]) -> Result<()> + Sync,
    ) -> Result<()> {
        // Unit cost is a short vectorizable distance test. Amortize worker
        // wakeup and preserve at least a full packet per participating task.
        let desired = (work / 8192).min(out.len() / 8);
        if desired < 2 {
            return apply(0, out);
        }
        self.workers.with(|team| {
            let count = desired.min(team.len());
            if count == 1 {
                return apply(0, out);
            }
            let width = out.len().div_ceil(count).next_multiple_of(8);
            if count <= 32 {
                split::<32>(team, out, width, apply)
            } else {
                split::<MAX_WORKERS>(team, out, width, apply)
            }
        })
    }

    pub(super) fn within(self, targets: &[usize], radius: f64, out: &mut [u8]) -> Result<()> {
        if targets.is_empty() {
            out.fill(0);
            return Ok(());
        }
        let search = Search::new(self.system(), targets, radius);
        let work = targets.len().saturating_mul(out.len());
        let cpu = self.cpu();
        self.select_rows(out, work, |first, rows| {
            let prefix = match cpu {
                Cpu::Portable => 0,
                #[cfg(target_arch = "x86_64")]
                Cpu::Wide(token) => {
                    // SAFETY: token certifies the selected ISA.
                    unsafe { super::wide::within(token, &search, first, rows)? }
                }
            };
            for (offset, y) in rows.iter_mut().enumerate().skip(prefix) {
                *y = u8::from(search.matches(first + offset)?);
            }
            Ok(())
        })
    }

    pub(super) fn contacts(
        self,
        p: Vec3,
        masks: &[Mask],
        distances: &mut [f64],
        direct_radius2: f64,
    ) -> Result<bool> {
        let s = self.system();
        distances.fill(f64::INFINITY);
        let (prefix, mut overlap) = match self.cpu() {
            Cpu::Portable => (0, false),
            #[cfg(target_arch = "x86_64")]
            Cpu::Wide(token) => {
                // SAFETY: token certifies the selected ISA.
                unsafe { super::wide::contacts(token, s, p, masks, distances, direct_radius2)? }
            }
        };
        for (i, &other) in s.positions.iter().enumerate().skip(prefix) {
            let raw = sub(other, p);
            let direct = dot(raw, raw);
            let r2 = if direct < direct_radius2 {
                direct
            } else {
                let d = s.cell.nearest_displacement(p, other)?;
                dot(d, d)
            };
            overlap |= r2 == 0.;
            for (min, mask) in distances.iter_mut().zip(masks) {
                if mask[i] != 0 {
                    *min = min.min(r2);
                }
            }
        }
        Ok(overlap)
    }
}

#[inline(never)]
fn split<const N: usize>(
    team: &mut Team,
    out: &mut [u8],
    width: usize,
    apply: impl Fn(usize, &mut [u8]) -> Result<()> + Sync,
) -> Result<()> {
    let count = out.len().div_ceil(width);
    let mut tasks: [(&mut [u8], Option<Error>); N] = std::array::from_fn(|_| Default::default());
    for (task, rows) in tasks.iter_mut().zip(out.chunks_mut(width)) {
        task.0 = rows;
    }
    team.run(&mut tasks[..count], |i, (rows, error)| {
        *error = apply(i * width, rows).err();
    });
    tasks[..count]
        .iter_mut()
        .find_map(|t| t.1.take())
        .map_or(Ok(()), Err)
}

pub(super) struct Search<'a> {
    pub s: &'a System,
    pub targets: &'a [usize],
    radius: f64,
    pub inner: f64,
    pub outer: f64,
    pub width: Vec3,
    pub direct: bool,
}

impl<'a> Search<'a> {
    fn new(s: &'a System, targets: &'a [usize], radius: f64) -> Self {
        let mut lo = s.positions[0];
        let mut hi = lo;
        for &p in &s.positions {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let span = sub(hi, lo);
        let width = image_width(&s.cell, span, radius);
        // No nonzero lattice translation can enter the search radius if
        // the fractional span plus the halo is less than one on every axis.
        let direct = s
            .cell
            .reciprocal
            .iter()
            .zip(width)
            .all(|(&b, w)| dot(b.map(f64::abs), span) + w < 1.);
        let limit = radius * radius;
        // Bound rounding in subtraction, three squares and their sum.
        // The extra subnormal units also cover underflow in a product.
        let error = 16. * f64::EPSILON * limit + f64::from_bits(4);
        Self {
            s,
            targets,
            radius,
            inner: limit - error,
            outer: limit + error,
            width,
            direct,
        }
    }

    fn possible(&self, d: Vec3) -> bool {
        let f = self.s.cell.fractional(d);
        f.iter().any(|x| !x.is_finite() || x.abs() > 4.5e15)
            || (0..3).all(|a| (f[a] - f[a].round()).abs() <= self.width[a])
    }

    pub fn matches(&self, i: usize) -> Result<bool> {
        let p = self.s.positions[i];
        for &j in self.targets {
            if j != i {
                let d = sub(p, self.s.positions[j]);
                let r2 = dot(d, d);
                if r2 <= self.outer && (r2 < self.inner || self.local_edge(i, j))
                    || !self.direct && self.possible(d) && self.other(i, j)?
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    #[cold]
    fn local_edge(&self, i: usize, j: usize) -> bool {
        let [a, b] = [i, j].map(|idx| self.s.positions[idx]);
        crate::exact::distance(a, b, [0.; 3], &self.s.cell.vectors(), self.radius, 0.)
            .0
            .is_le()
    }

    pub fn other(&self, i: usize, j: usize) -> Result<bool> {
        let [a, b] = [i, j].map(|idx| self.s.positions[idx]);
        let d = self.s.cell.nearest_displacement(a, b)?;
        let r2 = dot(d, d);
        Ok(r2 < self.inner
            || (r2 <= self.outer && self.s.cell.contact_at_edge(a, b, self.radius, true)?))
    }
}

fn image_width(cell: &Cell, span: Vec3, radius: f64) -> Vec3 {
    let (size, residual) = cell.image_bounds(span);
    let extent = cell.reciprocal.map(|row| dot(row, row).sqrt() * radius);
    let padding =
        (size + extent.into_iter().fold(0., f64::max) + 1.) * (32. * f64::EPSILON + 4. * residual);
    extent.map(|x| x + padding)
}
