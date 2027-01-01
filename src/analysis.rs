//! Measurements taken at completed steps, independently of output.
//! See docs/PROTOCOL.md for definitions and membership conventions.
mod cohort;
mod rdf;
use crate::geometry::{add, dot, sub};
use crate::spatial::Group;
use crate::{
    AtomId, Cell, Error, KB, MASS_VELOCITY_TO_EV, Result, Simulation, System, Vec3, invalid,
    positive,
};
use cohort::Cohort;
pub(crate) use rdf::Histogram;
#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex};

/// A scientific measurement and its fixed parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Analysis {
    /// Mean of per-frame pair correlation functions, on [0, cutoff) in Å.
    Rdf {
        /// Number of equal-width shells.
        bins: usize,
        /// Outer radius in Å.
        cutoff: f64,
    },
    /// Single-origin, unwrapped mean squared displacement in Å².
    Msd,
    /// Single-origin Einstein estimate, MSD/(6t), in Å²/fs.
    Diffusion,
    /// Single-origin Green–Kubo shear viscosity integral in Pa s.
    Viscosity {
        /// Reference temperature in K.
        temperature: f64,
    },
}

impl Analysis {
    pub(crate) fn validate(self, cell: &Cell) -> Result<()> {
        match self {
            Self::Rdf { bins, cutoff } => {
                if !(1..=1_000_000).contains(&bins)
                    || !positive(cutoff.powi(3))
                    || !positive((cutoff / bins as f64).powi(3))
                {
                    return invalid(
                        "RDF needs 1..=1000000 bins and a positive representable cutoff",
                    );
                }
                image_extent(cell, cutoff)?;
            }
            Self::Viscosity { temperature } if !positive(temperature * KB) => {
                return invalid("viscosity needs a positive reference temperature in K");
            }
            _ => {}
        }
        Ok(())
    }
}

/// The most recent sampled result, retained until the next computation.
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    /// Total number of samples taken.
    pub samples: u64,
    /// Actual time of this sample in fs.
    pub time: f64,
    /// Time since the current origin in fs.
    pub lag: f64,
    /// Number of atoms contributing to this sample.
    pub atoms: usize,
    /// A single scalar, or the RDF values in order of increasing radius.
    pub values: Vec<f64>,
    /// Exact integer for an integer-valued script `compute value`. Use this
    /// for IDs or counters that exceed the precision of `values[0]`.
    pub integer: Option<i128>,
}

#[derive(Debug)]
enum Accumulator {
    #[cfg(feature = "cuda")]
    Cuda(Arc<Mutex<crate::cuda::Measurement>>),
    Rdf(Box<Histogram>),
    Displacements(Cohort),
    Stress {
        initial: Vec3,
        previous: Vec3,
        edits: u64,
        members: Vec<AtomId>,
    },
}

/// A live accumulator for one trajectory. Only calls to [Self::sample]
/// contribute measurements. Inspecting [Self::reading] never samples.
#[derive(Debug)]
pub struct Measurement {
    kind: Analysis,
    group: Option<Group>,
    start: f64,
    data: Accumulator,
    last: Reading,
}

impl Measurement {
    #[cfg(feature = "cuda")]
    pub(crate) fn publication(&self) -> Option<crate::cuda::Publication> {
        if let Accumulator::Cuda(meter) = &self.data {
            Some(meter.lock().unwrap().publication())
        } else {
            None
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn update_device(&mut self, g: &crate::cuda::Resident) -> Result<()> {
        let Accumulator::Cuda(meter) = &mut self.data else {
            unreachable!()
        };
        meter.lock().unwrap().update_device(g, self.group.as_ref())
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn sampler(
        &self,
        g: &crate::cuda::Resident,
        need: crate::simulation::Need,
        index: usize,
    ) -> Result<crate::cuda::Sampler> {
        let Accumulator::Cuda(meter) = &self.data else {
            unreachable!()
        };
        crate::cuda::Sampler::history(g, need, index, self.group.as_ref(), meter.clone())
    }
    /// Set the reference time and, where needed, the initial positions or
    /// shear stress. Viscosity requires full observations at the origin and
    /// at each sample. Other analyses need only the atomic state.
    pub fn new(kind: Analysis, md: &Simulation) -> Result<Self> {
        Self::create(kind, md, None)
    }

    /// Restrict both RDF endpoints and the displacement cohort to a group.
    /// For viscosity use the selected subsystem in isolation in the same
    /// cell, restarting its origin after edits or a change of sampled IDs.
    pub fn for_group(kind: Analysis, md: &Simulation, group: Group) -> Result<Self> {
        Self::create(kind, md, Some(group))
    }

    fn create(kind: Analysis, md: &Simulation, group: Option<Group>) -> Result<Self> {
        md.require_valid()?;
        let host = || -> Result<Accumulator> {
            kind.validate(&md.system().cell)?;
            Ok(match kind {
                Analysis::Rdf { bins, cutoff } => {
                    Accumulator::Rdf(Box::new(Histogram::new(bins, cutoff)))
                }
                Analysis::Msd | Analysis::Diffusion => {
                    let mask = group.as_ref().map(|g| g.mask(md.spatial()?)).transpose()?;
                    Accumulator::Displacements(Cohort::new(md, mask.as_deref().map(Vec::as_slice)))
                }
                Analysis::Viscosity { .. } => {
                    let members = group
                        .as_ref()
                        .map(|g| g.ids(md.spatial()?))
                        .transpose()?
                        .unwrap_or_default();
                    let initial = if members.is_empty() && group.is_some() {
                        [0.; 3]
                    } else {
                        shear(md, group.as_ref())?
                    };
                    Accumulator::Stress {
                        initial,
                        previous: initial,
                        edits: md.statistics().particle_edits,
                        members,
                    }
                }
            })
        };
        #[cfg(feature = "cuda")]
        let data = match md.gpu() {
            Some(g) => Accumulator::Cuda(Arc::new(Mutex::new(crate::cuda::Measurement::new(
                g,
                kind,
                group.as_ref(),
            )?))),
            None => host()?,
        };
        #[cfg(not(feature = "cuda"))]
        let data = host()?;
        let width = if let Analysis::Rdf { bins, .. } = kind {
            bins
        } else {
            1
        };
        Ok(Self {
            kind,
            group,
            start: md.time(),
            data,
            last: Reading {
                samples: 0,
                time: md.time(),
                lag: 0.,
                atoms: 0,
                values: vec![0.; width],
                integer: None,
            },
        })
    }

    /// The fixed parameters of this measurement.
    pub fn analysis(&self) -> Analysis {
        self.kind
    }

    /// Latest result, or None before the first sample.
    pub fn reading(&self) -> Option<&Reading> {
        (self.last.samples > 0).then_some(&self.last)
    }

    /// Add one sample at the current completed step of the same trajectory.
    /// A failed integration leaves the last reading and accumulator intact.
    pub fn sample(&mut self, md: &Simulation) -> Result<&Reading> {
        md.require_valid()?;
        #[cfg(feature = "cuda")]
        if let Accumulator::Cuda(meter) = &mut self.data {
            let g = md
                .gpu()
                .ok_or_else(|| Error("CUDA measurement requires its original trajectory".into()))?;
            meter
                .lock()
                .unwrap()
                .sample(g, self.group.as_ref(), &mut self.last)?;
            return Ok(&self.last);
        } else if md.gpu().is_some() {
            return invalid("CPU measurement requires a CPU trajectory");
        }
        let s = md.system();
        let now = md.time();
        let last = &mut self.last;
        if now < last.time {
            return invalid("measurement time moved backwards");
        }
        let selected = self
            .group
            .as_ref()
            .map(|g| g.mask(md.spatial()?))
            .transpose()?;
        let mask = selected.as_deref().map(Vec::as_slice);
        let mut atoms = mask.map_or(s.ids.len(), |m| m.iter().map(|&v| v as usize).sum());
        if atoms == 0 {
            return invalid("cannot sample an empty group");
        }
        match &mut self.data {
            #[cfg(feature = "cuda")]
            Accumulator::Cuda(_) => unreachable!(),
            Accumulator::Rdf(histogram) => {
                let Analysis::Rdf { cutoff, .. } = self.kind else {
                    unreachable!()
                };
                if atoms < 2 {
                    return invalid("RDF needs at least two atoms");
                }
                md.rdf(histogram, mask)?;
                let counts = histogram.counts_mut();
                let width = cutoff / counts.len() as f64;
                let pairs = atoms as f64 * (atoms - 1) as f64 * 0.5;
                let factor =
                    s.cell.volume() / (pairs * 4. * std::f64::consts::PI / 3. * width.powi(3));
                // Stage the new means in the consumed histogram. Its
                // counts are cleared before each sample. A failure in
                // any bin must leave every published bin unchanged.
                for (i, (n, &x)) in counts.iter_mut().zip(&last.values).enumerate() {
                    let k = i as f64;
                    let g = *n as f64 * factor / (3. * k * (k + 1.) + 1.);
                    let next = x + (g - x) / (last.samples + 1) as f64;
                    if !next.is_finite() {
                        return invalid("non-finite analysis result");
                    }
                    *n = next.to_bits();
                }
                for (x, &bits) in last.values.iter_mut().zip(counts.iter()) {
                    *x = f64::from_bits(bits);
                }
            }
            Accumulator::Displacements(origin) => {
                let population = atoms;
                let (survivors, sum) = origin.displacement(md, mask);
                atoms = survivors;
                // Follow the original cohort. A wholly replaced population
                // starts a new cohort at the first sample with no survivors.
                if atoms == 0 {
                    self.start = now;
                    *origin = Cohort::new(md, mask);
                    atoms = population;
                }
                let msd = sum / atoms as f64;
                last.values[0] = if self.kind == Analysis::Diffusion {
                    if now == self.start {
                        0.
                    } else {
                        msd / (6. * (now - self.start))
                    }
                } else {
                    msd
                };
            }
            Accumulator::Stress {
                initial,
                previous,
                edits,
                members,
            } => {
                let current = shear(md, self.group.as_ref())?;
                let changed = mask.is_some_and(|m| {
                    let ids = s
                        .ids
                        .iter()
                        .zip(m)
                        .filter_map(|(&id, &v)| (v != 0).then_some(id));
                    if ids.clone().eq(members.iter().copied()) {
                        return false;
                    }
                    members.clear();
                    members.extend(ids);
                    true
                });
                let Analysis::Viscosity { temperature } = self.kind else {
                    unreachable!()
                };
                if changed || *edits != md.statistics().particle_edits {
                    // A change of membership breaks the stress correlation,
                    // including insert/delete pairs between two samples.
                    *edits = md.statistics().particle_edits;
                    self.start = now;
                    *initial = current;
                    last.values[0] = 0.;
                } else {
                    // Stress here is extensive (eV). Average the three
                    // shears and use a trapezoid of the actual elapsed time.
                    const EV_FS_PER_A3_TO_PA_S: f64 = 1.602_176_634e-4;
                    let scale = EV_FS_PER_A3_TO_PA_S / (3. * s.cell.volume() * KB * temperature);
                    last.values[0] +=
                        0.5 * (now - last.time) * scale * dot(*initial, add(*previous, current));
                }
                *previous = current;
            }
        }
        if !last.values.iter().all(|v| v.is_finite()) {
            return invalid("non-finite analysis result");
        }
        last.samples += 1;
        last.atoms = atoms;
        last.time = now;
        last.lag = now - self.start;
        Ok(last)
    }
}

fn shear(md: &Simulation, group: Option<&Group>) -> Result<Vec3> {
    let subset = group
        .map(|g| md.subset(g, crate::simulation::Need::Full))
        .transpose()?;
    let sample = match &subset {
        Some(scope) => Some(md.subset_sample(scope)?),
        None => md.sample(),
    };
    let w = sample
        .and_then(|s| s.virial)
        .ok_or_else(|| Error("viscosity requires a current virial (full sampling)".into()))?;
    let kinetic = md
        .cpu()
        .shear(md.system(), subset.as_ref().map(|v| v.mask()));
    Ok(std::array::from_fn(|k| {
        let (a, b) = [(0, 1), (0, 2), (1, 2)][k];
        0.5 * (w[a][b] + w[b][a]) + MASS_VELOCITY_TO_EV * kinetic[k]
    }))
}

// The requested RDF radius can exceed both the force cutoff and any cell
// height. For a displacement d within the sphere, |b_i · d| <= |b_i| R,
// where b_i are reciprocal rows. Enumerate exactly those candidate slabs,
// then apply the spherical test in Cartesian coordinates.
fn image_extent(cell: &Cell, cutoff: f64) -> Result<Vec3> {
    let extent = cell.reciprocal.map(|b| dot(b, b).sqrt() * cutoff);
    if extent.iter().map(|x| (2. * x + 1.).ceil()).product::<f64>() > 10_000_000. {
        return invalid("RDF cutoff spans too many periodic images");
    }
    Ok(extent)
}
