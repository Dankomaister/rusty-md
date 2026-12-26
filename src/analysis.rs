//! Measurements taken at completed steps, independently of output.
//! See docs/PROTOCOL.md for definitions and membership conventions.
mod rdf;
use crate::geometry::{add, dot, sub};
use crate::{
    AtomId, Cell, Error, KB, MASS_VELOCITY_TO_EV, Result, Simulation, System, Vec3, invalid,
    positive,
};
pub(crate) use rdf::Histogram;
use std::collections::BTreeMap;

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
    Rdf(Box<Histogram>),
    Displacements(BTreeMap<AtomId, Vec3>),
    Stress {
        initial: Vec3,
        previous: Vec3,
        edits: u64,
    },
}

/// A live accumulator for one trajectory. Only calls to [Self::sample]
/// contribute measurements. Inspecting [Self::reading] never samples.
#[derive(Debug)]
pub struct Measurement {
    kind: Analysis,
    start: f64,
    data: Accumulator,
    last: Reading,
}

fn reference(s: &System) -> BTreeMap<AtomId, Vec3> {
    s.ids
        .iter()
        .copied()
        .zip(s.positions.iter().copied())
        .collect()
}

impl Measurement {
    /// Set the reference time and, where needed, the initial positions or
    /// shear stress. Viscosity requires full observations at the origin and
    /// at each sample. Other analyses need only the atomic state.
    pub fn new(kind: Analysis, md: &Simulation) -> Result<Self> {
        kind.validate(&md.system().cell)?;
        let data = match kind {
            Analysis::Rdf { bins, cutoff } => {
                Accumulator::Rdf(Box::new(Histogram::new(bins, cutoff)))
            }
            Analysis::Msd | Analysis::Diffusion => {
                Accumulator::Displacements(reference(md.system()))
            }
            Analysis::Viscosity { .. } => {
                let initial = shear(md)?;
                Accumulator::Stress {
                    initial,
                    previous: initial,
                    edits: md.statistics().particle_edits,
                }
            }
        };
        let width = if let Analysis::Rdf { bins, .. } = kind {
            bins
        } else {
            1
        };
        Ok(Self {
            kind,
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
    pub fn sample(&mut self, md: &Simulation) -> Result<&Reading> {
        let s = md.system();
        let now = md.time();
        let last = &mut self.last;
        if now < last.time {
            return invalid("measurement time moved backwards");
        }
        let mut atoms = s.ids.len();
        match &mut self.data {
            Accumulator::Rdf(histogram) => {
                let Analysis::Rdf { cutoff, .. } = self.kind else {
                    unreachable!()
                };
                md.rdf(histogram)?;
                let counts = histogram.counts();
                let width = cutoff / counts.len() as f64;
                let pairs = atoms as f64 * (atoms - 1) as f64 * 0.5;
                let factor =
                    s.cell.volume() / (pairs * 4. * std::f64::consts::PI / 3. * width.powi(3));
                for (i, (&n, x)) in counts.iter().zip(&mut last.values).enumerate() {
                    let k = i as f64;
                    let g = n as f64 * factor / (3. * k * (k + 1.) + 1.);
                    *x += (g - *x) / (last.samples + 1) as f64;
                }
            }
            Accumulator::Displacements(origin) => {
                let mut sum = 0.;
                atoms = 0;
                for (id, &p) in s.ids.iter().zip(&s.positions) {
                    if let Some(&initial) = origin.get(id) {
                        let d = sub(p, initial);
                        sum += dot(d, d);
                        atoms += 1;
                    }
                }
                // Follow the original cohort. A wholly replaced population
                // starts a new cohort at the first sample with no survivors.
                if atoms == 0 {
                    self.start = now;
                    *origin = reference(s);
                    atoms = s.ids.len();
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
            } => {
                let current = shear(md)?;
                let Analysis::Viscosity { temperature } = self.kind else {
                    unreachable!()
                };
                if *edits != md.statistics().particle_edits {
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

fn shear(md: &Simulation) -> Result<Vec3> {
    let w = md
        .sample()
        .and_then(|s| s.virial)
        .ok_or_else(|| Error("viscosity requires a current virial (full sampling)".into()))?;
    let s = md.system();
    Ok([(0, 1), (0, 2), (1, 2)].map(|(a, b)| {
        let kinetic = s
            .velocities
            .iter()
            .zip(&s.masses)
            .map(|(v, m)| m * v[a] * v[b])
            .sum::<f64>();
        0.5 * (w[a][b] + w[b][a]) + MASS_VELOCITY_TO_EV * kinetic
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
