//! Execution choices are independent of input physics.
use crate::{Backend, Error, Result, invalid};

/// A nonempty set of visible CUDA device ordinals. GPU ordinals follow
/// CUDA_VISIBLE_DEVICES. The lowest selected ordinal coordinates the run.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CudaDevices(u64);

impl CudaDevices {
    /// Select one device or a set of devices for a single trajectory.
    pub fn new(ordinals: &[usize]) -> Result<Self> {
        if ordinals.is_empty() {
            return invalid("select at least one CUDA device");
        }
        let mut set = 0;
        for &id in ordinals {
            if id >= 64 {
                return invalid(format!("CUDA device ordinal {id} outside 0..64"));
            }
            if set & (1u64 << id) != 0 {
                return invalid(format!("duplicate CUDA device {id}"));
            }
            set |= 1u64 << id;
        }
        Ok(Self(set))
    }

    /// The selected ordinals in increasing order.
    pub fn ordinals(self) -> impl Iterator<Item = usize> {
        (0..64).filter(move |id| self.0 & (1u64 << id) != 0)
    }
}

impl std::fmt::Debug for CudaDevices {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.debug_list().entries(self.ordinals()).finish()
    }
}

impl std::str::FromStr for CudaDevices {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        let ids = s
            .split(',')
            .map(|part| {
                part.parse::<usize>()
                    .map_err(|_| Error(format!("invalid CUDA device ordinal {part:?}")))
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new(&ids)
    }
}

impl Backend {
    /// Select CUDA by device ordinal, for example `Backend::cuda(&[0])?`.
    /// Availability and peer connectivity are validated during setup.
    pub fn cuda(ordinals: &[usize]) -> Result<Self> {
        CudaDevices::new(ordinals).map(Self::Cuda)
    }

    /// Check host ISA or CUDA device support and report any failure.
    pub fn require_available(self) -> Result<()> {
        match self {
            Self::Portable => Ok(()),
            Self::Avx512 => crate::simulation::Cpu::new(self).map(|_| ()),
            #[cfg(feature = "cuda")]
            Self::Cuda(devices) => crate::cuda::require_available(devices),
            #[cfg(not(feature = "cuda"))]
            Self::Cuda(_) => invalid(
                "built without CUDA support. Build with tools/cuda-oxide.sh build --release",
            ),
        }
    }

    /// Whether this build and machine support the selected program.
    pub fn is_available(self) -> bool {
        self.require_available().is_ok()
    }
}

impl Backend {
    /// Evaluate [Cell::nearest_displacement](crate::Cell::nearest_displacement)
    /// on a batch of (cell, from, to) triples, in input order. For CUDA this
    /// is an explicit input upload and output readback, independent of MD.
    pub fn nearest_displacements(
        self,
        pairs: &[(crate::Cell, crate::Vec3, crate::Vec3)],
    ) -> Result<Vec<crate::Vec3>> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(devices) = self {
            return crate::cuda::batch::run(devices, pairs.iter().copied(), false);
        }
        self.require_available()?;
        pairs
            .iter()
            .map(|&(cell, a, b)| cell.nearest_displacement(a, b))
            .collect()
    }

    /// Evaluate [Cell::wrap](crate::Cell::wrap) for a batch of (cell, point)
    /// pairs. CUDA reads back the wrapped positions in input order.
    pub fn wrap_positions(self, points: &[(crate::Cell, crate::Vec3)]) -> Result<Vec<crate::Vec3>> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(devices) = self {
            return crate::cuda::batch::run(
                devices,
                points.iter().map(|&(c, p)| (c, p, [0.; 3])),
                true,
            );
        }
        self.require_available()?;
        Ok(points.iter().map(|&(cell, p)| cell.wrap(p)).collect())
    }
}
