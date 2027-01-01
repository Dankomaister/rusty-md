//! Lifetime and sizing of immutable NEP parameters and per-rank scratch.
use super::{
    driver::{Buffer, allocation, grid, read_into, rows},
    kernels::LoadedModule,
    nep::{COUNTERS, DEMAND, Pair, Plan, Row, Shape, Slot, batch, mixed, refine, short_lanes},
    storage::{Array, View},
};
use crate::{Nep4, Result, Vec3, atomic_number};
use cuda_core::CudaStream;
use std::sync::Arc;

mod precision;

// Only the selected representation owns storage. Unused addresses in the
// device view are null. Forks keep the shape and the parameter Arc.
enum Values {
    // The local network only needs this plane in shared memory.
    Local,
    Double(Buffer<f64>),
    Single(Buffer<f32>),
}

impl Values {
    fn fits(&self, len: usize) -> bool {
        match self {
            Self::Local => true,
            Self::Double(b) => b.len() >= len,
            Self::Single(b) => b.len() >= len,
        }
    }

    fn new(stream: &CudaStream, s: Shape, n: usize) -> Result<Self> {
        Ok(if s.tile == 0 {
            Self::Double(allocation(stream, n)?)
        } else {
            Self::Single(allocation(stream, n)?)
        })
    }

    fn double(&self) -> Array<f64> {
        match self {
            Self::Double(b) => Array::of(b),
            _ => Array::default(),
        }
    }

    fn single(&self) -> Array<f32> {
        match self {
            Self::Single(b) => Array::of(b),
            _ => Array::default(),
        }
    }
}

struct Workspace {
    capacity: usize,
    used: Buffer<u64>,
    order: Option<Buffer<u32>>,
    row: Buffer<Row>,
    work: Buffer<u32>,
    bond: Buffer<f64>,
    g: Option<Buffer<f64>>,
    dg: Option<Buffer<f64>>,
    projected: Option<Buffer<mixed::Projection>>,
    y: Values,
    moment: Option<Buffer<f64>>,
    adjoint: Values,
    q: Option<Buffer<f64>>,
    dq: Values,
    activation: Buffer<f64>,
    factor: Option<Buffer<f64>>,
    gradient: Buffer<Vec3>,
    reverse: Buffer<Array<Vec3>>,
    angles: Buffer<u32>,
    permutation: Buffer<Slot>,
}

impl Workspace {
    fn new(stream: &CudaStream, s: Shape, n: usize, edges: usize, local: bool) -> Result<Self> {
        debug_assert!(edges.is_multiple_of(32));
        let moments = n * s.na * s.nc;
        let projected = edges.saturating_mul(s.edge_channels());
        let buckets = if s.grouped() { s.types } else { 0 };
        // The mixed network keeps these intermediates in shared memory.
        let global = |size| (s.tile == 0).then(|| allocation(stream, size)).transpose();
        Ok(Self {
            capacity: edges,
            used: allocation(stream, COUNTERS + 2 * buckets)?,
            order: (buckets != 0)
                .then(|| allocation(stream, n * buckets))
                .transpose()?,
            row: allocation(stream, n)?,
            // One row index per warp in the front region and at most
            // one short group per center in the back region.
            work: allocation(stream, edges / 32 + n)?,
            bond: allocation(
                stream,
                edges.saturating_mul(if s.outer > 0. { 9 } else { 7 }),
            )?,
            g: global(projected)?,
            dg: global(projected)?,
            projected: (s.tile != 0)
                .then(|| allocation(stream, projected))
                .transpose()?,
            y: Values::new(stream, s, edges.saturating_mul(s.nc))?,
            moment: if s.factored() {
                Some(allocation(stream, n * s.br * mixed::PARTIALS)?)
            } else {
                global(moments)?
            },
            adjoint: if local {
                Values::Local
            } else {
                Values::new(stream, s, moments)?
            },
            q: global(n * s.inputs)?,
            dq: if local {
                Values::Local
            } else {
                Values::new(stream, s, n * s.inputs)?
            },
            activation: allocation(stream, n * s.hidden)?,
            factor: global(n * s.hidden)?,
            gradient: allocation(stream, edges)?,
            reverse: allocation(stream, edges)?,
            angles: allocation(stream, n.saturating_mul(2))?,
            permutation: allocation(stream, edges)?,
        })
    }
}

struct Parameters {
    raw: Buffer<f64>,
    elements: Buffer<Vec3>,
    pair: Buffer<Pair>,
    coef: Values,
    w: Values,
    invalid: Buffer<u32>,
}

pub(super) struct Fit {
    shape: Shape,
    local_block: Option<u32>,
    parameters: Arc<Parameters>,
    space: Workspace,
    table: Buffer<Plan>,
}

impl Fit {
    /// Read addresses only, in the unpermuted order of the neighbor list.
    #[cfg(test)]
    pub(super) fn gradient_slots(
        &self,
        stream: &CudaStream,
        degree: &[u32],
        slots: &mut Vec<(Array<Vec3>, Array<Vec3>)>,
    ) -> Result<()> {
        let w = &self.space;
        let spans = super::driver::prefix(stream, &w.row, degree.len())?;
        let reverse = super::driver::prefix(stream, &w.reverse, w.capacity)?;
        let gradient = Array::of(&w.gradient);
        for (row, &count) in spans.iter().zip(degree) {
            for slot in row.slots(count) {
                slots.push((gradient.offset(slot), reverse[slot]));
            }
        }
        Ok(())
    }

    pub fn select(model: &Nep4, sites_per_rank: usize) -> Result<Shape> {
        let (tile, map) = precision::select(model)?;
        let d = model.dimensions();
        let types = model.species().len();
        let [inner, outer] = model.zbl().unwrap_or([0.; 2]);
        Ok(Shape {
            types,
            nr: d.radial,
            na: d.angular,
            br: d.radial_basis,
            ba: d.angular_basis,
            degree: d.l_max,
            nc: d.l_max * (d.l_max + 2),
            extra: d
                .extra
                .iter()
                .enumerate()
                .fold(0, |mask, (k, &on)| mask | (u32::from(on) << k)),
            inputs: d.descriptors(),
            hidden: d.hidden,
            inner,
            outer,
            raw_len: model.parameters().len(),
            tile,
            radial_map: u16::from(map),
            batch: batch::size(tile, types, sites_per_rank),
        })
    }

    /// Choose a block for computing edge gradients inside the network.
    /// Estimate occupancy from the register use of the SM 8.9 build.
    /// The narrow network fits five such blocks per SM, against seven
    /// for the separate pass. Avoid adding a wave. For the wide network
    /// fit one wave by assigning one or two threads per neuron.
    pub fn local_block(s: Shape, sites: usize, sm: usize) -> Option<u32> {
        if s.batch != 0 || s.factored() {
            return None;
        }
        match s.tile {
            64 if sites <= 5 * sm || (sites > 7 * sm && sites <= 10 * sm) => Some(128),
            128 if sites <= 2 * sm => Some(256),
            128 if sites <= 4 * sm => Some(128),
            _ => None,
        }
    }

    pub fn new(
        stream: &CudaStream,
        model: &Nep4,
        n: usize,
        stride: usize,
        s: Shape,
        local_block: Option<u32>,
    ) -> Result<Self> {
        let Shape { tile, types, .. } = s;
        let coeffs = if tile == 0 {
            s.coeffs()
        } else {
            mixed::coeffs(s)
        };
        let elements: Vec<Vec3> = model
            .species()
            .iter()
            .zip(model.cutoffs())
            .map(|(name, &[r, a])| [r, a, atomic_number(name).unwrap_or_default() as f64])
            .collect();
        // The large-grid layout packs short rows from the other end.
        // Start with room for an average of one and a half warps, while
        // keeping all neighbor rows at their original stride. A larger
        // demand uses the regular capacity retry before any force reads.
        let slots = if short_lanes(n) == 0 {
            stride
        } else {
            stride.min(48)
        };
        let mut fit = Self {
            shape: s,
            local_block,
            parameters: Arc::new(Parameters {
                raw: Buffer::from_host(stream, model.parameters())?,
                elements: Buffer::from_host(stream, &elements)?,
                pair: allocation(stream, types * types)?,
                coef: Values::new(stream, s, types * types * coeffs)?,
                w: Values::new(
                    stream,
                    s,
                    types
                        * if tile == 0 {
                            s.hidden * s.inputs
                        } else {
                            2 * tile * tile
                        },
                )?,
                invalid: allocation(stream, types + types * types + 1)?,
            }),
            space: Workspace::new(
                stream,
                s,
                n,
                (n * slots).next_multiple_of(32),
                local_block.is_some(),
            )?,
            table: allocation(stream, 1)?,
        };
        fit.update(stream)?;
        Ok(fit)
    }
    pub fn fork(&self, stream: &CudaStream, n: usize, stride: usize) -> Result<Self> {
        let edges = (n * self.space.capacity.div_ceil(self.space.row.len()))
            .next_multiple_of(32)
            .min(n * stride);
        self.fork_with_capacity(stream, n, edges)
    }
    pub fn capacity(&self) -> usize {
        self.space.capacity
    }

    // Edge demand is checked on the device. All row-indexed storage
    // must fit before the first reservation, even for an empty row.
    pub fn fits_rows(&self, n: usize) -> bool {
        let w = &self.space;
        let s = self.shape;
        let moments = n * s.na * s.nc;
        let sums = if s.factored() {
            n * s.br * mixed::PARTIALS
        } else {
            moments
        };
        w.row.len() >= n
            && w.work.len() >= w.capacity / 32 + n
            && w.angles.len() >= 2 * n
            && w.order.as_ref().is_none_or(|b| b.len() >= n * s.types)
            && w.moment.as_ref().is_none_or(|b| b.len() >= sums)
            && w.adjoint.fits(moments)
            && w.q.as_ref().is_none_or(|b| b.len() >= n * s.inputs)
            && w.dq.fits(n * s.inputs)
            && w.activation.len() >= n * s.hidden
            && w.factor.as_ref().is_none_or(|b| b.len() >= n * s.hidden)
    }
    pub fn fork_with_capacity(&self, stream: &CudaStream, n: usize, edges: usize) -> Result<Self> {
        let mut fit = Self {
            shape: self.shape,
            local_block: self.local_block,
            parameters: self.parameters.clone(),
            space: Workspace::new(stream, self.shape, n, edges, self.local_block.is_some())?,
            table: allocation(stream, 1)?,
        };
        fit.update(stream)?;
        Ok(fit)
    }
    fn update(&mut self, stream: &CudaStream) -> Result<()> {
        self.table.copy_from_host(stream, &[self.plan()])?;
        Ok(())
    }

    // Both the persistent device table and the graph arguments name
    // the same buffers. Rebinding after growth replaces both together.
    pub(super) fn plan(&self) -> Plan {
        let w = &self.space;
        Plan {
            shape: self.shape,
            mixed: mixed::Storage {
                g: w.projected.as_ref().map_or_else(Array::default, Array::of),
                y: w.y.single(),
                adjoint: w.adjoint.single(),
                dq: w.dq.single(),
                coef: self.parameters.coef.single(),
                w: self.parameters.w.single(),
            },
            raw: Array::of(&self.parameters.raw),
            elements: Array::of(&self.parameters.elements),
            pair: Array::of(&self.parameters.pair),
            coef: self.parameters.coef.double(),
            w: self.parameters.w.double(),
            invalid: Array::of(&self.parameters.invalid),
            capacity: w.capacity,
            used: Array::of(&w.used),
            order: w.order.as_ref().map_or_else(Array::default, Array::of),
            row: Array::of(&w.row),
            work: Array::of(&w.work),
            bond: Array::of(&w.bond),
            g: w.g.as_ref().map_or_else(Array::default, Array::of),
            dg: w.dg.as_ref().map_or_else(Array::default, Array::of),
            y: w.y.double(),
            moment: w.moment.as_ref().map_or_else(Array::default, Array::of),
            adjoint: w.adjoint.double(),
            q: w.q.as_ref().map_or_else(Array::default, Array::of),
            dq: w.dq.double(),
            activation: Array::of(&w.activation),
            factor: w.factor.as_ref().map_or_else(Array::default, Array::of),
            gradient: Array::of(&w.gradient),
            reverse: Array::of(&w.reverse),
            angles: Array::of(&w.angles),
            permutation: Array::of(&w.permutation),
        }
    }
    pub fn resize(mut self, stream: &CudaStream, n: usize, stride: usize) -> Result<Self> {
        let mut demand = [0_u64];
        read_into(stream, &self.space.used, DEMAND, &mut demand)?;
        let required = demand[0] as usize;
        if required <= self.space.capacity && self.fits_rows(n) {
            self.space.used.zero_async(stream)?;
            return Ok(self);
        }
        let capacity = (required + required.div_ceil(4))
            .next_multiple_of(32)
            .min(n * stride)
            .max(self.space.capacity);
        // All ranks have completed, and retry rebuilds every row. Retire
        // the transient arrays before allocating the larger set. Keep
        // parameters and the indirection table at their old addresses.
        // An edit buffer can have spare rows. Growing just the packed
        // edges must not discard those rows while the list still owns them.
        let rows = n.max(self.space.row.len());
        drop(self.space);
        self.space = Workspace::new(
            stream,
            self.shape,
            rows,
            capacity,
            self.local_block.is_some(),
        )?;
        self.update(stream)?;
        Ok(self)
    }
    pub fn address(&self) -> u64 {
        self.table.cu_deviceptr()
    }

    pub fn prepare(
        &self,
        code: &LoadedModule,
        stream: &CudaStream,
        table: &Buffer<View>,
    ) -> Result<()> {
        let s = self.shape;
        let work = (s.types * s.channels()).max(s.hidden * s.inputs) * s.types;
        // SAFETY: Each output index covers a distinct pair, channel or
        // weight. Errors on a species use atomic flags.
        unsafe {
            code.nep_prepare(stream, grid(work, 128), table.cu_deviceptr())?;
        }
        Ok(())
    }

    pub fn evaluate(
        &self,
        code: &LoadedModule,
        stream: &CudaStream,
        addr: u64,
        view: View,
        need: u32,
    ) -> Result<()> {
        let s = self.shape;
        let n = view.end - view.begin;
        let plan = self.plan();
        // SAFETY: Stream order is the dependency order of the chain rule.
        // Padded edge lanes check the live degree. Every warp reduction
        // receives complete warps and each result has a unique writer.
        unsafe {
            // The ring of radius keys in mixed::shell_quartet belongs to a
            // single warp. Keep exactly one warp per geometry block.
            let sites = grid(n * 32 + short_lanes(n), 32);
            if s.factored() {
                code.nep_geometry_factored(stream, sites, view, addr, plan, need)?;
            } else {
                code.nep_geometry(stream, sites, view, addr, plan, need)?;
            }
            // Both projection and differentiation use independent edge
            // threads. Limit the last partially occupied block to two warps.
            let edges = grid(self.space.capacity, 64);
            if s.tile != 0 {
                if s.factored() {
                    code.nep_project_factored(stream, edges, view, addr, plan)?;
                } else {
                    code.nep_project_mixed(stream, edges, view, addr, plan)?;
                }
                if s.batch != 0 {
                    // Sum of per-species ceilings, with at most one
                    // partial block per species. Live counts stay on device.
                    let blocks = n.div_ceil(s.batch as usize) + s.types - 1;
                    let launch = rows(blocks, 256, 256);
                    match (s.tile == 64, s.factored()) {
                        (true, false) => {
                            code.nep_batch_64(stream, launch, view, addr, plan, need)?
                        }
                        (false, false) => {
                            code.nep_batch_128(stream, launch, view, addr, plan, need)?
                        }
                        (true, true) => {
                            code.nep_batch_factored_64(stream, launch, view, addr, plan, need)?
                        }
                        (false, true) => {
                            code.nep_batch_factored_128(stream, launch, view, addr, plan, need)?
                        }
                    }
                } else if let Some(block) = self.local_block {
                    let launch = rows(n, block as usize, block);
                    if s.tile == 64 {
                        code.nep_network_local_64(stream, launch, view, addr, plan, need)?;
                    } else {
                        code.nep_network_local_128(stream, launch, view, addr, plan, need)?;
                    }
                } else if s.tile == 64 {
                    code.nep_network_64(stream, rows(n, 128, 128), view, addr, plan, need)?;
                } else {
                    code.nep_network_128(stream, rows(n, 256, 256), view, addr, plan, need)?;
                }
                if s.factored() {
                    code.nep_backward_factored(stream, edges, view, addr, plan)?;
                } else if self.local_block.is_none() {
                    code.nep_backward_mixed(stream, edges, view, addr, plan)?;
                }
                // Inspect one group of centers per block before any
                // rank can read the final gradients or activations.
                code.nep_refine(
                    stream,
                    rows(n.div_ceil(refine::SITES), 128, 128),
                    view,
                    addr,
                    plan.angles,
                    need,
                )?;
                return Ok(());
            }
            // Reading the opposite row and scattering its two outputs
            // costs more than a short radial expansion. Reserve the shared
            // projection for more than two warps' worth of coefficients.
            // Mapped rows always use the mono kernel. It writes basis
            // planes directly, without scattering to a reverse slot.
            let mono = s.radial_map != 0 || (s.types == 1 && s.br * s.nr > 64);
            match (mono, s.br.max(s.ba)) {
                (true, ..=9) => code.nep_mono_8(stream, edges, addr)?,
                (true, 10..=13) => code.nep_mono_12(stream, edges, addr)?,
                (true, 14..=17) => code.nep_mono_16(stream, edges, addr)?,
                (true, _) => code.nep_mono(stream, edges, addr)?,
                (false, ..=9) => code.nep_bonds_8(stream, edges, addr)?,
                (false, 10..=13) => code.nep_bonds_12(stream, edges, addr)?,
                (false, 14..=17) => code.nep_bonds_16(stream, edges, addr)?,
                _ => code.nep_bonds(stream, edges, addr)?,
            }
            code.nep_moments(
                stream,
                rows(n, s.radial_planes() * 32 + s.na.div_ceil(2) * s.nc, 128),
                addr,
            )?;
            if s.radial_map != 0 {
                code.nep_radial_map(stream, grid(n * 32, 32), addr, 0)?;
            }
            if s.nc != 0 {
                code.nep_invariants(stream, grid(n * s.na, 32), addr)?;
            }
            code.nep_neural(stream, grid(n * s.hidden, 128), addr, need)?;
            code.nep_derivatives(stream, grid(n * s.inputs, 128), addr)?;
            if s.radial_map != 0 {
                code.nep_radial_map(stream, grid(n * 32, 32), addr, 1)?;
            }
            if s.nc != 0 {
                let channels = grid(n * s.na, 32);
                match s.extra {
                    ..=7 => code.nep_adjoint_2(stream, channels, addr)?,
                    8..=15 => code.nep_adjoint_3(stream, channels, addr)?,
                    _ => code.nep_adjoint(stream, channels, addr)?,
                }
            }
            if s.nc <= 24 {
                code.nep_backward_short(stream, edges, addr)?;
            } else {
                code.nep_backward(stream, edges, addr)?;
            }
        }
        Ok(())
    }
}
