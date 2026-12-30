//! Lifetime and sizing of immutable NEP parameters and per-rank scratch.
use super::{
    driver::{Buffer, allocation, grid, read_into, rows},
    kernels::LoadedModule,
    nep::{Bond, COUNTERS, DEMAND, Pair, Plan, Row, Shape},
    storage::{Array, View},
};
use crate::{Nep4, Result, Vec3, atomic_number};
use cuda_core::CudaStream;
use std::sync::Arc;

struct Workspace {
    capacity: usize,
    used: Buffer<u64>,
    row: Buffer<Row>,
    work: Buffer<u32>,
    bond: Buffer<Bond>,
    g: Buffer<f64>,
    dg: Buffer<f64>,
    y: Buffer<f64>,
    moment: Buffer<f64>,
    adjoint: Buffer<f64>,
    q: Buffer<f64>,
    dq: Buffer<f64>,
    activation: Buffer<f64>,
    factor: Buffer<f64>,
    gradient: Buffer<Vec3>,
    reverse: Buffer<Array<Vec3>>,
    angles: Buffer<u32>,
    permutation: Buffer<u32>,
}

impl Workspace {
    fn new(stream: &CudaStream, s: Shape, n: usize, edges: usize) -> Result<Self> {
        let moments = n * s.na * s.nc;
        Ok(Self {
            capacity: edges,
            used: allocation(stream, COUNTERS)?,
            row: allocation(stream, n)?,
            work: allocation(stream, edges / 32)?,
            bond: allocation(stream, edges)?,
            g: allocation(stream, edges.saturating_mul(s.channels()))?,
            dg: allocation(stream, edges.saturating_mul(s.channels()))?,
            y: allocation(stream, edges.saturating_mul(s.nc))?,
            moment: allocation(stream, moments)?,
            adjoint: allocation(stream, moments)?,
            q: allocation(stream, n * s.inputs)?,
            dq: allocation(stream, n * s.inputs)?,
            activation: allocation(stream, n * s.hidden)?,
            factor: allocation(stream, n * s.hidden)?,
            gradient: allocation(stream, edges)?,
            reverse: allocation(stream, edges)?,
            angles: allocation(stream, n)?,
            permutation: allocation(stream, edges)?,
        })
    }
}

struct Parameters {
    raw: Buffer<f64>,
    elements: Buffer<Vec3>,
    pair: Buffer<Pair>,
    coef: Buffer<f64>,
    w: Buffer<f64>,
    invalid: Buffer<u32>,
}

pub(super) struct Fit {
    shape: Shape,
    parameters: Arc<Parameters>,
    space: Workspace,
    table: Buffer<Plan>,
}

impl Fit {
    pub fn new(stream: &CudaStream, model: &Nep4, n: usize, stride: usize) -> Result<Self> {
        let d = model.dimensions();
        let types = model.species().len();
        let [inner, outer] = model.zbl().unwrap_or([0.; 2]);
        let s = Shape {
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
        };
        let elements: Vec<Vec3> = model
            .species()
            .iter()
            .zip(model.cutoffs())
            .map(|(name, &[r, a])| [r, a, atomic_number(name).unwrap_or_default() as f64])
            .collect();
        let mut fit = Self {
            shape: s,
            parameters: Arc::new(Parameters {
                raw: Buffer::from_host(stream, model.parameters())?,
                elements: Buffer::from_host(stream, &elements)?,
                pair: allocation(stream, types * types)?,
                coef: allocation(stream, types * types * s.coeffs())?,
                w: allocation(stream, types * s.hidden * s.inputs)?,
                invalid: allocation(stream, types + types * types + 1)?,
            }),
            space: Workspace::new(stream, s, n, n * stride)?,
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
    pub fn fork_with_capacity(&self, stream: &CudaStream, n: usize, edges: usize) -> Result<Self> {
        let mut fit = Self {
            shape: self.shape,
            parameters: self.parameters.clone(),
            space: Workspace::new(stream, self.shape, n, edges)?,
            table: allocation(stream, 1)?,
        };
        fit.update(stream)?;
        Ok(fit)
    }
    fn update(&mut self, stream: &CudaStream) -> Result<()> {
        let w = &self.space;
        self.table.copy_from_host(
            stream,
            &[Plan {
                shape: self.shape,
                raw: Array::of(&self.parameters.raw),
                elements: Array::of(&self.parameters.elements),
                pair: Array::of(&self.parameters.pair),
                coef: Array::of(&self.parameters.coef),
                w: Array::of(&self.parameters.w),
                invalid: Array::of(&self.parameters.invalid),
                capacity: w.capacity,
                used: Array::of(&w.used),
                row: Array::of(&w.row),
                work: Array::of(&w.work),
                bond: Array::of(&w.bond),
                g: Array::of(&w.g),
                dg: Array::of(&w.dg),
                y: Array::of(&w.y),
                moment: Array::of(&w.moment),
                adjoint: Array::of(&w.adjoint),
                q: Array::of(&w.q),
                dq: Array::of(&w.dq),
                activation: Array::of(&w.activation),
                factor: Array::of(&w.factor),
                gradient: Array::of(&w.gradient),
                reverse: Array::of(&w.reverse),
                angles: Array::of(&w.angles),
                permutation: Array::of(&w.permutation),
            }],
        )?;
        Ok(())
    }
    pub fn resize(&mut self, stream: &CudaStream, n: usize, stride: usize) -> Result<()> {
        let mut demand = [0_u64];
        read_into(stream, &self.space.used, DEMAND, &mut demand)?;
        let required = demand[0] as usize;
        if required <= self.space.capacity && n <= self.space.row.len() {
            self.space.used.zero_async(stream)?;
            return Ok(());
        }
        let capacity = (required + required.div_ceil(4))
            .next_multiple_of(32)
            .min(n * stride)
            .max(self.space.capacity);
        self.space = Workspace::new(stream, self.shape, n, capacity)?;
        self.update(stream)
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
        n: usize,
        need: u32,
    ) -> Result<()> {
        let s = self.shape;
        // SAFETY: Stream order is the dependency order of the chain rule.
        // Padded edge lanes check the live degree. Every warp reduction
        // receives complete warps and each result has a unique writer.
        unsafe {
            // One warp owns the complete ordered row. End its block
            // independently, even if adjacent rows take longer.
            code.nep_geometry(stream, grid(n * 32, 32), addr)?;
            // The sparse permutation spans eight aligned groups at a time.
            let edges = grid(self.space.capacity.next_multiple_of(256), 128);
            // Reading the opposite row and scattering its two outputs
            // costs more than a short radial expansion. Reserve the shared
            // projection for more than two warps' worth of coefficients.
            let shared = s.types == 1 && s.br * s.nr > 64;
            match (shared, s.br.max(s.ba)) {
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
                rows(n, s.nr * 32 + s.na.div_ceil(2) * s.nc, 128),
                addr,
            )?;
            if s.nc != 0 {
                code.nep_invariants(stream, grid(n * s.na, 32), addr)?;
            }
            code.nep_neural(stream, grid(n * s.hidden, 128), addr, need)?;
            code.nep_derivatives(stream, grid(n * s.inputs, 128), addr)?;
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
