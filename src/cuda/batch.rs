//! Standalone Cell operations. The caller supplies and requests the entire
//! batch. MD and insertion use the same device functions in situ.
use super::{driver::*, program, storage::Array, *};
use crate::{Cell, Tensor, Vec3};
use cuda_core::DeviceCopy;

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct Pair {
    h: Tensor,
    a: Vec3,
    b: Vec3,
}

pub(super) fn apply(x: Array<Pair>, y: Array<Vec3>, error: Array<u32>, n: usize, wrap: u32) {
    let i = force::index();
    if i < n {
        let Pair { h, a, b } = x.get(i);
        let c = geometry::lattice(h);
        let d = if wrap != 0 {
            Cell::prepared(h, c.inv, c.volume).wrap_device(a)
        } else {
            let (_, image) = placement::nearest_image(error, &c, a, b, 0.);
            crate::exact::device_displacement(a, b, image, &h)
        };
        y.set(i, d);
    }
}

pub(crate) fn run(
    devices: CudaDevices,
    inputs: impl ExactSizeIterator<Item = (Cell, Vec3, Vec3)>,
    wrap: bool,
) -> Result<Vec<Vec3>> {
    let modules = programs(devices)?;
    let mut result = Vec::with_capacity(inputs.len());
    let mut inputs = inputs;
    // Independent queries have no shared trajectory state. Preserve the
    // input order and use the same ordinal ordering as the MD partition.
    for (i, code) in modules.iter().enumerate() {
        let n = inputs.len().div_ceil(modules.len() - i);
        if n == 0 {
            continue;
        }
        let stream = code.context.new_stream()?;
        let rows: Vec<_> = inputs
            .by_ref()
            .take(n)
            .map(|(cell, a, b)| Pair {
                h: cell.vectors(),
                a,
                b,
            })
            .collect();
        let data = Buffer::from_host(&stream, &rows)?;
        let out = allocation::<Vec3>(&stream, n)?;
        let error = allocation::<u32>(&stream, 1)?;
        // SAFETY: All three local buffers outlive completion on this stream.
        // Each thread owns one output triple, with an atomic error flag.
        unsafe {
            code.cell_queries(
                &stream,
                grid(n, 64),
                data.cu_deviceptr(),
                out.cu_deviceptr(),
                error.cu_deviceptr(),
                n,
                u32::from(wrap),
            )?;
        }
        program::query::diagnostic(read(&stream, &error)?)?;
        let at = result.len();
        result.resize(at + n, [0.; 3]);
        out.copy_to_host(&stream, &mut result[at..])?;
    }
    Ok(result)
}
