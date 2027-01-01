//! Low-level stream operations. All CUDA handles are owned on the Rust side.
//! The private allocation, copy, cross-context wait and replay helpers
//! enforce stream order around the few low-level driver calls.
use super::{CudaContext, Error, Result, invalid};
use cuda_core::{CudaEvent, CudaStream, DeviceCopy, IntoResult, LaunchConfig, sys};
use std::{marker::PhantomData, sync::Arc};

mod replay;
pub(super) use replay::Replay;

pub(super) fn grid(n: usize, block: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.max(1).div_ceil(block as usize) as u32, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// One checked, typed allocation in a primary context. cuda-core's
/// general buffer releases allocations and polls access events on a
/// background thread. In this program, persistent views and stream/peer
/// barriers already order all uses. Retire storage at the owning boundary
/// so a deferred cuMemFree cannot stall the next integration window.
///
/// Only device POD from this module tree is stored here. Every type
/// accepts a zero bit pattern. An opaque address never yields a host
/// reference and each allocation has exactly one owner.
pub(super) struct Buffer<T: DeviceCopy> {
    address: u64,
    len: usize,
    context: Arc<CudaContext>,
    data: PhantomData<T>,
}

impl<T: DeviceCopy> Drop for Buffer<T> {
    fn drop(&mut self) {
        let ctx = &self.context;
        let result = ctx.bind_to_thread().and_then(|_| {
            // SAFETY: Only malloc_sync creates these buffers. All accesses
            // use the owning stream or a joined peer. Synchronous release
            // also drains accepted work on early returns.
            unsafe { cuda_core::memory::free_sync(self.address) }
        });
        ctx.record_err(result);
    }
}

impl<T: DeviceCopy> Buffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn cu_deviceptr(&self) -> u64 {
        self.address
    }
    pub fn context(&self) -> &CudaContext {
        &self.context
    }

    pub fn from_host(stream: &CudaStream, host: &[T]) -> Result<Self> {
        let mut b = reserve(stream, host.len())?;
        b.copy_from_host(stream, host)?;
        Ok(b)
    }
    pub fn copy_from_host(&mut self, stream: &CudaStream, host: &[T]) -> Result<()> {
        assert_eq!(self.len, host.len());
        stream.context().bind_to_thread()?;
        // SAFETY: Exact extent of the destination. The source remains
        // live until stream completion. All consumers use the same stream
        // or a peer waiting on an event recorded after the copy.
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                self.address,
                host.as_ptr().cast(),
                size_of_val(host),
                stream.cu_stream(),
            )
            .result()?;
        }
        stream.synchronize()?;
        Ok(())
    }
    pub fn copy_to_host(&self, stream: &CudaStream, host: &mut [T]) -> Result<()> {
        assert_eq!(self.len, host.len());
        read_into(stream, self, 0, host)
    }
    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<()> {
        self.zero_bytes(stream, 0, self.len * size_of::<T>())
    }
    fn zero_bytes(&mut self, stream: &CudaStream, offset: usize, bytes: usize) -> Result<()> {
        assert!(offset <= self.len * size_of::<T>() && bytes <= self.len * size_of::<T>() - offset);
        stream.context().bind_to_thread()?;
        // SAFETY: The checked byte range lies inside the allocation.
        // Clearing and later uses are ordered on this stream, including
        // inside a captured graph. No host lease or event poll is needed.
        unsafe {
            cuda_core::memory::memset_d8_async(
                self.address + offset as u64,
                0,
                bytes,
                stream.cu_stream(),
            )?;
        }
        Ok(())
    }
}

pub(super) fn allocation<T: DeviceCopy>(stream: &CudaStream, n: usize) -> Result<Buffer<T>> {
    let mut buffer = reserve(stream, n.max(1))?;
    buffer.zero_async(stream)?;
    Ok(buffer)
}

fn reserve<T: DeviceCopy>(stream: &CudaStream, len: usize) -> Result<Buffer<T>> {
    let bytes = len
        .checked_mul(size_of::<T>())
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| Error("CUDA workspace size overflow".into()))?;
    let ctx = stream.context();
    ctx.bind_to_thread()?;
    let (mut free, mut total) = (0, 0);
    // SAFETY: Both outputs are live size_t values. The owning context is current.
    unsafe {
        sys::cuMemGetInfo_v2(&mut free, &mut total).result()?;
    }
    if bytes > free {
        return invalid(format!(
            "CUDA device {} requires {bytes} additional bytes, only {free} of {total} available",
            ctx.ordinal()
        ));
    }
    // SAFETY: This synchronous allocator makes the storage accessible
    // to enabled peers. The calling context is bound and bytes was checked.
    let address = unsafe { cuda_core::memory::malloc_sync(bytes) }.map_err(|e| {
        Error(format!(
            "CUDA device {} could not allocate {bytes} bytes: {e}",
            ctx.ordinal()
        ))
    })?;
    Ok(Buffer {
        address,
        len,
        context: ctx.clone(),
        data: PhantomData,
    })
}

pub(super) fn read<T: DeviceCopy + Default>(stream: &CudaStream, buffer: &Buffer<T>) -> Result<T> {
    let mut result = [T::default()];
    buffer.copy_to_host(stream, &mut result)?;
    Ok(result[0])
}

pub(super) fn prefix<T: DeviceCopy + Default>(
    stream: &CudaStream,
    buffer: &Buffer<T>,
    count: usize,
) -> Result<Vec<T>> {
    read_at(stream, buffer, 0, count)
}

pub(super) fn read_at<T: DeviceCopy + Default>(
    stream: &CudaStream,
    buffer: &Buffer<T>,
    offset: usize,
    count: usize,
) -> Result<Vec<T>> {
    assert!(offset <= buffer.len() && count <= buffer.len() - offset);
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut host = vec![T::default(); count];
    read_into(stream, buffer, offset, &mut host)?;
    Ok(host)
}

pub(super) fn read_into<T: DeviceCopy>(
    stream: &CudaStream,
    buffer: &Buffer<T>,
    offset: usize,
    host: &mut [T],
) -> Result<()> {
    let count = host.len();
    assert!(offset <= buffer.len() && count <= buffer.len() - offset);
    stream.context().bind_to_thread()?;
    // SAFETY: The buffer is alive and bounds checked. The stream is
    // synchronized before the writable host allocation can be released.
    unsafe {
        sys::cuMemcpyDtoHAsync_v2(
            host.as_mut_ptr().cast(),
            buffer.cu_deviceptr() + (size_of::<T>() * offset) as u64,
            size_of_val(host),
            stream.cu_stream(),
        )
        .result()?;
    }
    stream.synchronize()?;
    Ok(())
}

pub(super) fn peer_wait(stream: &CudaStream, event: &CudaEvent) -> Result<()> {
    stream.context().bind_to_thread()?;
    // SAFETY: CUDA supports a stream wait on a previously recorded event
    // from another context. Both handles belong to the same live program.
    unsafe {
        sys::cuStreamWaitEvent(stream.cu_stream(), event.cu_event(), 0).result()?;
    }
    Ok(())
}

/// Grow a persistent history in device memory without a host snapshot.
pub(super) fn extend<T: DeviceCopy>(
    stream: &CudaStream,
    buffer: &mut Buffer<T>,
    n: usize,
) -> Result<()> {
    if n <= buffer.len() {
        return Ok(());
    }
    let next = allocation(stream, n.next_power_of_two())?;
    stream.context().bind_to_thread()?;
    // SAFETY: Both allocations belong to this context, are disjoint, and
    // the old byte length fits in the new allocation. Reclaim only after
    // this rare growth operation completes.
    unsafe {
        sys::cuMemcpyDtoDAsync_v2(
            next.cu_deviceptr(),
            buffer.cu_deviceptr(),
            buffer.len() * size_of::<T>(),
            stream.cu_stream(),
        )
        .result()?;
    }
    stream.synchronize()?;
    *buffer = next;
    Ok(())
}

pub(super) fn read_word(stream: &CudaStream, buffer: &Buffer<u32>, i: usize) -> Result<u32> {
    let mut x = [0];
    read_into(stream, buffer, i, &mut x)?;
    Ok(x[0])
}

use super::storage::{Completion, Observation, Status};
use crate::simulation::Need;
use std::mem::offset_of;

impl Buffer<Completion> {
    pub fn resume(&mut self, stream: &CudaStream) -> Result<()> {
        self.zero_bytes(
            stream,
            offset_of!(Completion, status) + offset_of!(Status, required),
            size_of::<u32>(),
        )
    }
    pub fn status(&self) -> super::storage::Array<Status> {
        super::storage::Array::at(self.address + offset_of!(Completion, status) as u64)
    }
    pub fn history(&self) -> super::storage::Array<super::storage::History> {
        super::storage::Array::at(self.address + offset_of!(Completion, history) as u64)
    }
    pub fn observation(&self) -> super::storage::Array<Observation> {
        super::storage::Array::at(self.address + offset_of!(Completion, obs) as u64)
    }
}

pub(super) enum Request {
    Kinetic,
    Target,
    Sample(Need),
    Complete(Need),
    History(Need),
}

/// Copy either one scalar, a requested sampling prefix, or status with
/// a sample or a complete block of requested fields. In a block, the
/// earlier fields immediately precede status and the current sample.
pub(super) fn read_result(
    stream: &CudaStream,
    buffer: &Buffer<Completion>,
    request: Request,
) -> Result<Completion> {
    let sample_bytes = |need| match need {
        Need::Forces => 0,
        Need::Kinetic => offset_of!(Observation, potential),
        Need::Energy => offset_of!(Observation, virial),
        Need::Full => size_of::<Observation>(),
    };
    let status = offset_of!(Completion, status);
    let obs = offset_of!(Completion, obs);
    let (offset, bytes) = match request {
        Request::Kinetic => (obs + offset_of!(Observation, kinetic), size_of::<f64>()),
        Request::Target => (obs + offset_of!(Observation, target), size_of::<f64>()),
        Request::Sample(need) => (obs, sample_bytes(need)),
        Request::History(need) => {
            let prefix = sample_bytes(need);
            let earlier = (super::storage::RECENT - 1) * prefix;
            (status - earlier, size_of::<Status>() + earlier + prefix)
        }
        Request::Complete(need) => (status, size_of::<Status>() + sample_bytes(need)),
    };
    // SAFETY: Each requested range consists of whole repr(C) fields.
    unsafe { read_fields(stream, buffer, 0, offset, bytes) }
}

/// Read fields of a device record, leaving the rest initialized.
///
/// # Safety
/// Both ends of the interval must be field boundaries of the same
/// repr(C) record on device and host. The unrequested fields retain
/// their default values, which must be valid in this combination.
unsafe fn read_fields<T: DeviceCopy + Default>(
    stream: &CudaStream,
    buffer: &Buffer<T>,
    index: usize,
    offset: usize,
    bytes: usize,
) -> Result<T> {
    assert!(index < buffer.len() && offset <= size_of::<T>() && bytes <= size_of::<T>() - offset);
    let mut result = T::default();
    stream.context().bind_to_thread()?;
    // SAFETY: Checked allocation extent, caller guarantees whole fields.
    // The initialized stack slot remains live through stream completion.
    unsafe {
        sys::cuMemcpyDtoHAsync_v2(
            (&raw mut result).byte_add(offset).cast(),
            buffer.cu_deviceptr() + (index * size_of::<T>() + offset) as u64,
            bytes,
            stream.cu_stream(),
        )
        .result()?;
    }
    stream.synchronize()?;
    Ok(result)
}

#[derive(Clone, Copy)]
pub(super) enum Report {
    Histogram,
    Measurement,
    Expression,
}

/// A named expression can carry the full signed integer. A real-valued
/// measurement ends with its binary64 value. Histogram bins live apart.
pub(super) fn read_report(
    stream: &CudaStream,
    buffer: &Buffer<super::analysis::Record>,
    report: Report,
) -> Result<super::analysis::Record> {
    use super::analysis::Record;
    let bytes = match report {
        Report::Histogram => offset_of!(Record, error),
        Report::Measurement => offset_of!(Record, scalar),
        Report::Expression => offset_of!(Record, start),
    };
    // SAFETY: The record prefix stops before a whole field. The
    // unrequested history and optional integer have valid zero values.
    unsafe { read_fields(stream, buffer, 0, 0, bytes) }
}

/// Transfer count and error, plus the identity only when explicitly requested.
/// The allocator cursor belongs exclusively to the resident transaction.
pub(super) fn read_plan(
    stream: &CudaStream,
    buffer: &Buffer<super::storage::Change>,
    identity: bool,
) -> Result<super::storage::Change> {
    use super::storage::Change;
    let bytes = if identity {
        std::mem::offset_of!(Change, cursor)
    } else {
        std::mem::offset_of!(Change, id)
    };
    // SAFETY: Both prefixes end on integer field boundaries of Change.
    unsafe { read_fields(stream, buffer, 0, 0, bytes) }
}

#[derive(Clone, Copy)]
pub(crate) enum GroupField {
    Count,
    Temperature,
    Kinetic,
    Moments,
}

pub(super) fn read_group(
    stream: &CudaStream,
    buffer: &Buffer<super::query::Summary>,
    index: usize,
    field: GroupField,
) -> Result<super::query::Summary> {
    use super::query::Summary;
    let (begin, end) = match field {
        GroupField::Count => (0, offset_of!(Summary, temperature)),
        // Temperature must also distinguish an empty mask.
        GroupField::Temperature => (0, offset_of!(Summary, kinetic)),
        GroupField::Kinetic => (offset_of!(Summary, kinetic), offset_of!(Summary, anchor)),
        GroupField::Moments => (offset_of!(Summary, mass), size_of::<Summary>()),
    };
    // SAFETY: Each interval contains whole fields of the requested row.
    // The remaining zero fields are ignored by this query's consumer.
    unsafe { read_fields(stream, buffer, index, begin, end - begin) }
}

/// X indexes the work for one environment. Y and Z cover all local rows
/// even beyond the CUDA limit of 65,535 blocks on either minor axis.
pub(super) fn rows(n: usize, width: usize, block: u32) -> LaunchConfig {
    let mut launch = grid(width, block);
    launch.grid_dim.1 = n.clamp(1, 65535) as u32;
    launch.grid_dim.2 = n.max(1).div_ceil(65535) as u32;
    launch
}
