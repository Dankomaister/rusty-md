//! Capture integration and sample operations at a fixed observation level.
//! Graph parameters are values or persistent table addresses. Samples may
//! clear device buffers on the same stream. No graph allocates, copies
//! from or to the host, or invokes a host callback.
use super::{CudaStream, IntoResult, Result, sys};
use std::sync::Arc;

pub(in crate::cuda) struct Replay {
    stream: Arc<CudaStream>,
    exec: sys::CUgraphExec,
}

// SAFETY: An executable is an opaque CUDA handle. The simulation owns it
// exclusively and binds the retained stream's primary context on use.
unsafe impl Send for Replay {}

/// Ensure a failing launch or Rust unwind never strands the stream in
/// capture mode. This guard only exists while the recording is open.
struct Recording<'a>(&'a CudaStream);
impl Drop for Recording<'_> {
    fn drop(&mut self) {
        // SAFETY: The guard is armed only by a successful begin_capture.
        unsafe {
            if let Ok(graph) = self.0.end_capture() {
                let _ = sys::cuGraphDestroy(graph);
            }
        }
    }
}

impl Replay {
    /// # Safety
    /// Record only device operations on this private stream. The caller must
    /// retain all captured allocations until the last replay completes
    /// and retire the graph before changing any launch argument.
    pub(in crate::cuda) unsafe fn capture(
        stream: &Arc<CudaStream>,
        record: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        stream.context().bind_to_thread()?;
        // RELAXED permits unrelated host threads to operate independent
        // trajectories while recording this private non-blocking stream.
        const RELAXED: sys::CUstreamCaptureMode = 2;
        // SAFETY: The caller owns an idle capture slot and the active context.
        unsafe {
            stream.begin_capture(RELAXED)?;
        }
        let guard = Recording(stream);
        record()?;
        std::mem::forget(guard);
        // SAFETY: This always terminates the matching successful begin.
        let graph = unsafe { stream.end_capture()? };
        let mut exec = std::ptr::null_mut();
        // SAFETY: The CUDA driver consumes this recorded graph and writes
        // one handle on success. Its source is no longer needed afterwards.
        unsafe {
            let result = sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0).result();
            let _ = sys::cuGraphDestroy(graph);
            result?;
        }
        Ok(Self {
            stream: stream.clone(),
            exec,
        })
    }

    pub(in crate::cuda) fn launch(&self) -> Result<()> {
        self.stream.context().bind_to_thread()?;
        // SAFETY: Only the owning trajectory can launch this executable.
        // Its stream preserves order with edits, setup and readbacks.
        unsafe {
            sys::cuGraphLaunch(self.exec, self.stream.cu_stream()).result()?;
        }
        Ok(())
    }
}

impl Drop for Replay {
    fn drop(&mut self) {
        let _ = self.stream.context().bind_to_thread();
        // SAFETY: We own this instantiated executable and never submit it
        // after destruction. CUDA orders reclamation after earlier launches.
        unsafe {
            let _ = sys::cuGraphExecDestroy(self.exec);
        }
    }
}
