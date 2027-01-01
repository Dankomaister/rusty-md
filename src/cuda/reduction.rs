//! Force maxima and eight independent accumulation chains per additive observable.
//! Preserve the per-chain order and the final left-to-right sum used by
//! group feedback and transport observables, even for sparse selections.
use super::storage::{Array, View};
use cuda_device::{SharedArray, thread, warp};

pub(super) const LANES: usize = 8;
pub(super) const MASK: u32 = (1 << LANES) - 1;

/// Every lane participates, including on an empty selection.
pub(super) const PEAK_THREADS: u32 = 64;

#[inline(always)]
fn warp_max(mut x: f64) -> f64 {
    for d in [16, 8, 4, 2, 1] {
        let y = warp::shuffle_down_f64_sync(u32::MAX, x, d);
        x = x.max(y);
    }
    x
}

#[inline(always)]
fn block_max(x: f64) -> f64 {
    let y = warp_max(x);
    const WARPS: usize = PEAK_THREADS as usize / 32;
    static mut TOP: SharedArray<f64, WARPS> = SharedArray::UNINIT;
    // SAFETY: Each warp writes one distinct slot. The block barrier
    // precedes all reads and the retry barrier precedes any reuse.
    let top = Array::<f64>::at(unsafe { SharedArray::as_raw_mut_ptr(&raw mut TOP) } as u64);
    let t = thread::threadIdx_x() as usize;
    let lane = t % 32;
    if lane == 0 {
        top.set(t / 32, y);
    }
    thread::sync_threads();
    // All warps reduce the same partials so every lane takes the
    // same retry path, even if only one row overflowed.
    let x = if lane < WARPS { top.get(lane) } else { 0. };
    let high = warp_max(x);
    warp::shuffle_f64_sync(u32::MAX, high, 0)
}

#[inline(always)]
pub(super) fn max_force(v: &View, selected: impl Fn(usize) -> bool) -> f64 {
    let t = thread::threadIdx_x() as usize;
    let peak = |scale: bool| {
        let mut i = t;
        let mut high = 0_f64;
        while i < v.n {
            if selected(i) {
                let f = v.f.get(i);
                let x = if scale {
                    crate::geometry::force_norm(f)
                } else {
                    crate::geometry::dot(f, f)
                };
                high = high.max(x);
            }
            i += PEAK_THREADS as usize;
        }
        block_max(high)
    };
    let m = peak(false);
    // A normal maximum dominates any underflowed square. Otherwise
    // use the scaled norm independently for each selected vector.
    if m.is_normal() {
        return m.sqrt();
    }
    thread::sync_threads();
    peak(true)
}

#[inline(always)]
pub(super) fn sum(partial: f64) -> f64 {
    sum_from(MASK, partial, 0)
}

#[inline(always)]
pub(super) fn sum_from(mask: u32, partial: f64, first: usize) -> f64 {
    let mut total = 0.;
    for lane in 0..LANES as u32 {
        total += warp::shuffle_f64_sync(mask, partial, first as u32 + lane);
    }
    total
}

#[inline(always)]
pub(super) fn count(n: usize) -> usize {
    count_active::<MASK>(n)
}

#[inline(always)]
pub(super) fn count_warp(n: usize) -> usize {
    count_active::<{ u32::MAX }>(n)
}

#[inline(always)]
fn count_active<const ACTIVE: u32>(n: usize) -> usize {
    // All supported trajectories fit the packed neighbor index.
    let mut total = n as u32;
    if ACTIVE == u32::MAX {
        total += warp::shuffle_xor_sync(ACTIVE, total, 16);
        total += warp::shuffle_xor_sync(ACTIVE, total, 8);
    }
    for delta in [4, 2, 1] {
        total += warp::shuffle_xor_sync(ACTIVE, total, delta);
    }
    total as usize
}
