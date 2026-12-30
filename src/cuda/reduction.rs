//! Eight independent accumulation chains per observable.
//! Preserve the per-chain order and the final left-to-right sum used by
//! group feedback and transport observables, even for sparse selections.
use cuda_device::warp;

pub(super) const LANES: usize = 8;
pub(super) const MASK: u32 = (1 << LANES) - 1;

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
