//! Compact an isolated selection without counting it on the host. A
//! subset cannot introduce any new neighbors at the current coordinates.
//! Keep the parent list's order and image shifts, and use the normal
//! strict distance tests and many-body sweeps on the resulting rows.
use super::{force, query, storage::*};
use crate::geometry::dot;
use cuda_device::warp;

// Keep isolated numerical errors distinct from query and history codes.
pub(super) const ERROR_BASE: u32 = 1 << 16;
pub(super) const CAPACITY: u32 = 1 << 15;

/// One warp assigns monotonically increasing compact indices. The two
/// maps are disjoint primary-stream scratch, never observed by the parent
/// between this launch and the filtering pass.
pub(super) fn select(source: &View, output: Array<View>, mask: Array<u8>, t: u64, guard: u32) {
    let mut trial = output.get(0);
    let mut n = 0;
    let lane = warp::lane_id() as usize;
    if !source.failed() && (t == 0 || query::table(t).active(guard)) {
        let mut start = 0;
        while start < source.n {
            let i = start + lane;
            let keep = i < source.n && mask.get(i) != 0;
            let bits = warp::ballot_sync(u32::MAX, keep);
            if keep {
                let j = n + (bits & warp::lanemask_lt()).count_ones() as usize;
                let atom = source.atom.get(i);
                let velocity = source.v.get(i);
                trial.atom.set(j, atom);
                trial.p.set(j, source.p.get(i));
                trial.v.set(j, velocity);
                trial.kinetic.set(j, atom.mass * dot(velocity, velocity));
                trial.order.set(j, i);
                source.order.set(i, j);
            } else if i < source.n {
                source.order.set(i, usize::MAX);
            }
            n += bits.count_ones() as usize;
            start += 32;
        }
    }
    // Complete all reads of the previous view before it is republished.
    warp::sync_mask(u32::MAX);
    if lane == 0 {
        trial.n = n;
        trial.end = n;
        trial.cell.set(0, source.cell.get(0));
        trial.bath.set(0, source.bath.get(0));
        let mut status = source.status.get(0);
        // An empty or guarded-out selection has no force evaluation.
        // Leave the caller to distinguish a valid skip from an empty read.
        status.required = u32::from(n == 0);
        trial.status.set(0, status);
        trial.flags.set(ERROR, 0);
        trial.flags.set(REQUIRED, 0);
        trial.flags.set(REBUILD, 1);
        if trial.model.family == 2 {
            super::nep::clear_reservation(&trial);
        }
        output.set(0, trial);
    }
}

pub(super) fn filter(source: &View, trial: &View) {
    let i = force::index() / 32;
    if i >= trial.n {
        return;
    }
    let old = trial.order.get(i);
    let rank = owner(source, old);
    let row = rank.edge.offset((old - rank.begin) * rank.stride);
    let degree = source.degree.get(old) as usize;
    let lane = warp::lane_id() as usize;
    let mut start = 0;
    let mut count = 0;
    while start < degree {
        let k = start + lane;
        let mut pair = 0;
        let mut target = usize::MAX;
        let mut shift = [0.; 3];
        if k < degree {
            let edge = row.get(k);
            target = source.order.get(edge.j());
            // Compaction changes the target index but preserves both species.
            pair = edge.pair;
            shift = edge.shift;
        }
        let keep = target != usize::MAX;
        let bits = warp::ballot_sync(u32::MAX, keep);
        if keep {
            let pos = count + (bits & warp::lanemask_lt()).count_ones() as usize;
            force::append(trial, i, target, pair, shift, pos);
        }
        count += bits.count_ones() as usize;
        start += 32;
    }
    if lane == 0 {
        force::complete(trial, i, count);
    }
}

pub(super) fn error(v: &View) -> u32 {
    if v.n == 0 {
        return 0;
    }
    let s = v.status.get(0);
    if s.required != 0 {
        ERROR_BASE + CAPACITY
    } else if s.error != 0 {
        ERROR_BASE + s.error
    } else {
        0
    }
}
