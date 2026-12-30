//! Project three coordinates concurrently. Each lane group keeps
//! positive, negative and parallel constraints in masks and distributes
//! the Cartesian product of opposite signs across all its lanes.
use super::*;
use clipping::{Row, Slab};

#[derive(Clone, Copy)]
struct Pairs {
    parallel: u32,
    positive: u32,
    negative: u32,
}

impl Pairs {
    // All lanes in the group submit their signs. Up to 32 rows fit in
    // each mask, including all intermediate rows of a small projection.
    fn signs(start: u32, n: usize, mut sign: impl FnMut(usize) -> i32) -> Self {
        let mask = ((1 << WIDTH) - 1) << start;
        let rank = thread::threadIdx_x() - start;
        let (mut positive, mut negative) = (0, 0);
        let mut i = 0;
        while i < n {
            let at = i + rank as usize;
            let x = if at < n { sign(at) } else { 0 };
            let vote = |included| (warp::ballot_sync(mask, included) & mask) >> start;
            positive |= vote(x > 0) << i;
            negative |= vote(x < 0) << i;
            i += WIDTH as usize;
        }
        let parallel = !(positive | negative) & ((1u64 << n) - 1) as u32;
        Self {
            parallel,
            positive,
            negative,
        }
    }

    fn count(self) -> u32 {
        self.parallel.count_ones() + self.positive.count_ones() * self.negative.count_ones()
    }

    fn pair(self, rank: u32) -> (usize, usize) {
        let nth = |mut mask: u32, index| {
            for _ in 0..index {
                mask &= mask - 1;
            }
            mask.trailing_zeros() as usize
        };
        let single = self.parallel.count_ones();
        if rank < single {
            let i = nth(self.parallel, rank);
            return (i, i);
        }
        let r = rank - single;
        let m = self.negative.count_ones();
        (nth(self.positive, r / m), nth(self.negative, r % m))
    }
}

// Iterate sign masks in blocks. Each Cartesian product of a positive
// block and a negative block is assigned once. Diagonal blocks also
// emit their parallel constraints. All lanes in this group encounter
// the same votes and see the same exact number of output rows.
fn visit(
    n: usize,
    capacity: usize,
    sign: impl Fn(usize) -> i32,
    mut emit: impl FnMut(usize, usize, usize),
) -> Option<usize> {
    let lane = thread::threadIdx_x();
    let local = lane % WIDTH;
    let group = |base: usize| {
        let size = (n - base).min(u32::BITS as usize);
        Pairs::signs(lane - local, size, |i| sign(base + i))
    };
    let mut total = 0;
    let mut left = 0;
    while left < n {
        let first = group(left);
        let mut right = if first.positive == 0 { left } else { 0 };
        while right < n {
            let block = if left == right {
                first
            } else {
                Pairs {
                    parallel: 0,
                    positive: first.positive,
                    negative: group(right).negative,
                }
            };
            let count = block.count();
            let next = total + count as usize;
            if next > capacity {
                return None;
            }
            let mut r = local;
            while r < count {
                let (i, j) = block.pair(r);
                emit(total + r as usize, left + i, right + j);
                r += WIDTH;
            }
            total = next;
            if first.positive == 0 {
                break;
            }
            right += u32::BITS as usize;
        }
        left += u32::BITS as usize;
    }
    Some(total)
}

// Rows for different coordinates occupy disjoint ranges. The projection
// barriers in the caller protect both the input and reuse of the scratch.
pub(super) fn project(h: &[Plane], mut rows: Array<Row>, capacity: usize) -> Option<[f64; 2]> {
    let lane = thread::threadIdx_x();
    let local = lane % WIDTH;
    let mask = ((1 << WIDTH) - 1) << (lane - local);
    let k = (lane / WIDTH) as usize;
    let count = visit(
        h.len(),
        capacity,
        |i| {
            let x = h[i].n[(k + 1) % 3];
            i32::from(x > 0.) - i32::from(x < 0.)
        },
        |r, i, j| rows.set(r, clipping::reduce(h, k, i, j)),
    )?;
    warp::sync_mask(mask);
    for pass in 0..2 {
        let retry = pass != 0;
        let mut s = Slab::FULL;
        let reduced = visit(
            count,
            clipping::capacity(count),
            |i| rows.get(i).sign as i32,
            |_, i, j| {
                if !s.constrain(h, k, rows.get(i), rows.get(j), retry) {
                    s.lo = f64::INFINITY;
                    s.hi = f64::NEG_INFINITY;
                }
            },
        );
        if reduced.is_none() {
            // The common work limit can follow an earlier contradiction.
            // Recreate scalar row order on this device to decide which wins.
            warp::sync_mask(mask);
            if local != 0 {
                return Some([f64::NEG_INFINITY, f64::INFINITY]);
            }
            // SAFETY: Other lanes have finished all accesses to this
            // axis's initialized allocation of capacity rows.
            return clipping::axis(h, unsafe { rows.slice_mut(capacity) }, k);
        }
        let mut offset = WIDTH / 2;
        while offset > 0 {
            let other = |x| warp::shuffle_f64_sync(mask, x, lane ^ offset);
            s.lo = s.lo.max(other(s.lo));
            s.hi = s.hi.min(other(s.hi));
            s.certified = s.certified.min(other(s.certified));
            offset /= 2;
        }
        if let Some(bounds) = s.result(retry) {
            return Some(bounds);
        }
    }
    None
}
