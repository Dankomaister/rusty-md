//! A periodic broad phase for single-image diagonal cells. One bit per
//! particle in each of 32 overlapping slabs along each axis. Intersect
//! three masks before loading coordinates. A warp skips up to 1,024
//! distant particles at a time, retaining the original neighbor order.
use super::{Array, Cell, REBUILD, View, index, warp};
use cuda_device::{SharedArray, thread};

/// When the list can be reused, wait for a full warp of mask words
/// to amortize the extra launch on steps without a rebuild. Without
/// a skin the masks pay off earlier, especially for the pair laws.
pub(crate) fn useful(n: usize, skin: f64, nep: bool) -> bool {
    let words = if skin != 0. {
        32
    } else if nep {
        24
    } else {
        12
    };
    n >= words * 32
}

/// The indexed candidate kernel owns one shared tile per warp.
pub(crate) const THREADS: usize = 32;
const TILE: usize = 512;

pub(crate) fn masks(n: usize) -> usize {
    3 * 32 * n.div_ceil(32)
}

pub(crate) fn size(n: usize) -> usize {
    masks(n) + 3 * n
}

const ALL: u32 = 32;

#[inline(always)]
fn interval(x: f64, radius: f64) -> (u32, u32, u32) {
    if x.abs() > 4096. {
        return (ALL, 0, 31);
    }
    // Keep the particle's position within its slab. Only center slabs
    // touched by the closed, padded interval can own a neighbor. Take
    // the difference before wrapping so a half-period admits all bits.
    let position = (x - x.floor()) * 32.;
    let pad = radius * 32. + 1e-9;
    let first = (position - pad).floor() as i32;
    let last = (position + pad).floor() as i32;
    // Rounding just below the seam can produce 32, equivalent to 0.
    (position as u32 & 31, first as u32, (last - first) as u32)
}

/// One warp per axis and block of 32 atoms. The primary constructs the
/// masks for all ranks before recording the fork event. No clear pass.
pub(crate) fn build(v: &View) {
    if v.failed() || v.root.get(REBUILD) == 0 {
        return;
    }
    let c = v.cell.get(0);
    if c.single == 0 {
        return;
    }
    fill(v, &c, c.cutoff + v.skin);
}

/// Scratch lasts until the candidate readers finish. An RDF sample
/// can reuse it because a rebuild always fills it before the next fork.
#[inline(always)]
pub(in crate::cuda) fn fill(v: &View, c: &Cell, cutoff: f64) {
    let words = v.n.div_ceil(32);
    let tile = index() / 32;
    let axis = tile / words;
    if axis >= 3 {
        return;
    }
    let word = tile % words;
    let lane = warp::lane_id();
    let period = c.h[axis][axis];
    // For admitted coordinates the error in the difference of two
    // reduced coordinates is below 4 * 4097 * eps periods, including
    // the subtractions. In slab units that is below 1.2e-10. Round the
    // inclusive search radius out too. Wider translations admit all bits.
    let radius = cutoff / period.abs();
    let j = word * 32 + lane as usize;
    let x = if j < v.n {
        v.p.get(j)[axis] / period
    } else {
        0.
    };
    let (key, first, width) = interval(x, radius);
    if j < v.n {
        // Every lane of the row warp will need the center's slab.
        // Keep the index next to the masks until the next rebuild.
        v.slabs.set(masks(v.n) + axis * v.n + j, key);
    }
    let mut result = 0;
    for center in 0..32_u32 {
        let inside = (center.wrapping_sub(first) & 31) <= width;
        let mask = warp::ballot_sync(u32::MAX, inside && j < v.n);
        if center == lane {
            result = mask;
        }
    }
    v.slabs
        .set((axis * 32 + lane as usize) * words + word, result);
}

/// Full warps visit nonempty words in increasing order. In the unindexed
/// variant the compiler keeps only the original consecutive word counter.
pub(in crate::cuda) struct Candidates<const INDEXED: bool> {
    masks: Array<u32>,
    keys: [u32; 3],
    words: usize,
    first: usize,
    live: u32,
    bits: u32,
    cursor: u32,
    count: u32,
}

impl<const INDEXED: bool> Candidates<INDEXED> {
    #[inline(always)]
    pub fn new(v: &View, i: usize) -> Self {
        Self {
            masks: v.slabs,
            keys: if INDEXED {
                std::array::from_fn(|k| v.slabs.get(masks(v.n) + k * v.n + i))
            } else {
                [ALL; 3]
            },
            words: v.n.div_ceil(32),
            first: 0,
            live: 0,
            bits: 0,
            cursor: 0,
            count: 0,
        }
    }

    /// Dense words already make good use of a warp. With three or more
    /// sparse words, combine them into ordered packets of 32 particles.
    /// A prefix sum gives each lane a disjoint span in word order.
    #[inline(always)]
    fn pack(&mut self, local: Array<u32>, lane: usize) {
        let words = self.live.count_ones();
        if words < 3 {
            return;
        }
        let mut bits = self.bits;
        let mut end = bits.count_ones();
        for delta in [1, 2, 4, 8, 16] {
            let other = warp::shuffle_up_sync(u32::MAX, end, delta);
            if lane >= delta as usize {
                end += other;
            }
        }
        let count = warp::shuffle_sync(u32::MAX, end, 31);
        if count > TILE as u32 || count > 20 * words {
            return;
        }
        // Every lane takes the same branch. Finish reads of the prior
        // tile before overwriting it, then publish all new offsets.
        let mut pos = end - bits.count_ones();
        warp::sync_mask(u32::MAX);
        while bits != 0 {
            local.set(pos as usize, (lane * 32) as u32 + bits.trailing_zeros());
            bits &= bits - 1;
            pos += 1;
        }
        warp::sync_mask(u32::MAX);
        self.live = 0;
        self.cursor = 0;
        self.count = count;
    }

    #[inline(always)]
    pub fn next(&mut self, lane: usize) -> Option<(usize, bool)> {
        if !INDEXED {
            if self.first >= self.words {
                return None;
            }
            self.first += 1;
            return Some(((self.first - 1) * 32 + lane, true));
        }
        static mut PICKS: SharedArray<u32, { TILE * (THREADS / 32) }> = SharedArray::UNINIT;
        // SAFETY: Indexed force and histogram blocks launch THREADS
        // threads. Each warp has a disjoint tile, written and read
        // in the order above.
        let local = Array::<u32>::at(unsafe { SharedArray::as_raw_mut_ptr(&raw mut PICKS) } as u64)
            .offset(thread::threadIdx_x() as usize / 32 * TILE);
        while self.live == 0 && self.cursor >= self.count {
            if self.first >= self.words {
                return None;
            }
            let word = self.first + lane;
            self.bits = 0;
            if word < self.words {
                self.bits = u32::MAX;
                for k in 0..3 {
                    if self.keys[k] != ALL {
                        let row = k * 32 + self.keys[k] as usize;
                        self.bits &= self.masks.get(row * self.words + word);
                    }
                }
            }
            self.live = warp::ballot_sync(u32::MAX, self.bits != 0);
            self.first += 32;
            self.pack(local, lane);
        }
        if self.cursor < self.count {
            let offset = self.cursor + lane as u32;
            self.cursor += 32;
            if offset < self.count {
                let j = (self.first - 32) * 32 + local.get(offset as usize) as usize;
                return Some((j, true));
            }
            return Some((0, false));
        }
        let from = self.live.trailing_zeros();
        self.live &= self.live - 1;
        let bits = warp::shuffle_sync(u32::MAX, self.bits, from);
        let j = (self.first - 32 + from as usize) * 32 + lane;
        Some((j, (bits & (1 << lane)) != 0))
    }
}

#[test]
fn closed_intervals_wrap_and_can_exclude_part_of_the_old_halo() {
    let admits = |x, center, radius| {
        let (_, first, width) = interval(x, radius);
        let (key, _, _) = interval(center, radius);
        key == ALL || (key.wrapping_sub(first) & 31) <= width
    };
    // Both endpoints can lie on slab boundaries, including the seam.
    for i in 0..32 {
        let a = i as f64 / 32.;
        for x in [a.next_down(), a, a.next_up()] {
            for dx in [-0.5, -0.125, -0.007, 0.007, 0.125, 0.5] {
                for shift in [-4096., -1., 0., 4095., 4097.] {
                    let y = x + dx + shift;
                    assert!(admits(x, y, dx.abs()));
                    assert!(admits(y, x, dx.abs()));
                }
            }
        }
    }
    // An interval wholly inside one slab needs neither adjacent slab.
    assert!(!admits(0.5 / 32., -0.5 / 32., 0.01));
    assert!(!admits(0.5 / 32., 1.5 / 32., 0.01));
}
