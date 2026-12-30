//! Fourier–Motzkin projection of bounded Boolean sets, for example four
//! oblique planes forming a tetrahedron. Projection is only a conservative
//! source of candidates. The original predicates accept or reject a point.
mod rows;
use super::*;
use crate::exact::clipping::{self, Plane};

pub(in crate::cuda) const PIECE_LIMIT: u32 = 143;
pub(in crate::cuda) const PLANE_LIMIT: u32 = 144;
const MAX_PIECES: usize = 4096;

#[derive(Clone, Copy, DeviceCopy)]
#[repr(C)]
pub(in crate::cuda) struct Job {
    node: usize,
    piece: usize,
    outside: usize,
}

// Compute the number of hulls for both the positive and the negative set.
// The count for a finite node collapses to one enclosing Cartesian box.
pub(super) fn counts(t: &Table, op: Spec, finite: bool) -> [usize; 2] {
    if op.code < UNION || op.code == PERIODIC {
        return [1, 1];
    }
    let a = t.shapes.get(op.a).pieces;
    if op.code == COMPLEMENT {
        return [a[1], a[0]];
    }
    let b = t.shapes.get(op.b).pieces;
    std::array::from_fn(|i| {
        if i == 0 && finite {
            return 1;
        }
        let j = i ^ usize::from(op.code == DIFFERENCE);
        let n = if (op.code == UNION) ^ (i != 0) {
            a[i] + b[j]
        } else {
            a[i] * b[j]
        };
        n.min(MAX_PIECES + 1)
    })
}

// Distribute intersection over union using mixed-radix piece indices.
// At most one deferred right child per binary node. Each terminal node
// contributes at most six half-spaces. Both bounds are allocated at setup.
fn hull(t: &Table, root: usize, piece: usize) -> usize {
    let mut count = 0;
    let mut depth = 1;
    t.jobs.set(
        0,
        Job {
            node: root,
            outside: 0,
            piece,
        },
    );
    while depth > 0 {
        depth -= 1;
        let Job {
            node,
            outside,
            piece,
        } = t.jobs.get(depth);
        let s = t.shapes.get(node);
        let op = t.specs.get(node);
        if outside == 0 && s.bounded() {
            for k in 0..3 {
                let mut n = [0.; 3];
                n[k] = 1.;
                t.planes.set(count, Plane::new(n, s.hi));
                n[k] = -1.;
                t.planes.set(count + 1, Plane::new(n, s.lo));
                count += 2;
            }
        } else if op.code == PLANE {
            let n = mul(s.xyz(3), if outside == 0 { -1. } else { 1. });
            t.planes.set(count, Plane::new(n, s.xyz(0)));
            count += 1;
        } else if op.code == COMPLEMENT {
            t.jobs.set(
                depth,
                Job {
                    node: op.a,
                    outside: outside ^ 1,
                    piece,
                },
            );
            depth += 1;
        } else if (UNION..=DIFFERENCE).contains(&op.code) {
            let inv = outside ^ usize::from(op.code == DIFFERENCE);
            if (op.code == UNION) ^ (outside != 0) {
                let left = t.shapes.get(op.a).pieces[outside];
                t.jobs.set(
                    depth,
                    if piece < left {
                        Job {
                            node: op.a,
                            outside,
                            piece,
                        }
                    } else {
                        Job {
                            node: op.b,
                            outside: inv,
                            piece: piece - left,
                        }
                    },
                );
                depth += 1;
            } else {
                let n = t.shapes.get(op.b).pieces[inv];
                t.jobs.set(
                    depth,
                    Job {
                        node: op.b,
                        outside: inv,
                        piece: piece % n,
                    },
                );
                t.jobs.set(
                    depth + 1,
                    Job {
                        node: op.a,
                        outside,
                        piece: piece / n,
                    },
                );
                depth += 2;
            }
        }
    }
    count
}

pub(in crate::cuda) fn project(t: &Table, root: usize) {
    let mut s = t.shapes.get(root);
    let code = t.specs.get(root).code;
    if s.bounded() || code < UNION || code == PERIODIC {
        return;
    }
    let lane = thread::threadIdx_x() as usize;
    if s.pieces[0] > MAX_PIECES {
        if lane == 0 {
            t.fail(PIECE_LIMIT);
        }
        return;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for i in 0..s.pieces[0] {
        let n = if lane == 0 { hull(t, root, i) } else { 0 };
        warp::sync_mask(SETUP);
        let n = warp::shuffle_u64_sync(SETUP, n as u64, 0) as usize;
        let width = clipping::capacity(n);
        let scratch = t.reduced.offset((lane / WIDTH as usize) * width);
        // SAFETY: hull_capacity bounds all pieces, including six faces
        // for each collapsed subtree. Each axis has a disjoint row span.
        // All lanes share these initialized planes until the next barrier.
        let planes = unsafe { t.planes.slice(n) };
        let result = rows::project(planes, scratch, width);
        let failed = warp::ballot_sync(SETUP, result.is_none()) & LEADERS;
        let [a, b] = result.unwrap_or([f64::INFINITY, f64::NEG_INFINITY]);
        let empty = warp::ballot_sync(SETUP, a > b) & LEADERS;
        warp::sync_mask(SETUP);
        // Match the axis order of scalar early exits.
        if failed != 0 && failed.trailing_zeros() <= empty.trailing_zeros() {
            if lane == 0 {
                t.fail(PLANE_LIMIT);
            }
            return;
        }
        if empty == 0 {
            lo = lo.min(a);
            hi = hi.max(b);
        }
    }
    for k in 0..3 {
        s.lo[k] = warp::shuffle_f64_sync(SETUP, lo, k as u32 * WIDTH);
        s.hi[k] = warp::shuffle_f64_sync(SETUP, hi, k as u32 * WIDTH);
    }
    if lane == 0 {
        t.shapes.set(root, s);
    }
    warp::sync_mask(SETUP);
}
