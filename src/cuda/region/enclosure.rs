//! Fourier–Motzkin projection of bounded Boolean sets, for example four
//! oblique planes forming a tetrahedron. Projection is only a conservative
//! source of candidates. The original predicates accept or reject a point.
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
    if s.pieces[0] > MAX_PIECES {
        t.fail(PIECE_LIMIT);
        return;
    }
    s.lo = [f64::INFINITY; 3];
    s.hi = [f64::NEG_INFINITY; 3];
    for i in 0..s.pieces[0] {
        let n = hull(t, root, i);
        let mut scratch = t.reduced;
        // SAFETY: One owner builds the hull and projects it. Each terminal
        // contributes at most six planes. The builder reserves that maximum
        // and a distinct initialized scratch span for its first elimination.
        let result = unsafe {
            clipping::project(t.planes.slice(n), scratch.slice_mut(clipping::capacity(n)))
        };
        let Some(slab) = result else {
            t.fail(PLANE_LIMIT);
            return;
        };
        for (k, axis) in slab.iter().enumerate() {
            s.lo[k] = s.lo[k].min(axis[0]);
            s.hi[k] = s.hi[k].max(axis[1]);
        }
    }
    t.shapes.set(root, s);
}
