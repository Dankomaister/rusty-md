//! Compact into disjoint trial buffers. The order and ID cursor belong to
//! the proposal until the host commits by exchanging the two views.
use super::{dynamics::fresh, force::index, geometry::*, storage::*};
use crate::{MASS_VELOCITY_TO_EV, geometry::dot, positive};

pub(super) const INSERT: u32 = 1;
pub(super) const DELETE: u32 = 2;
pub(super) const REMOVE: u32 = 3;
pub(super) const ISOLATE: u32 = 4;

/// Only the compacted size and the affected identity are host control
/// values. Never download the keep mask, survivor indices or allocator.
pub(super) fn plan(v: &View, op: u32, mask: Array<u8>) {
    let mut tx = Change {
        cursor: v.next_id.get(1),
        cutoff: v.model.cutoff,
        ..Change::default()
    };
    if op == INSERT {
        (tx.id, tx.cursor) = fresh(v, tx.cursor);
        tx.n = v.n as u32 + 1;
        if tx.id == 0 {
            tx.error = 1;
        }
    } else {
        let id = v.input.get(0).id;
        let mut found = false;
        for i in 0..v.n {
            let atom = v.atom.get(i);
            let discard = if op == DELETE {
                atom.id == id
            } else {
                (mask.get(i) != 0) == (op == REMOVE)
            };
            if discard {
                if !found {
                    tx.id = atom.id;
                }
                found = true;
            } else {
                v.order.set(tx.n as usize, i);
                if op != ISOLATE {
                    tx.cutoff = super::nep::include(v, tx.cutoff, atom.species);
                }
                tx.n += 1;
            }
        }
        if op == DELETE && !found {
            tx.id = id;
            tx.error = 2;
        }
    }
    v.change.set(0, tx);
}

pub(super) fn copy(v: &View, source: &View, op: u32) {
    let i = index();
    if i >= v.n {
        return;
    }
    let tx = source.change.get(0);
    if i == 0 {
        let cell = source.cell.get(0);
        if op == INSERT {
            let cutoff = super::nep::include(v, cell.cutoff, source.input.get(0).species);
            configure_search(v, cell, cutoff);
        } else if tx.cutoff < cell.cutoff {
            // The last site setting the old maximum left. Recompute
            // diagonal eligibility before testing the smaller radius.
            let mut next = lattice(cell.h);
            next.shifts = cell.shifts;
            configure_search(v, next, tx.cutoff);
        } else {
            v.cell.set(0, cell);
        }
        v.cell.set(1, source.cell.get(1));
        v.next_id.set(0, source.next_id.get(0));
        v.next_id.set(1, tx.cursor);
        v.status.set(0, source.status.get(0));
        let mut counts = source.counters.get(0);
        counts.edits += u64::from(op != ISOLATE);
        v.counters.set(0, counts);
        v.bath.set(0, source.bath.get(0));
        v.chain.set(0, source.chain.get(0));
        v.svr.set(0, source.svr.get(0));
        v.flags.set(REBUILD, 1);
    }
    let (a, p, velocity) = if i == source.n && op == INSERT {
        let input = source.input.get(0);
        let kick = (0.5 * v.dt / MASS_VELOCITY_TO_EV) / input.mass;
        if !positive(kick) || !positive(input.mass) {
            v.fail(BAD_KICK);
        }
        let frac = fractional(&source.cell.get(0), input.p);
        if !finite(frac) || maxabs(frac) > 4.5e15 {
            v.fail(BAD_IMAGE);
        }
        if !finite(input.v) {
            v.fail(BAD_KINETIC);
        }
        (
            Atom {
                mass: input.mass,
                kick,
                id: tx.id,
                species: input.species,
            },
            input.p,
            input.v,
        )
    } else {
        let j = if op == INSERT { i } else { source.order.get(i) };
        (source.atom.get(j), source.p.get(j), source.v.get(j))
    };
    v.atom.set(i, a);
    v.p.set(i, p);
    v.v.set(i, velocity);
    v.kinetic.set(i, a.mass * dot(velocity, velocity));
}
