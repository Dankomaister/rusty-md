//! Single-origin correlation histories, stress integration and RDF shell
//! membership. The state record and averaged outputs remain on the device.
use super::reduction::{LANES, count_warp, sum_from};
use super::{force::index, geometry::*, storage::*};
use crate::{
    KB, MASS_VELOCITY_TO_EV, Vec3, exact,
    geometry::{add, dot, mul, sub},
    positive,
};
use cuda_core::DeviceCopy;
use cuda_device::warp;

pub(super) const RDF: u32 = 1;
pub(super) const MSD: u32 = 2;
pub(super) const DIFFUSION: u32 = 3;
pub(super) const VISCOSITY: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Origin {
    id: i64,
    position: Vec3,
    present: u64,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Record {
    // All requested metadata and a scalar result form one prefix.
    // The correlation state after it never leaves the device.
    pub samples: u64,
    pub time: f64,
    pub lag: f64,
    pub atoms: usize,
    pub error: u32,
    pub exact: u32,
    pub value: f64,
    pub scalar: super::query::Scalar,
    pub start: f64,
    origin_count: usize,
    initial: Vec3,
    previous: Vec3,
    edits: u64,
    listed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct Meter {
    pub kind: u32,
    pub bins: usize,
    pub param: f64,
    pub record: Array<Record>,
    pub error: Array<u32>,
    pub values: Array<f64>,
    pub origins: Array<Origin>,
    pub counts: Array<u64>,
}

pub(super) fn meter(address: u64) -> &'static Meter {
    // SAFETY: Each private entry point receives a validated device record
    // owned by an accumulator for the whole duration of stream execution.
    unsafe { &*(address as *const Meter) }
}

const MASK: u32 = u32::MAX;
const WARP: usize = 32;

/// Fetch one coalesced warp of inputs, then advance the same eight
/// accumulation chains as the host in their original order. Lanes
/// in each quarter warp carry the same eight running sums.
#[inline(always)]
fn append(total: &mut f64, term: f64) {
    let source = warp::lane_id() % LANES as u32;
    for offset in [0, 8, 16, 24] {
        *total += warp::shuffle_f64_sync(MASK, term, source + offset);
    }
}

fn shear(v: &View) -> Vec3 {
    let w = v.obs.get(0).virial;
    // One quarter warp for each independent shear component. Share
    // loads of the same eight rows and delay shuffles until the end.
    let lane = warp::lane_id() as usize;
    let component = lane / LANES;
    let mut kinetic = 0.;
    let mut i = lane % LANES;
    while i < v.n && component < 3 {
        let u = v.v.get(i);
        let m = v.atom.get(i).mass;
        let a = if component == 2 { u[1] } else { u[0] };
        let b = if component == 0 { u[1] } else { u[2] };
        kinetic += a * b * m;
        i += LANES;
    }
    std::array::from_fn(|k| {
        let (a, b) = [(0, 1), (0, 2), (1, 2)][k];
        0.5 * (w[a][b] + w[b][a]) + MASS_VELOCITY_TO_EV * sum_from(MASK, kinetic, k * LANES)
    })
}

fn member(mask: u64, i: usize) -> bool {
    mask == 0 || Array::<u8>::at(mask).get(i) != 0
}

fn init_origin(v: &View, m: &Meter, mask: u64) {
    let mut i = warp::lane_id() as usize;
    while i < v.n {
        m.origins.set(
            i,
            Origin {
                id: v.atom.get(i).id,
                position: v.p.get(i),
                present: member(mask, i) as u64,
            },
        );
        i += WARP;
    }
}

/// Deletion is a stable compaction and insertion always appends a fresh
/// identity. On an edit boundary a single in-place merge therefore suffices,
/// even with signed, unordered IDs. Retain all surviving rows regardless of
/// current membership so leaving and re-entering the group preserves lag.
fn align(v: &View, m: &Meter, old: usize) {
    let mut cursor = 0;
    for i in 0..v.n {
        let id = v.atom.get(i).id;
        let mut origin = Origin {
            id,
            ..Origin::default()
        };
        while cursor < old {
            let item = m.origins.get(cursor);
            cursor += 1;
            if item.id == id {
                origin = item;
                break;
            }
        }
        m.origins.set(i, origin);
    }
}

fn displacement(v: &View, m: &Meter, mask: u64) -> (usize, f64) {
    let mut n = 0;
    let mut value = 0.;
    let mut base = 0;
    while base < v.n {
        let i = base + warp::lane_id() as usize;
        let mut term = 0.;
        if i < v.n {
            let entry = m.origins.get(i);
            if entry.present != 0 && member(mask, i) {
                let d = sub(v.p.get(i), entry.position);
                n += 1;
                term = dot(d, d);
            }
        }
        append(&mut value, term);
        base += WARP;
    }
    (count_warp(n), sum_from(MASK, value, 0))
}

pub(super) fn measure(v: &View, m: &Meter, mask: u64, selected: u64, edits: u64, init: u32) {
    if v.failed() {
        return;
    }
    let lane = warp::lane_id() as usize;
    if selected != 0 {
        let error = super::isolation::error(view(selected));
        if error != 0 {
            if lane == 0 {
                let mut r = m.record.get(0);
                r.error = error;
                m.record.set(0, r);
                m.error.set(0, error);
            }
            return;
        }
    }
    let mut r = m.record.get(0);
    r.error = 0;
    let now = v.obs.get(0).time;
    if init != 0 {
        r.start = now;
        r.time = now;
        r.edits = edits;
    }
    if now < r.time {
        r.error = 1;
    }
    let mut atoms = if mask == 0 {
        v.n
    } else {
        let mut i = lane;
        let mut n = 0;
        while i < v.n {
            n += usize::from(member(mask, i));
            i += WARP;
        }
        count_warp(n)
    };
    if init == 0 && atoms == 0 {
        r.error = 2;
    }
    let mut value = 0.;
    let c = v.cell.get(0);
    if m.kind == RDF {
        if init != 0 {
            // A buffered row remains complete at the force cutoff throughout
            // its lifetime, including before and after a periodic crossing.
            // Check every species pair once, including future insertions.
            let covers = if v.model.family == 2 {
                let p = super::nep::plan(v);
                (0..p.shape.types * p.shape.types).all(|t| m.param <= p.pair.get(t).radius)
            } else {
                m.param <= v.model.cutoff
            };
            r.listed = covers as u32;
            let width = m.param / m.bins as f64;
            if !positive(width.powi(3)) || !positive(m.param.powi(3)) {
                r.error = 4;
            }
            let mut extent = 1.;
            for row in c.inv {
                extent *= (2. * dot(row, row).sqrt() * m.param + 1.).ceil();
            }
            if extent > 10_000_000. {
                r.error = 5;
            }
        } else if atoms == 1 {
            r.error = 3;
        }
    }
    if r.error == 0 && (m.kind == MSD || m.kind == DIFFUSION) {
        if edits != r.edits {
            if lane == 0 {
                align(v, m, r.origin_count);
            }
            warp::sync_mask(MASK);
            r.edits = edits;
        }
        let (survivors, total) = if init != 0 {
            (0, 0.)
        } else {
            displacement(v, m, mask)
        };
        r.origin_count = v.n;
        if survivors == 0 {
            init_origin(v, m, mask);
            r.start = now;
        } else {
            atoms = survivors;
            value = total / atoms as f64;
            if m.kind == DIFFUSION {
                value = if now == r.start {
                    0.
                } else {
                    value / (6. * (now - r.start))
                };
            }
        }
    } else if r.error == 0 && m.kind == VISCOSITY {
        let mut current = [0.; 3];
        let mut changed = r.edits != edits || r.origin_count != atoms;
        if atoms != 0 {
            let s = if mask == 0 { v } else { view(selected) };
            current = shear(s);
            if !changed && mask != 0 {
                let mut i = lane;
                while i < atoms {
                    changed |= m.origins.get(i).id != s.atom.get(i).id;
                    i += WARP;
                }
                changed = warp::any_sync(MASK, changed);
            }
            if (init != 0 || changed) && mask != 0 {
                init_origin(s, m, 0);
            }
        }
        if init != 0 || changed {
            r.edits = edits;
            r.initial = current;
            r.start = now;
            r.origin_count = atoms;
        } else {
            let scale = 1.602_176_634e-4 / (3. * c.volume * KB * m.param);
            value = m.values.get(0)
                + 0.5 * (now - r.time) * scale * dot(r.initial, add(r.previous, current));
        }
        r.previous = current;
    }
    // All reads of the previous record and value precede the publication.
    warp::sync_mask(MASK);
    if lane != 0 {
        return;
    }
    if !value.is_finite() {
        r.error = 6;
    }
    if r.error == 0 && init == 0 {
        if m.kind != RDF {
            r.value = value;
            m.values.set(0, value);
        }
        r.samples += 1;
        r.atoms = atoms;
        r.time = now;
        r.lag = now - r.start;
    }
    m.error.set(0, r.error);
    m.record.set(0, r);
}

#[inline(always)]
fn add_image<const REPLAY: bool>(
    m: &Meter,
    c: &Cell,
    a: Vec3,
    b: Vec3,
    image: Vec3,
    deferred: bool,
) -> bool {
    let n = maxabs(image);
    let mut k = m.bins;
    let deferred = deferred || (n != 0. && (n > 8. || c.defect > 1e-10));
    let uncertain = if deferred {
        true
    } else {
        let d = if n == 0. {
            sub(b, a)
        } else {
            shifted(c, a, b, image)
        };
        let d2 = dot(d, d);
        let size = if n == 0. {
            m.param
        } else {
            let span = add(
                add(c.h[0].map(f64::abs), c.h[1].map(f64::abs)),
                c.h[2].map(f64::abs),
            );
            maxabs(a).max(maxabs(b)).max(n * maxabs(span)).max(m.param)
        };
        let e = 64. * f64::EPSILON * size;
        if d2 > (m.param + e).powi(2) {
            return false;
        }
        let scale = m.bins as f64 / m.param;
        let scaled = d2.sqrt() * scale;
        let guard = e * scale;
        if scaled > m.bins as f64 + guard {
            return false;
        }
        if !REPLAY {
            k = scaled as u32 as usize;
        }
        !scaled.is_finite() || (scaled - scaled.round()).abs() <= guard
    };
    if uncertain {
        if !REPLAY {
            return true;
        }
        k = exact::shell(a, b, image, &c.h, m.param, m.bins);
    }
    if k < m.bins {
        m.counts.increment(k);
    }
    false
}

pub(super) const RDF_THREADS: usize = 128;

/// One owner per unordered pair, all its images. The first pass resolves
/// ordinary shells without the register or stack footprint of exact
/// arithmetic. A bit per lane identifies work to replay. The second pass
/// counts only ambiguous images and whole deferred pairs. No list can fill.
pub(super) fn histogram<const REPLAY: bool>(v: &View, m: &Meter, mask: u64) {
    if v.failed() {
        return;
    }
    let row = index() / RDF_THREADS;
    if row >= v.n || m.record.get(0).error != 0 || !member(mask, row) {
        return;
    }
    let lane = warp::lane_id() as usize;
    if REPLAY && v.packed.masks().get(index() / 32) & (1 << lane) == 0 {
        return;
    }
    let c = v.cell.get(0);
    let a = v.p.get(row);
    let mut replay = false;
    if m.record.get(0).listed != 0 {
        let rank = owner(v, row);
        let mut k = index() % RDF_THREADS;
        while k < v.degree.get(row) as usize {
            let e = rank.edge.get((row - rank.begin) * rank.stride + k);
            if e.j > row && member(mask, e.j) {
                replay |= add_image::<REPLAY>(m, &c, a, v.p.get(e.j), e.shift, false);
            }
            k += RDF_THREADS;
        }
    } else {
        let mut j = row + 1 + index() % RDF_THREADS;
        let h = [c.h[0][0], c.h[1][1], c.h[2][2]];
        let half = 0.5 * h[0].abs().min(h[1].abs()).min(h[2].abs());
        let limit = m.param * (1. + 4. * f64::EPSILON);
        // As in the diagonal builder, resolve only translations for
        // which rounding cannot affect any admitted image.
        let one = c.single != 0 && limit < half * (1. - 64. * c.defect);
        let outer = h.map(|x| (x.abs() - limit) * (1. - 4. * f64::EPSILON));

        while j < v.n {
            if member(mask, j) {
                let b = v.p.get(j);
                let d = sub(b, a);
                if one {
                    let far = |k: usize| d[k].abs() > limit && d[k].abs() < outer[k];
                    if far(0) || far(1) || far(2) {
                        j += RDF_THREADS;
                        continue;
                    }
                    let mut image = [0.; 3];
                    if maxabs(d) >= half {
                        for i in 0..3 {
                            image[i] = (-d[i] * c.inv[i][i]).round();
                        }
                    }
                    if maxabs(image) <= 8. {
                        replay |= add_image::<REPLAY>(m, &c, a, b, image, false);
                        j += RDF_THREADS;
                        continue;
                    }
                }
                let center = mul(fractional(&c, d), -1.);
                let deferred = distant(&c, center);
                if !REPLAY && deferred {
                    replay = true;
                    j += RDF_THREADS;
                    continue;
                }
                let range = if REPLAY && deferred {
                    images(&c, a, b, m.param)
                } else {
                    slab(&c, d, center, [0.; 3], m.param)
                };
                for x in range.lo[0]..=range.hi[0] {
                    for y in range.lo[1]..=range.hi[1] {
                        for z in range.lo[2]..=range.hi[2] {
                            let shift = add(range.origin, [x as f64, y as f64, z as f64]);
                            replay |= add_image::<REPLAY>(m, &c, a, b, shift, deferred);
                        }
                    }
                }
            }
            j += RDF_THREADS;
        }
    }
    if !REPLAY {
        let lanes = warp::ballot_sync(u32::MAX, replay);
        if lane == 0 {
            v.packed.masks().set(index() / 32, lanes);
        }
    }
}

pub(super) fn average(v: &View, m: &Meter) {
    if v.failed() {
        return;
    }
    let k = index();
    let r = m.record.get(0);
    if k >= m.bins || r.error != 0 {
        return;
    }
    let width = m.param / m.bins as f64;
    let pairs = r.atoms as f64 * (r.atoms - 1) as f64 * 0.5;
    let factor = v.cell.get(0).volume / (pairs * 4. * std::f64::consts::PI / 3. * width.powi(3));
    let i = k as f64;
    let g = m.counts.get(k) as f64 * factor / (3. * i * (i + 1.) + 1.);
    let prev = m.values.get(k);
    let next = prev + (g - prev) / r.samples as f64;
    if !next.is_finite() {
        m.error.raise(0, 6);
        return;
    }
    m.values.set(k, next);
}
