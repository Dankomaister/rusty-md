//! An event owns two independent counter streams. Proposals and rejection
//! tests run entirely on the primary GPU, in event order, even during
//! multi-rank MD. The accepted row feeds the ordinary trial transaction.
use super::{geometry::*, query::Table, region::*, storage::*};
use crate::{
    KB, MASS_VELOCITY_TO_EV, Vec3, exact,
    geometry::{add, cross, direction, dot, mul, sub},
    positive,
    random::Stream,
};
use cuda_core::DeviceCopy;
use cuda_device::{SharedArray, thread, warp};
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, Default, DeviceCopy)]
#[repr(C)]
pub(super) struct Event {
    pub seed: u64,
    pub tick: u64,
}

#[derive(Clone, Copy, Default, DeviceCopy)]
#[repr(C)]
pub(super) struct Outcome {
    pub key: Event,
    pub slot: usize,
    pub attempts: usize,
    pub p: Vec3,
    pub v: Vec3,
    pub sphere: Vec3,
    pub radius: f64,
    pub inside: usize,
    pub accepted: usize,
}

#[derive(Clone, Copy, Default, DeviceCopy)]
#[repr(C)]
pub(super) struct Limit {
    pub mask: usize,
    pub min: f64,
    pub register: usize,
}
#[derive(Clone, Copy, DeviceCopy)]
#[repr(C)]
pub(super) struct Draw {
    pub root: usize,
    pub species: usize,
    pub mass: f64,
    pub velocity: Vec3,
    pub thermal: usize,
    pub temperature: f64,
    pub seed: u64,
    pub attempts: usize,
    pub count: usize,
    pub limits: Array<Limit>,
    pub closest: Array<f64>,
    pub out: Array<Outcome>,
    pub pieces: Array<usize>,
    pub ends: Array<f64>,
    pub n_pieces: usize,
    /// Optional seed, attempts, mass, drift xyz and temperature registers.
    pub parameters: [usize; 7],
}

pub(super) const BAD_PARAMETERS: u32 = 151;
pub(super) const BAD_VARIANCE: u32 = 152;
pub(super) const BAD_MINIMUM: u32 = 153;
pub(super) const ZERO_VOLUME: u32 = 154;
pub(super) const BAD_DISTANCE: u32 = 155;
pub(super) const BAD_SEED: u32 = 156;
pub(super) const BAD_ATTEMPTS: u32 = 157;
pub(super) const MORE_EVENTS: u32 = 158;
pub(super) const EXHAUSTED: u32 = 159;
pub(super) const EVENT_OVERFLOW: u32 = 160;

fn volume(t: &Table, k: usize) -> f64 {
    let s = t.shapes.get(k);
    let w = sub(s.hi, s.lo);
    if !w.into_iter().all(positive) {
        return 0.;
    }
    match t.specs.get(k).code {
        SPHERE => 4. * PI / 3. * s.p[3].powi(3),
        ELLIPSOID => 4. * PI / 3. * s.xyz(3).into_iter().product::<f64>(),
        CONE | CYLINDER => {
            let axis = sub(s.xyz(3), s.xyz(0));
            let (a, b) = (s.p[6], s.p[7]);
            PI / 3. * dot(axis, axis).sqrt() * (a * a + a * b + b * b)
        }
        PRISM => s.volume,
        _ => w.into_iter().product(),
    }
}

fn draw(t: &Table, k: usize, rng: &mut Stream) -> Vec3 {
    let s = t.shapes.get(k);
    let u: Vec3 = std::array::from_fn(|_| rng.uniform());
    let a = s.xyz(0);
    match t.specs.get(k).code {
        SPHERE | ELLIPSOID => {
            let z = 2. * u[0] - 1.;
            let rho = (1. - z * z).sqrt();
            let angle = TAU * u[1];
            let ball = mul([rho * angle.cos(), rho * angle.sin(), z], u[2].cbrt());
            if t.specs.get(k).code == SPHERE {
                add(a, mul(ball, s.p[3]))
            } else {
                std::array::from_fn(|i| a[i] + ball[i] * s.p[3 + i])
            }
        }
        CONE | CYLINDER => {
            let axis = sub(s.xyz(3), a);
            let scale = s.p[6].max(s.p[7]);
            let (x, y) = (s.p[6] / scale, s.p[7] / scale);
            let r = ((1. - u[0]) * x.powi(3) + u[0] * y.powi(3)).cbrt();
            let f = u[0] * (x * x + x * y + y * y) / (x * x + x * r + r * r);
            let (_, unit) = direction(axis);
            let helper = if unit[0].abs() < 0.8 {
                [1., 0., 0.]
            } else {
                [0., 1., 0.]
            };
            let (_, e1) = direction(cross(unit, helper));
            let e2 = cross(unit, e1);
            let angle = TAU * u[1];
            let radial = mul(
                add(mul(e1, angle.cos()), mul(e2, angle.sin())),
                scale * r * u[2].sqrt(),
            );
            add(add(a, mul(axis, f)), radial)
        }
        PRISM => add(a, transform(&s.edges(), u)),
        _ => std::array::from_fn(|i| s.lo[i] + (s.hi[i] - s.lo[i]) * u[i]),
    }
}

struct Cover {
    base: usize,
    whole: bool,
    periodic: bool,
    split: usize,
    volume: f64,
}

// Project composite proposals while resolving geometry. No sampler or
// contact worker needs the scratch space for exact plane elimination.
// Cache the prefix volumes for repeated draws at this boundary.
pub(super) fn enclose(t: &Table, draw: Array<Draw>) {
    let leader = thread::threadIdx_x() == 0;
    let s = draw.get(0);
    let root = t.specs.get(s.root);
    if root.code != PERIODIC && t.shapes.get(s.root).repeats == 0 {
        enclosure::project(t, s.root);
    }
    if s.n_pieces > 1 {
        let mut sum = 0.;
        for i in 0..s.n_pieces {
            let piece = s.pieces.get(i);
            enclosure::project(t, piece);
            let end = sum + volume(t, piece);
            if !end.is_finite() || end <= sum {
                if leader {
                    s.ends.set(s.n_pieces - 1, f64::INFINITY);
                }
                break;
            }
            sum = end;
            if leader {
                s.ends.set(i, sum);
            }
        }
    }
}

fn prepare(t: &Table, cell: &crate::Cell, s: &Draw) -> Cover {
    let root = t.specs.get(s.root);
    let periodic = root.code == PERIODIC;
    let base = if periodic { root.a } else { s.root };
    let mut total = volume(t, base);
    let mut split = 0;
    if s.n_pieces > 1 {
        let sum = s.ends.get(s.n_pieces - 1);
        if sum < total {
            total = sum;
            split = s.n_pieces;
        }
    }
    let whole = if periodic {
        cell.volume() <= total
    } else {
        t.shapes.get(base).repeats != 0
    };
    if !whole && !positive(total) {
        t.fail(ZERO_VOLUME);
    }
    Cover {
        base,
        periodic,
        whole,
        split,
        volume: total,
    }
}

fn propose<const SIMPLE: bool>(
    t: &Table,
    cell: &crate::Cell,
    s: &Draw,
    cover: &Cover,
    rng: &mut Stream,
) -> Option<Vec3> {
    let inside = |i, p| contains::<SIMPLE>(t, cell, i, 0, p, [0.; 3]);
    if cover.whole {
        let p = cell.cartesian(std::array::from_fn(|_| rng.uniform()));
        return inside(s.root, p).then_some(p);
    }
    let mut before = 0;
    let k = if cover.split != 0 {
        let x = rng.uniform() * cover.volume;
        while before + 1 < cover.split && x >= s.ends.get(before) {
            before += 1;
        }
        s.pieces.get(before)
    } else {
        cover.base
    };
    let p = draw(t, k, rng);
    if !inside(k, p) {
        return None;
    }
    for j in 0..before {
        if inside(s.pieces.get(j), p) {
            return None;
        }
    }
    if cover.periodic {
        let mut range = cursor(t, cell, &t.shapes.get(cover.base), p, [0.; 3])?;
        let mut count = 0usize;
        loop {
            if contains::<SIMPLE>(t, cell, cover.base, 0, p, range.image()) {
                count += 1;
            }
            if !range.next() {
                break;
            }
        }
        if count == 0 || rng.uniform() * count as f64 >= 1. {
            return None;
        }
        return Some(cell.wrap_device(p));
    }
    Some(p)
}

pub(super) fn nearest_image(
    error: Array<u32>,
    c: &Cell,
    a: Vec3,
    b: Vec3,
    direct: f64,
) -> (f64, Vec3) {
    let d = sub(b, a);
    let r2 = dot(d, d);
    let mut image = [0.; 3];
    if r2 < direct {
        return (r2, image);
    }
    let f = fractional(c, sub(a, b));
    if !finite(f) || maxabs(f) > 4.5e15 {
        error.raise(0, BAD_DISTANCE);
        return (0., image);
    }
    image = f.map(f64::round);
    let mut d = exact::device_displacement(a, b, image, &c.h);
    if matches!(c.h, [[_, 0., 0.], [0., _, 0.], [0., 0., _]]) {
        // A very short axis can otherwise trigger an unbounded 3D search
        // for a point displaced predominantly along a different axis.
        for k in 0..3 {
            let period = c.h[k][k];
            if 2. * d[k].abs() >= period.abs() {
                let guess = ((a[k] - b[k]) / period).round();
                if guess.abs() > 4.5e15 {
                    error.raise(0, BAD_DISTANCE);
                    return (0., image);
                }
                (d[k], image[k]) = exact::regions::closest_axis(a[k], b[k], period, guess);
            }
        }
        return (dot(d, d), image);
    }
    let mut best = dot(d, d);
    let r = images(c, a, b, best.sqrt());
    let mut count = 1_u64;
    for k in 0..3 {
        count = count.saturating_mul(r.hi[k].saturating_sub(r.lo[k]).max(0) as u64 + 1);
    }
    if count > 10_000_000 {
        error.raise(0, TOO_MANY);
        return (0., image);
    }
    for x in r.lo[0]..=r.hi[0] {
        for y in r.lo[1]..=r.hi[1] {
            for z in r.lo[2]..=r.hi[2] {
                let trial = add(r.origin, [x as f64, y as f64, z as f64]);
                if trial == image {
                    continue;
                }
                let u = exact::device_displacement(a, b, trial, &c.h);
                let r2 = dot(u, u);
                let closer = if (r2 - best).abs() <= 16. * f64::EPSILON * best + f64::from_bits(4) {
                    exact::regions::nearer(a, b, &c.h, trial, image)
                } else {
                    r2 < best
                };
                if closer {
                    image = trial;
                    best = r2;
                }
            }
        }
    }
    (best, image)
}

// A block contains whole warps, with one vote per warp.
pub(super) const CONTACT_WARPS: usize = 8;

fn contacts(v: &View, t: &Table, s: &Draw, c: &Cell, p: Vec3, direct: f64) -> bool {
    let lane = thread::threadIdx_x() as usize;
    let width = thread::blockDim_x() as usize;
    let mut j = lane;
    while j < s.count {
        s.closest.set(j, f64::INFINITY);
        j += width;
    }
    thread::sync_threads();
    let mut blocked = false;
    let mut i = lane;
    while i < v.n {
        let other = v.p.get(i);
        let (r2, image) = nearest_image(t.error, c, p, other, direct);
        if r2 == 0. {
            blocked = true;
        }
        let r = r2.sqrt();
        for j in 0..s.count {
            let l = s.limits.get(j);
            if t.mask(l.mask).get(i) == 0 {
                continue;
            }
            s.closest.minimum_distance(j, r);
            let min = if l.register == 0 {
                l.min
            } else {
                t.values.get(l.register - 1).float()
            };
            if (r - min).abs() <= 16. * f64::EPSILON * min {
                blocked |= exact::distance(p, other, image, &c.h, min, 0.).0.is_lt();
            } else if r < min {
                blocked = true;
            }
        }
        i += width;
    }
    warp::any_sync(u32::MAX, blocked)
}

/// One block per event. Thread zero draws the proposals in event order.
/// Every thread votes on its share of contacts before the next proposal.
pub(super) fn place<const SIMPLE: bool>(
    v: &View,
    t: &Table,
    draw: Array<Draw>,
    mut event: u64,
    events: Array<Event>,
    cap: usize,
) {
    static mut POSITION: SharedArray<f64, 3> = SharedArray::UNINIT;
    static mut VOTES: SharedArray<u32, CONTACT_WARPS> = SharedArray::UNINIT;
    // SAFETY: These arrays live in this block. Only thread zero writes
    // the proposal. Each complete warp writes its own vote. Block
    // barriers separate publication and reuse from all readers.
    let (position, votes) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut POSITION),
            SharedArray::as_raw_mut_ptr(&raw mut VOTES),
        )
    };
    let tid = thread::threadIdx_x() as usize;
    let leader = tid == 0;
    let failed = t.error.read(0) != 0;
    thread::sync_threads();
    if failed {
        return;
    }
    let mut s = draw.get(0);
    let mut slot = 0;
    if cap != 0 {
        let p = s.parameters;
        let seed = t.values.get(p[0]);
        let attempts = t.values.get(p[1]);
        if !seed.unsigned() {
            t.fail(BAD_SEED);
            return;
        }
        if !attempts.unsigned() {
            t.fail(BAD_ATTEMPTS);
            return;
        }
        s.seed = seed.bits();
        s.attempts = attempts.bits() as usize;
        s.mass = t.values.get(p[2]).float();
        s.velocity = std::array::from_fn(|k| t.values.get(p[k + 3]).float());
        if s.thermal != 0 {
            s.temperature = t.values.get(p[6]).float();
        }
        // Slot zero holds the number of committed keys. A proposal only
        // advances its seed's position after the force trial succeeds.
        let n = events.get(0).tick as usize;
        slot = 1;
        while slot <= n && events.get(slot).seed != s.seed {
            slot += 1;
        }
        if slot >= cap {
            t.fail(MORE_EVENTS);
            return;
        }
        event = if slot <= n {
            events.get(slot).tick.wrapping_add(1)
        } else {
            1
        };
        if event == 0 {
            t.fail(EVENT_OVERFLOW);
            return;
        }
    }
    if s.attempts == 0 || !positive(s.mass) || !finite(s.velocity) {
        t.fail(BAD_PARAMETERS);
        return;
    }
    let mut out = Outcome {
        key: Event {
            seed: s.seed,
            tick: event,
        },
        slot,
        attempts: s.attempts,
        v: s.velocity,
        ..Outcome::default()
    };
    if s.thermal != 0 {
        // Every lane has the same parameters. Reject together before
        // evaluating a square root or advancing either random stream.
        let variance = KB * s.temperature / (s.mass * MASS_VELOCITY_TO_EV);
        if !positive(variance) {
            if leader {
                t.fail(BAD_VARIANCE);
            }
            return;
        }
        if leader {
            let mut rng = Stream::new(s.seed ^ 0x56454c4f43495459, event);
            for x in &mut out.v {
                *x += variance.sqrt() * rng.normal();
            }
        }
    }
    for j in 0..s.count {
        let l = s.limits.get(j);
        let min = if l.register == 0 {
            l.min
        } else {
            t.values.get(l.register - 1).float()
        };
        if !min.is_finite() || min < 0. {
            t.fail(BAD_MINIMUM);
            return;
        }
        if leader {
            s.closest.set(j, f64::INFINITY);
        }
    }
    let c = v.cell.get(0);
    let cell = crate::Cell::prepared(c.h, c.inv, c.volume);
    let direct = cell.direct_radius2();
    let cover = if leader {
        Some(prepare(t, &cell, &s))
    } else {
        None
    };
    if let Some(cover) = &cover
        && t.specs.get(cover.base).code == SPHERE
    {
        let base = t.shapes.get(cover.base);
        out.sphere = base.xyz(0);
        out.radius = base.p[3];
    }
    thread::sync_threads();
    let mut rng = Stream::new(s.seed ^ 0x504f534954494f4e, event);
    for n in 1..=s.attempts {
        if leader {
            let candidate = if let Some(cover) = &cover
                && t.error.read(0) == 0
            {
                propose::<SIMPLE>(t, &cell, &s, cover, &mut rng)
            } else {
                None
            };
            let state = if t.error.read(0) != 0 {
                2
            } else {
                u32::from(candidate.is_some())
            };
            // SAFETY: Sole writer, three initialized coordinates even
            // when the proposal is rejected. All readers wait below.
            unsafe {
                for (i, x) in candidate.unwrap_or_default().into_iter().enumerate() {
                    position.add(i).write(x);
                }
                votes.write(state);
            }
        }
        thread::sync_threads();
        // SAFETY: All threads read the same four words, initialized by
        // thread zero. No warp can yet write its vote for this attempt.
        let (state, p) = unsafe {
            (
                votes.read(),
                std::array::from_fn(|i| position.add(i).read()),
            )
        };
        thread::sync_threads();
        if state == 2 {
            return;
        }
        if state == 0 {
            continue;
        }
        out.inside += 1;
        let blocked = contacts(v, t, &s, &c, p, direct);
        if tid.is_multiple_of(32) {
            // SAFETY: Up to CONTACT_WARPS complete warps, one writer each.
            unsafe {
                votes.add(tid / 32).write(u32::from(blocked));
            }
        }
        thread::sync_threads();
        let mut retry = false;
        for i in 0..thread::blockDim_x() as usize / 32 {
            // SAFETY: Only read the active warps' initialized votes.
            retry |= unsafe { votes.add(i).read() } != 0;
        }
        thread::sync_threads();
        if retry {
            continue;
        }
        if !leader {
            return;
        }
        out.p = p;
        out.accepted = n;
        v.input.set(
            0,
            Input {
                p,
                v: out.v,
                mass: s.mass,
                id: 0,
                species: s.species,
            },
        );
        break;
    }
    if !leader || t.error.read(0) != 0 {
        return;
    }
    s.out.set(0, out);
    if out.accepted == 0 {
        t.fail(EXHAUSTED);
    }
}

pub(super) fn commit(events: Array<Event>, output: Array<Outcome>) {
    let out = output.get(0);
    events.set(out.slot, out.key);
    let mut meta = events.get(0);
    meta.tick = meta.tick.max(out.slot as u64);
    events.set(0, meta);
}

/// A direct region sample requests one point and its completion status.
/// Keep the record naturally aligned with no uninitialized padding.
#[derive(Clone, Copy, Default, DeviceCopy)]
#[repr(C)]
pub(super) struct SampledPoint {
    pub p: Vec3,
    pub error: u64,
}

pub(super) fn sample<const SIMPLE: bool>(
    v: &View,
    t: &Table,
    draw: Array<Draw>,
    seed: u64,
    event: u64,
    attempts: usize,
    out: Array<SampledPoint>,
) {
    let mut result = SampledPoint::default();
    if t.error.read(0) == 0 {
        let c = v.cell.get(0);
        let cell = crate::Cell::prepared(c.h, c.inv, c.volume);
        let s = draw.get(0);
        let cover = prepare(t, &cell, &s);
        let mut rng = Stream::new(seed, event);
        let mut accepted = false;
        for _ in 0..attempts {
            if t.error.read(0) != 0 {
                break;
            }
            if let Some(p) = propose::<SIMPLE>(t, &cell, &s, &cover, &mut rng) {
                result.p = p;
                accepted = true;
                break;
            }
        }
        if !accepted && t.error.read(0) == 0 {
            t.fail(EXHAUSTED);
        }
    }
    result.error = u64::from(t.error.read(0));
    out.set(0, result);
}
