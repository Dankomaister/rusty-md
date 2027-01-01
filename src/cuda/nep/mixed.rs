//! Opt-in CUDA NEP arithmetic. Only the local descriptor and network
//! chain use FP32. Geometry, ZBL and the force gather use FP64.
use super::{
    Array, Bond, Cell, DeviceCopy, Pair, Plan, Shape, View, bands, edge, edge_task, environment,
};
use crate::{Vec3, geometry::mul};
use cuda_device::{SharedArray, thread, warp};

pub(super) mod angular {
    type Vec3 = [f32; 3];
    const FUSED: bool = true;
    include!(concat!(env!("OUT_DIR"), "/device_angular32.rs"));
}

/// Each lane produces both fields together and the reverse angular
/// contraction reads them together. Keep the two words aligned.
#[repr(C, align(8))]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(in crate::cuda) struct Projection {
    pub value: f32,
    pub slope: f32,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub(in crate::cuda) struct Storage {
    pub coef: Array<f32>,
    pub w: Array<f32>,
    pub g: Array<Projection>,
    pub y: Array<f32>,
    pub adjoint: Array<f32>,
    pub dq: Array<f32>,
}

pub(in crate::cuda) const MAX_DEGREE: usize = 4;
pub(super) const BASIS: usize = 9;
const PACK: usize = 4;

#[repr(C, align(16))]
pub(super) struct Quartet(pub [f32; PACK]);

/// Store one aligned vector per polynomial order and group of four
/// output channels. The allocator zeroes missing orders and channels.
#[inline(always)]
fn extent(channels: usize) -> usize {
    channels.next_multiple_of(PACK) * BASIS
}

#[inline(always)]
pub(in crate::cuda) fn coeffs(s: Shape) -> usize {
    extent(s.nr) + extent(s.na)
}

#[inline(always)]
pub(super) fn coefficient(s: Shape, pair: usize, n: usize, k: usize) -> usize {
    let (base, channel) = if n < s.nr {
        (0, n)
    } else {
        (extent(s.nr), n - s.nr)
    };
    pair * coeffs(s) + base + (channel / PACK * BASIS + k) * PACK + channel % PACK
}

/// Per-lane partial sums. Count the unit vectors independently
/// of the radial cutoff.
#[derive(Default)]
pub(super) struct Sums {
    radial: [[f32; 2]; BASIS],
    directions: [i64; 3],
    count: u32,
}
pub(in crate::cuda) const PARTIALS: usize = 8;

// At d² >= 1/64 each high word spans at least 2⁻²⁶ Å². Just
// below 1/64 the span halves. Allow two words in either direction
// to cover 1e-8 Å² plus the rounding of the squared cutoff. Use
// the fused comparisons for all three transitions near a boundary.
#[inline(always)]
fn uncertain(d2: f64, rc: Pair) -> bool {
    let bits = (d2.to_bits() >> 32) as u32;
    // short² = max(radial² / 64, angular² / 256). All squared
    // cutoffs stay normal in the admitted range, even after scaling,
    // so only the exponent changes. Avoid an extra load per edge.
    let short = rc
        .radial2
        .wrapping_sub(6 << 20)
        .max(rc.angular2.wrapping_sub(8 << 20));
    let hit = |x: u32| bits.abs_diff(x) < 3;
    let near = hit(rc.radial2) | hit(rc.angular2) | hit(short);
    let close = |r: f64| r.mul_add(r, -d2).abs().to_bits() <= 1e-8_f64.to_bits();
    d2.to_bits() < (1_f64 / 64.).to_bits()
        || (near && (close(rc.radial) || close(rc.angular) || close(rc.short)))
}

// Radii and cutoffs are nonnegative. Unsigned order agrees with
// FP64 order here, freeing double-precision units for geometry.
// Both signed zeros compare outside the open interval.
#[inline(always)]
pub(super) fn within(r: f64, limit: f64) -> bool {
    r.to_bits() != 0 && r.to_bits() < limit.to_bits()
}

// Only the seed is FP32. Its square is exact in FP64, so the FMA
// measures the residual without cancellation error. For |e| <= 2^-20
// the omitted terms of (1-e)^(-1/2) are below 3e-19. Multiplication by
// d² rounds the distance once more, well inside the shell guard.
#[inline(always)]
fn distance_pair(d2: f64, seed: f32) -> Option<[f64; 2]> {
    const LIMIT: f64 = 1. / (1 << 20) as f64;
    let y = seed as f64;
    let err = (-d2).mul_add(y * y, 1.);
    if y <= 0. || err.abs().to_bits() > LIMIT.to_bits() {
        return None;
    }
    let inverse = (y * err).mul_add(err.mul_add(0.375, 0.5), y);
    Some([d2 * inverse, inverse])
}

/// Use the general interaction for uncertain shells, very short contacts
/// and all possible ZBL contributions. The neighbor list is unchanged.
#[inline(always)]
pub(super) fn bounded(
    cell: &Cell,
    a: Vec3,
    b: Vec3,
    image: Vec3,
    rc: Pair,
    outer: f64,
) -> Option<(f64, Bond)> {
    let unshifted = (image[0].to_bits() | image[1].to_bits() | image[2].to_bits()) << 1 == 0;
    let norm = |d: Vec3| (d, d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2])));
    // In a wide cell many groups have no translated images. Skip the
    // coordinate bounds for those groups. Adding two to the exponent
    // multiplies a normal cutoff by four. This heuristic only controls
    // whether to vote. Each branch uses the same FP64 squared norm.
    let wide = cell.cutoff.to_bits() + (2 << 52) < cell.width.to_bits();
    let (d, d2) = if wide && warp::all_sync(warp::active_mask(), unshifted) {
        norm(crate::geometry::sub(b, a))
    } else if cell.width.to_bits() <= 1024_f64.to_bits()
        && super::super::geometry::small_image(a, b, image)
    {
        // The width bounds the sum of absolute lattice components on
        // each Cartesian axis. At most four roundings with intermediate
        // magnitudes below 4096 Å give error below 2^-38 Å per axis.
        let d: Vec3 = if cell.diagonal != 0 {
            std::array::from_fn(|k| image[k].mul_add(cell.h[k][k], b[k] - a[k]))
        } else {
            std::array::from_fn(|k| {
                image[2].mul_add(
                    cell.h[2][k],
                    image[1].mul_add(cell.h[1][k], image[0].mul_add(cell.h[0][k], b[k] - a[k])),
                )
            })
        };
        norm(d)
    } else if unshifted {
        // Even at a large origin the difference rounds only once.
        norm(crate::geometry::sub(b, a))
    } else {
        return None;
    };

    // At lengths up to 65 Å the error in a squared-distance comparison
    // is below 1e-9 Å² including dot product rounding. Longer bonds
    // exceed the 64 Å bound on eligible descriptor cutoffs.
    if outer.to_bits() != 0
        && (outer.to_bits() > 64_f64.to_bits()
            || d2.to_bits() <= outer.mul_add(outer, 1e-8).to_bits())
    {
        return None;
    }
    if uncertain(d2, rc) {
        return None;
    }
    if d2.to_bits() > (65_f64 * 65.).to_bits() {
        return Some((0., Bond::default()));
    }

    let [r, inverse] = distance_pair(d2, cuda_device::float::rsqrt_approx_f32(d2 as f32))?;
    let mut bond = Bond::default();
    if r.to_bits() < rc.radius.to_bits() {
        bond.d = d;
        bond.unit = mul(d, inverse);
        bond.inverse = inverse;
        return Some((r, bond));
    }
    Some((0., bond))
}

/// Values and slopes of the cutoff-weighted Chebyshev polynomials.
/// Keep both endpoint differences in FP64 up to conversion. In particular,
/// near the origin x - 1 can carry significant bits that x alone loses.
#[inline(always)]
fn basis(r: f64, inv: f64) -> ([f32; BASIS], [f32; BASIS]) {
    let ratio = r * inv;
    let y = (ratio - 1.) as f32;
    // Reduce and scale in double precision before the one rounding of
    // the phase. The half-angle product amplified error in the cutoff
    // across each channel of the expansion.
    let angle = (ratio * std::f64::consts::PI) as f32;
    let sin = cuda_device::float::sin_approx_f32(angle);
    let cos = cuda_device::float::cos_approx_f32(angle);
    let mut previous = 0.5 * (1. + cos);
    let mut slope = -std::f32::consts::FRAC_PI_2 * sin * inv as f32;
    let dx = 4. * y * inv as f32;
    let mut f = [0.; BASIS];
    let mut df = [0.; BASIS];
    f[0] = previous;
    df[0] = slope;
    if ratio.to_bits() < 0.125_f64.to_bits() {
        // Reinsch recurrence. Track successive differences and their
        // derivatives, avoiding subtraction of nearly equal polynomials.
        let d = ((2. * ratio) * (ratio - 2.)) as f32;
        let mut delta = d * previous;
        let mut d_delta = d.mul_add(slope, dx * previous);
        for k in 1..BASIS {
            previous += delta;
            slope += d_delta;
            f[k] = previous;
            df[k] = slope;
            delta = (2. * d).mul_add(previous, delta);
            d_delta = (2. * dx).mul_add(previous, (2. * d).mul_add(slope, d_delta));
        }
    } else {
        let x = (2. * ratio).mul_add(ratio - 2., 1.) as f32;
        let mut current = previous * x;
        let mut derivative = previous.mul_add(dx, slope * x);
        for k in 1..BASIS {
            f[k] = current;
            df[k] = derivative;
            (slope, derivative) = (
                derivative,
                (2. * dx).mul_add(current, (2. * x).mul_add(derivative, -slope)),
            );
            (previous, current) = (current, (2. * x).mul_add(current, -previous));
        }
    }
    (f, df)
}

/// Use TwoSum to recover the rounding error of each FP32 addition.
/// Accumulate those errors separately until the FP64 warp reduction.
/// With a plain FP32 sum the same error can recur at every crystal site.
#[inline(always)]
pub(super) fn accumulate<const FACTORED: bool>(
    s: Shape,
    r: f64,
    b: &Bond,
    rc: Pair,
    sums: &mut Sums,
) {
    if FACTORED && within(r, rc.radial) {
        let f = basis(r, rc.inv_radial).0;
        // Keep every basis index static for device scalarization.
        #[allow(clippy::needless_range_loop)]
        for k in 0..BASIS {
            let [a, error] = sums.radial[k];
            let x = f[k];
            let sum = a + x;
            let rounded = sum - a;
            let residual = (a - (sum - rounded)) + (x - rounded);
            sums.radial[k] = [sum, error + residual];
        }
    }
    let shell = if s.nc == 0 { rc.radial } else { rc.angular };
    if s.tile != 0 && within(r, shell) {
        for k in 0..3 {
            sums.directions[k] += direction_key(b.unit[k]);
        }
        sums.count += 1;
    }
}

const DIRECTION_BITS: u32 = 25;

/// Quantize only the symmetry test. Integer sums cannot change
/// when list padding assigns the same bonds to different lanes.
#[inline(always)]
fn direction_key(x: f64) -> i64 {
    // At 1.5 times 2^27 the binary64 spacing is 2^-25. Adding
    // a signed unit component cannot leave this binade. The low
    // word is the signed, nearest-even fixed-point value.
    const BIAS: f64 = 1.5 * (1_u64 << (52 - DIRECTION_BITS)) as f64;
    (x + BIAS).to_bits() as i32 as i64
}

/// Symmetry-equivalent rows can add the same rounding error at
/// every site. Ask for the full FP64 site calculation when at least
/// half the FP32 significand bits cancel in the first angular moment.
#[inline(always)]
pub(super) fn symmetric<const LANES: usize>(s: Shape, sums: &Sums) -> bool {
    if s.tile == 0 {
        return false;
    }
    const { assert!(LANES.is_power_of_two() && LANES <= 32) };
    let first = warp::lane_id() & !(LANES as u32 - 1);
    let mask = (u32::MAX >> (32 - LANES)) << first;
    let add = |v: u32| {
        if LANES == 4 {
            // All eight groups participate, including padded rows. XOR
            // changes only the low two bits of the source lane.
            let pair = v.wrapping_add(warp::shuffle_xor_sync(u32::MAX, v, 1));
            pair.wrapping_add(warp::shuffle_xor_sync(u32::MAX, pair, 2))
        } else {
            warp::redux_sync_add(mask, v)
        }
    };
    let n = add(sums.count);
    // Each fixed-point component is bounded by 2^25. Fewer than 64
    // directions fit in a signed word even when all point the same way.
    // A four-lane group sees at most one direction per lane.
    if LANES == 4 || n < 1 << (31 - DIRECTION_BITS) {
        let [x, y, z] = sums
            .directions
            .map(|x| (add(x as u32) as i32).unsigned_abs());
        return n > 0 && x.max(y).max(z) <= n << (DIRECTION_BITS - 12);
    }
    let magnitude = |x: i64| {
        // Split each lane's signed fixed-point sum at bit 27. The
        // low parts sum to at most 32 * (2^27 - 1). The upper parts
        // fit in i32 even with u32::MAX bonds of magnitude 2^25.
        let lo = add(x as u32 & ((1 << 27) - 1));
        let hi = add((x >> 27) as u32) as i32;
        (((hi as i64) << 27) + lo as i64).unsigned_abs()
    };
    let [x, y, z] = sums.directions.map(magnitude);
    n > 0 && x.max(y).max(z) <= (n as u64) << (DIRECTION_BITS - 12)
}

/// Moving one sublattice or creating a vacancy can break first-moment
/// cancellation while leaving shells of equivalent bonds. Round radii
/// to 16 fraction bits for the correction decision only.
#[inline(always)]
fn radius_key(radius: f64) -> u32 {
    (radius.to_bits().wrapping_add(1 << 35) >> 36) as u32
}

/// Short rows fit in one group. Exclude lanes owned by other centers.
#[inline(always)]
pub(super) fn short_quartet(s: Shape, radius: f64, group: u32) -> bool {
    if s.tile == 0 {
        return false;
    }
    let key = radius_key(radius);
    let matches = warp::match_any_sync(u32::MAX, key);
    key != 0 && (matches & group).count_ones() >= 4
}

/// Keep the previous group's keys distributed across the warp.
/// A quartet in two adjacent groups has a pair in the later group
/// or a triple in the earlier one. Elect one lane per such key.
#[derive(Default)]
pub(super) struct RadiusGroup {
    key: u32,
    triples: u32,
}

#[inline(always)]
fn check_group(key: u32, previous: &mut RadiusGroup) -> bool {
    let matches = warp::match_any_sync(u32::MAX, key);
    let count = matches.count_ones();
    let leader = key != 0 && matches & warp::lanemask_lt() == 0;
    let mut pairs = warp::ballot_sync(u32::MAX, leader && count >= 2);
    let mut triples = previous.triples;
    let mut next = RadiusGroup { key, triples: 0 };
    // These loops visit at most 16 pairs and 10 triples. Typically
    // both masks are empty in a thermalized environment.
    while pairs != 0 {
        let lane = pairs.trailing_zeros();
        let k = warp::shuffle_sync(u32::MAX, key, lane);
        let n = warp::shuffle_sync(u32::MAX, count, lane);
        if n + warp::ballot_sync(u32::MAX, previous.key == k).count_ones() >= 4 {
            return true;
        }
        if n == 3 {
            next.triples |= 1 << lane;
        }
        pairs &= pairs - 1;
    }
    while triples != 0 {
        let k = warp::shuffle_sync(u32::MAX, previous.key, triples.trailing_zeros());
        if warp::any_sync(u32::MAX, key == k) {
            return true;
        }
        triples &= triples - 1;
    }
    *previous = next;
    false
}

/// Look for four equal radii in one or two consecutive groups of 32
/// active edges. Every quartet that fits in one physical load qualifies
/// even if inactive edges would move it across a load boundary.
#[inline(always)]
pub(super) fn shell_quartet(
    s: Shape,
    radius: f64,
    retained: u32,
    live: u32,
    degree: usize,
    last: bool,
    previous: &mut RadiusGroup,
) -> bool {
    if s.tile == 0 {
        return false;
    }
    let key = radius_key(radius);
    let count = live.count_ones();
    // When the whole row fits in two loads, one window covers
    // every active bond regardless of where the padding falls.
    if degree <= 64 || (retained & 31 == 0 && (count == 32 || last)) {
        return check_group(key, previous);
    }
    let ready = (retained & 31) + count;
    static mut KEYS: SharedArray<u32, 64> = SharedArray::UNINIT;
    // SAFETY: Geometry launches one warp per block. Each active edge
    // writes a different slot in the two groups. A warp barrier orders
    // the reads and a second one protects against reuse in a later pass.
    let keys = Array::<u32>::at(unsafe { SharedArray::as_raw_mut_ptr(&raw mut KEYS) } as u64);
    // A positive subnormal radius can round to key zero. It still
    // owns a slot and needs to initialize it.
    if radius.to_bits() != 0 {
        let pos = retained + (live & warp::lanemask_lt()).count_ones();
        keys.set((pos & 63) as usize, key);
    }
    if ready < 32 && !last {
        return false;
    }
    warp::sync_mask(u32::MAX);
    let lane = warp::lane_id();
    let load = |i| {
        if i < ready {
            keys.get((((retained & 32) + i) & 63) as usize)
        } else {
            0
        }
    };
    let mut found = check_group(load(lane), previous);
    if ready > 32 && last {
        found |= check_group(load(lane + 32), previous);
    }
    warp::sync_mask(u32::MAX);
    found
}

/// Leave eight values per basis function for the network octet. The
/// warp path combines four partials per lane. Short groups own only
/// four lanes, so zero the other half, including for empty rows.
#[inline(always)]
pub(super) fn store_radial<const SHORT: bool>(p: &Plan, row: usize, lane: usize, sums: &Sums) {
    const { assert!(super::GROUP * 2 == PARTIALS && BASIS == 9) };
    let s = p.shape;
    // With dynamic indices NVPTX spills the nine pairs to local memory.
    macro_rules! store {
        ($($b:literal),*) => {$(
            if $b < s.br {
                let slot = (row * s.br + $b) * PARTIALS + lane;
                let [a, error] = sums.radial[$b];
                let mut sum = a as f64 + error as f64;
                if SHORT {
                    p.moment.set(slot + super::GROUP, 0.);
                } else {
                    sum += warp::shuffle_down_f64_sync(u32::MAX, sum, 16);
                    sum += warp::shuffle_down_f64_sync(u32::MAX, sum, 8);
                }
                if lane < PARTIALS {
                    p.moment.set(slot, sum);
                }
            }
        )*};
    }
    store!(0, 1, 2, 3, 4, 5, 6, 7, 8);
}

#[inline(always)]
fn expand(
    p: Storage,
    (slot, stride): (usize, usize),
    start: usize,
    r: f64,
    inv: f64,
    channels: usize,
) {
    let (f, df) = basis(r, inv);
    let mut channel = 0;
    while channel < channels {
        let mut value = [0.; PACK];
        let mut slope = [0.; PACK];
        for k in 0..BASIS {
            let block = p.coef.offset(start + channel * BASIS + k * PACK);
            // SAFETY: The pair, band and group offsets are multiples
            // of PACK. Setup fills the table before any projection,
            // including padding up to the final complete vector.
            let w = unsafe { block.slice(PACK).as_ptr().cast::<Quartet>().read() }.0;
            for j in 0..PACK {
                value[j] = w[j].mul_add(f[k], value[j]);
                slope[j] = w[j].mul_add(df[k], slope[j]);
            }
        }
        for j in 0..PACK {
            if channel + j < channels {
                let i = slot + (channel + j) * stride;
                p.g.set(
                    i,
                    Projection {
                        value: value[j],
                        slope: slope[j],
                    },
                );
            }
        }
        channel += PACK;
    }
}

/// Use the angular permutation for both expansions so adjacent lanes
/// store adjacent projections. The radial sum includes the whole row.
/// Bonds and gradients still use the original edge index.
/// The factored kernel only needs registers for the angular projection.
pub(in crate::cuda) fn project<const FACTORED: bool>(v: &View, p: &Plan) {
    let Some((row, span, pos)) = edge_task::<true>(v, p) else {
        return;
    };
    let s = p.shape;
    let active = p.active(row);
    if FACTORED && pos >= active {
        return;
    }
    let location = edge(p, span, pos, active);
    let k = location.edge as usize;
    let pair = location.pair as usize;
    let rc = p.pair.get(pair);
    let bond = p.bond(span.start + k);
    let start = pair * coeffs(s);
    let base = span.start * s.edge_channels();
    let m = p.mixed;
    if !FACTORED {
        if within(location.radius, rc.radial) {
            expand(
                m,
                (base + pos, span.pitch),
                start,
                location.radius,
                rc.inv_radial,
                s.nr,
            );
        } else {
            for n in 0..s.nr {
                m.g.set(base + pos + n * span.pitch, Projection::default());
            }
        }
    }
    if pos < active {
        expand(
            m,
            (base + s.stored_radial() * span.pitch + pos, span.pitch),
            start + extent(s.nr),
            location.radius,
            rc.inv_angular,
            s.na,
        );
        let mut target = m.y.offset((span.start + pos) * s.nc);
        if !FACTORED && super::gram::available(s, active) {
            // The short contraction needs only the direction here.
            for k in 0..3 {
                target.set(k, bond.unit[k] as f32);
            }
            return;
        }
        // SAFETY: Each active edge owns nc consecutive components. The
        // network does not read them until the projection launch finishes.
        let y = unsafe { target.slice_mut(s.nc) };
        let unit = bond.unit.map(|x| x as f32);
        if s.nc.is_multiple_of(PACK) {
            // Adjacent lanes write different bonds, up to 24 floats
            // apart. Pack four components per store on aligned rows.
            let mut values = [0_f32; 24];
            angular::harmonics(unit, s.degree, &mut values);
            for k in 0..24 / PACK {
                if PACK * k < s.nc {
                    let block = Quartet(std::array::from_fn(|j| values[PACK * k + j]));
                    // SAFETY: The CUDA allocation is aligned and each
                    // bond starts at a multiple of four floats. The
                    // divisibility check excludes a partial last store.
                    unsafe { y.as_mut_ptr().cast::<Quartet>().add(k).write(block) };
                }
            }
        } else {
            angular::harmonics(unit, s.degree, y);
        }
    }
}

/// One octet reduces each radial basis over the partial sums left by
/// geometry. Every lane in the warp participates, including padding.
#[inline(always)]
pub(super) fn reduce_basis(p: &Plan, row: usize, channel: usize, lane: usize, sums: Array<f64>) {
    let br = p.shape.br;
    let mut total = if channel < br {
        p.moment.get((row * br + channel) * PARTIALS + lane)
    } else {
        0.
    };
    total += warp::shuffle_down_f64_sync(u32::MAX, total, 4);
    total += warp::shuffle_down_f64_sync(u32::MAX, total, 2);
    total += warp::shuffle_down_f64_sync(u32::MAX, total, 1);
    if lane == 0 && channel < br {
        sums.set(channel, total);
    }
}

/// One species has a single radial coefficient matrix in file order.
/// Multiply the completed sums by C and the adjoints by its transpose.
#[inline(always)]
pub(super) fn radial_input(p: &Plan, sums: Array<f64>, inputs: Array<f32>, n: usize) {
    let s = p.shape;
    let coef = p.raw.offset(s.types * s.network() + 1);
    let mut q = 0_f64;
    for b in 0..BASIS {
        if b < s.br {
            q = coef.get(n * s.br + b).mul_add(sums.get(b), q);
        }
    }
    inputs.set(n, q as f32);
}

#[inline(always)]
pub(super) fn radial_adjoint(p: &Plan, row: usize, inputs: Array<f32>, b: usize) {
    let s = p.shape;
    let coef = p.raw.offset(s.types * s.network() + 1);
    let mut d = 0_f64;
    for n in 0..s.nr {
        d = coef.get(n * s.br + b).mul_add(inputs.get(n) as f64, d);
    }
    p.mixed.dq.set(row * s.inputs + b, d as f32);
}

/// Only the wide local kernel can use a single thread per neuron.
/// Keep the stride static in the other launches.
#[inline(always)]
fn network_threads<const WIDTH: usize, const LOCAL: bool>() -> usize {
    if LOCAL && WIDTH == 128 {
        thread::blockDim_x() as usize
    } else {
        2 * WIDTH
    }
}

/// One octet per radial descriptor, then one lane per angular moment.
/// The cutoff between the two kinds of work is always warp-aligned.
#[inline(always)]
fn moments<const WIDTH: usize, const LOCAL: bool>(
    v: &View,
    p: &Plan,
    row: usize,
    t: usize,
    inputs: Array<f32>,
    moment: Array<f32>,
    sums: Array<f64>,
) {
    let s = p.shape;
    let radial = s.nr.div_ceil(4) * 32;
    let span = p.row.get(row);
    let slot = span.start * s.edge_channels();
    let mut t = t;
    while t < radial + s.na * s.nc {
        if t < radial {
            let channel = t / PARTIALS;
            let lane = t % PARTIALS;
            if !LOCAL && s.factored() {
                reduce_basis(p, row, channel, lane, sums);
            } else {
                let degree = if channel < s.nr {
                    p.retained(v, row)
                } else {
                    0
                };
                let base = slot + channel * span.pitch;
                let mut total = 0_f32;
                let mut k = lane;
                while k < degree {
                    total += p.mixed.g.get(base + k).value;
                    k += PARTIALS;
                }
                total += warp::shuffle_down_f32(total, 4);
                total += warp::shuffle_down_f32(total, 2);
                total += warp::shuffle_down_f32(total, 1);
                if lane == 0 && channel < s.nr {
                    inputs.set(channel, total);
                }
            }
        } else {
            let channel = (t - radial) / s.nc;
            let component = (t - radial) % s.nc;
            let first = slot + (s.stored_radial() + channel) * span.pitch;
            let count = p.active(row);
            let accumulate = |k, sum| {
                let y = p.mixed.y.get((span.start + k) * s.nc + component);
                y.mul_add(p.mixed.g.get(first + k).value, sum)
            };
            let mut sum = 0_f32;
            let mut k = 0;
            if !LOCAL && s.factored() {
                // Four independent chains shorten the serial sum for
                // each moment. Combine in pairs before the tail.
                let mut part = [0_f32; 4];
                while k + 3 < count {
                    #[allow(clippy::needless_range_loop)]
                    for j in 0..4 {
                        part[j] = accumulate(k + j, part[j]);
                    }
                    k += 4;
                }
                sum = (part[0] + part[1]) + (part[2] + part[3]);
            } else {
                while k + 3 < count {
                    for j in 0..4 {
                        sum = accumulate(k + j, sum);
                    }
                    k += 4;
                }
            }
            while k < count {
                sum = accumulate(k, sum);
                k += 1;
            }
            moment.set(t - radial, sum);
        }
        t += network_threads::<WIDTH, LOCAL>();
    }
}

/// Consecutive lanes own adjacent rows. Lay out four columns of each
/// row together, in both the forward and transposed weight matrices.
#[inline(always)]
pub(super) fn weight_index(width: usize, row: usize, col: usize) -> usize {
    (col / PACK * width + row) * PACK + col % PACK
}

/// One half of an output dot product, with eight independent sums.
/// Skip unused column groups in the larger padded matrix.
#[inline(always)]
fn half_layer<const WIDTH: usize>(
    weights: Array<f32>,
    input: Array<f32>,
    output: usize,
    offset: usize,
    transpose: bool,
    columns: usize,
) -> f32 {
    let mut parts = [0_f32; 8];
    let base = usize::from(transpose) * WIDTH * WIDTH;
    for j in 0..WIDTH / 16 {
        let col = offset + 8 * j;
        let q = if transpose { output } else { col };
        if WIDTH == 64 || q < columns {
            for group in 0..8 / PACK {
                let i = base + weight_index(WIDTH, output, col + group * PACK);
                // SAFETY: Each matrix starts at a multiple of PACK
                // floats. Setup initializes every group, including
                // padding up to the end of the last aligned quartet.
                let w = unsafe {
                    weights
                        .offset(i)
                        .slice(PACK)
                        .as_ptr()
                        .cast::<Quartet>()
                        .read()
                };
                // Fixed indices keep all eight sums in registers.
                #[allow(clippy::needless_range_loop)]
                for lane in 0..PACK {
                    let k = group * PACK + lane;
                    parts[k] = w.0[lane].mul_add(input.get(col + k), parts[k]);
                }
            }
        }
    }
    ((parts[0] + parts[1]) + (parts[2] + parts[3]))
        + ((parts[4] + parts[5]) + (parts[6] + parts[7]))
}

/// The two halves keep the same dot products and final addition
/// whether one or two threads own a neuron.
#[inline(always)]
fn layer<const WIDTH: usize, const LOCAL: bool>(
    weights: Array<f32>,
    input: Array<f32>,
    partial: Array<f32>,
    t: usize,
    transpose: bool,
    columns: usize,
) -> f32 {
    let half = |offset| half_layer::<WIDTH>(weights, input, t % WIDTH, offset, transpose, columns);
    let sum = half((t / WIDTH) * (WIDTH / 2));
    if network_threads::<WIDTH, LOCAL>() == WIDTH {
        return sum + half(WIDTH / 2);
    }
    partial.set(t, sum);
    thread::sync_threads();
    sum + partial.get(t ^ WIDTH)
}

/// Reuse the readout parameters for both columns of a matrix fragment.
#[derive(Clone, Copy, Default)]
pub(super) struct Neuron {
    bias: f32,
    weight: f64,
}

impl Neuron {
    #[inline(always)]
    pub(super) fn load(p: &Plan, a: usize, t: usize) -> Self {
        let s = p.shape;
        let bias = a * s.network() + s.inputs * s.hidden + t;
        Self {
            bias: p.raw.get(bias) as f32,
            weight: p.raw.get(bias + s.hidden),
        }
    }

    #[inline(always)]
    fn readout(self, y: f32) -> (f64, f32) {
        // Reuse w*y in w - y*(w*y). Keep both operations in FP64 so
        // the slope stays accurate near saturation and vanishes at ±1.
        let y = y as f64;
        let value = self.weight * y;
        (value, (-y).mul_add(value, self.weight) as f32)
    }

    #[inline(always)]
    pub(super) fn activate(self, p: &Plan, row: usize, t: usize, x: f32, need: u32) -> f32 {
        let (value, slope) = self.readout((x - self.bias).tanh());
        if need >= 2 {
            p.activation.set(row * p.shape.hidden + t, value);
        }
        slope
    }
}

/// One block per center. Keep the moment table, descriptors,
/// activation derivatives and partial sums in shared memory.
/// Inputs can be reused for their adjoints after the forward pass.
pub(in crate::cuda) fn network<const WIDTH: usize, const LOCAL: bool>(
    v: &View,
    p: &Plan,
    need: u32,
) {
    let row = environment();
    let i = v.begin + row;
    if i >= v.end || v.failed() || v.flags.get(super::REQUIRED) != 0 {
        return;
    }
    static mut BUFFER: SharedArray<f32, 896> = SharedArray::UNINIT;
    static mut SUMS: SharedArray<f64, BASIS> = SharedArray::UNINIT;
    // SAFETY: One block owns the allocation. Each region below has one
    // writer per element and a barrier before reads and before reuse.
    // 128 inputs + 128 derivatives + 256 partials + 384 moments.
    let inputs = Array::<f32>::at(unsafe { SharedArray::as_raw_mut_ptr(&raw mut BUFFER) } as u64);
    // SAFETY: One octet writes each sum. The entire block synchronizes
    // before applying the radial matrix to the completed vector.
    let sums = Array::<f64>::at(unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) } as u64);
    let factors = inputs.offset(128);
    let partial = inputs.offset(256);
    let moment = inputs.offset(512);
    let t = thread::threadIdx_x() as usize;
    let s = p.shape;
    let a = v.atom.get(i).species;
    let weights = p.mixed.w.offset(a * WIDTH * WIDTH * 2);
    // The adjoint replaces factors and partials only after the
    // transposed layer and its block barrier. All 16 x 24 values fit.
    let adjoint = if LOCAL {
        inputs.offset(128)
    } else {
        p.mixed.adjoint.offset(row * s.na * s.nc)
    };
    // Every thread reads the count before the block barrier. Edges
    // may raise the correction bit in the same word only after it.
    let active = if LOCAL { p.active(row) } else { 0 };
    moments::<WIDTH, LOCAL>(v, p, row, t, inputs, moment, sums);
    thread::sync_threads();
    // Let a separate warp do the radial transform alongside the angular
    // channels in the first warp. WIDTH is a multiple of the warp size.
    if !LOCAL && s.factored() && t.wrapping_sub(WIDTH) < s.nr {
        radial_input(p, sums, inputs, t - WIDTH);
    }
    if t < s.na && s.nc != 0 {
        bands::channel::<f32, false, 6>(s, t, moment.offset(t * s.nc), inputs, adjoint.offset(t));
    }
    if t >= s.inputs && t < WIDTH {
        inputs.set(t, 0.);
    }
    thread::sync_threads();
    let x = layer::<WIDTH, LOCAL>(weights, inputs, partial, t, false, s.inputs);
    if t < WIDTH {
        let factor = if t < s.hidden {
            Neuron::load(p, a, t).activate(p, row, t, x, need)
        } else {
            0.
        };
        factors.set(t, factor);
    }
    thread::sync_threads();
    let dx = layer::<WIDTH, LOCAL>(weights, factors, partial, t, true, s.inputs);
    if !LOCAL && !s.factored() && t < s.nr {
        p.mixed.dq.set(row * s.inputs + t, dx);
    }
    if t < WIDTH {
        inputs.set(t, dx);
    }
    thread::sync_threads();
    if !LOCAL && s.factored() && t.wrapping_sub(WIDTH) < s.br {
        radial_adjoint(p, row, inputs, t - WIDTH);
    }
    if t < s.na && s.nc != 0 {
        bands::channel::<f32, true, 6>(s, t, moment.offset(t * s.nc), inputs, adjoint.offset(t));
    }
    if LOCAL {
        // Each channel just wrote one column of the shared adjoint.
        // Assign every live edge once, including rows longer than the block.
        thread::sync_threads();
        let span = p.row.get(row);
        let count = p.retained(v, row);
        let mut pos = t;
        while pos < count {
            differentiate::<false, true>(p, row, span, pos, active, inputs, adjoint);
            pos += network_threads::<WIDTH, LOCAL>();
        }
    }
}

/// Simultaneous Clenshaw sums for a polynomial in T_n(x) and its
/// derivative in x. T_n' = n U_(n-1). The adjoint of the factored
/// descriptor already supplied the coefficient of each T_n.
/// Apply the cutoff and its slope after these two contractions.
#[inline(always)]
fn clenshaw(x: f32, weight: impl Fn(usize) -> f32) -> (f32, f32) {
    let (mut value, mut prior) = (0f32, 0f32);
    let (mut slope, mut prev) = (0f32, 0f32);
    for n in (1..BASIS).rev() {
        let w = weight(n);
        (slope, prev) = ((x + x).mul_add(slope, (n as f32).mul_add(w, -prev)), slope);
        (value, prior) = ((x + x).mul_add(value, w - prior), value);
    }
    let y = x.mul_add(value, weight(0) - prior);
    (y, slope)
}

#[inline(always)]
fn radial_slope(weights: Array<f32>, basis_size: usize, r: f64, inv: f64) -> f32 {
    let ratio = r * inv;
    let angle = (ratio * std::f64::consts::PI) as f32;
    let h = 0.5 * (1. + cuda_device::float::cos_approx_f32(angle));
    let dh = -std::f32::consts::FRAC_PI_2 * cuda_device::float::sin_approx_f32(angle) * inv as f32;
    let x = (ratio - 1.).mul_add(ratio - 1., -0.5) as f32 * 2.;
    let dx = 4. * ((ratio - 1.) as f32) * inv as f32;
    let (y, slope) = clenshaw(x, |n| if n < basis_size { weights.get(n) } else { 0. });
    (h * dx).mul_add(slope, dh * y)
}

pub(in crate::cuda) fn backward<const FACTORED: bool>(v: &View, p: &Plan) {
    let Some((row, span, pos)) = edge_task::<false>(v, p) else {
        return;
    };
    let s = p.shape;
    let m = p.mixed;
    // Other edges can raise the correction bit in this launch. Every
    // writer preserves the active count established by geometry.
    let active = (p.angles.read(row) & !super::refine::TAG) as usize;
    differentiate::<FACTORED, false>(
        p,
        row,
        span,
        pos,
        active,
        m.dq.offset(row * s.inputs),
        m.adjoint.offset(row * s.na * s.nc),
    );
}

/// Differentiate one directed site contribution. The per-site adjoints
/// occupy shared memory for a local pass and global planes for edge grids.
#[inline(always)]
fn differentiate<const FACTORED: bool, const LOCAL: bool>(
    p: &Plan,
    row: usize,
    span: super::Row,
    pos: usize,
    active: usize,
    dq: Array<f32>,
    adjoint: Array<f32>,
) {
    let s = p.shape;
    let m = p.mixed;
    let location = edge(p, span, pos, active);
    let k = location.edge as usize;
    let slot = span.start + k;
    let bond = p.bond(slot);
    let base = span.start * s.edge_channels();
    let mut radial = 0_f32;
    if FACTORED {
        // Contract the adjoint directly. No radial edge planes are needed.
        let rc = p.pair.get(0);
        if within(location.radius, rc.radial) {
            radial = radial_slope(dq, s.br, location.radius, rc.inv_radial);
        }
    } else {
        for n in 0..s.nr {
            radial =
                m.g.get(base + pos + n * span.pitch)
                    .slope
                    .mul_add(dq.get(n), radial);
        }
    }
    let mut tangent = [0.; 3];
    if !FACTORED && !LOCAL && pos < active && super::gram::available(s, active) {
        tangent = super::gram::gradient(p, span, row, pos, active, &bond, &mut radial);
    } else if pos < active {
        let harmonics = m.y.offset((span.start + pos) * s.nc);
        // SAFETY: The completed projection owns nc adjacent values for
        // this edge. The next writer is in the next force evaluation.
        let y = unsafe { harmonics.slice(s.nc) };
        let start = base + s.stored_radial() * span.pitch + pos;
        let g = bands::contract::<f32, 24, FACTORED>(
            s,
            span.pitch,
            |i| {
                let v = m.g.get(start + i);
                (v.value, v.slope)
            },
            adjoint,
            y,
            &mut radial,
            1.,
        );
        if active > 1 {
            let unit = bond.unit.map(|x| x as f32);
            let inv = bond.inverse.abs();
            // The reciprocal of an exceptionally short bond can exceed
            // the FP32 range. Restore the length scale in FP64 there.
            let small = inv.to_bits() > 1e15_f64.to_bits();
            let scale = if small { 1. } else { inv as f32 };
            tangent = angular::angular_gradient(unit, scale, y, &g, s.degree).map(f64::from);
            if small {
                tangent = mul(tangent, inv);
                if bond.inverse < 0. {
                    tangent = mul(tangent, super::CONTACT);
                }
            }
        }
    }
    // Include the FP64 repulsion before projecting. Round each Cartesian
    // component once, after adding the angular contribution.
    let radial = radial as f64 + bond.derivative;
    let gradient = std::array::from_fn(|k| bond.unit[k].mul_add(radial, tangent[k]));
    // A long lever arm can amplify even a moderate gradient in the
    // virial. At 8 eV one FP32 ulp is nearly 1 µeV. Recompute the whole
    // environment before any reverse edge reads these gradients.
    if sensitive(location.radius, gradient) {
        p.angles.raise(row, super::refine::tag(active as u32, true));
    }
    p.gradient.set(slot, gradient);
}

#[inline(always)]
fn sensitive(radius: f64, gradient: Vec3) -> bool {
    // A normal factor with biased exponent e is below 2^(e-1022).
    // With an exponent sum below 2048 even the two largest mantissas
    // multiply to less than 8 after rounding. A subnormal times any
    // finite factor is below 4. Geometry supplies a finite radius.
    let exponent = |v: f64| (v.to_bits() >> 52) as u32 & 0x7ff;
    let [x, y, z] = gradient.map(exponent);
    let high = x.max(y).max(z);
    high == 0x7ff || (high + exponent(radius) >= 2048 && radius * super::maxabs(gradient) >= 8.)
}

#[test]
fn readout_preserves_small_slopes_near_saturation() {
    // Include a rounded w*y that moves the derivative across an FP32 midpoint.
    for w in [0., 2_f64.powi(-63), 1. / 19., 9_f64.next_down(), 64.] {
        for weight in [w, -w] {
            let neuron = Neuron { weight, bias: 0. };
            let near = (0..256).map(|i| f32::from_bits(1_f32.to_bits() - i));
            for x in near.chain([0., f32::MIN_POSITIVE, 0.25, 0.5, 0.75]) {
                for y in [x, -x] {
                    let (value, slope) = neuron.readout(y);
                    let y = y as f64;
                    assert_eq!(value.to_bits(), (weight * y).to_bits());
                    let expected = (weight * (1. - y * y)) as f32;
                    if expected == 0. {
                        assert_eq!(slope, 0.);
                    } else {
                        assert!(slope.to_bits().abs_diff(expected.to_bits()) <= 1);
                    }
                }
            }
        }
    }
}

#[test]
fn direction_keys_round_both_signs_and_ties_to_even() {
    let scale = (1_u32 << DIRECTION_BITS) as f64;
    for k in [
        0.,
        1.,
        2.,
        3.,
        scale / 4096.,
        scale / 2.,
        scale - 2.,
        scale - 1.,
    ] {
        let half = (k + 0.5) / scale;
        for x in [k / scale, half.next_down(), half, half.next_up(), 1.] {
            for y in [x, -x] {
                assert_eq!(
                    direction_key(y),
                    (y * scale).round_ties_even() as i64,
                    "{y}"
                );
            }
        }
    }
}

#[test]
fn radial_adjoint_matches_each_chebyshev_polynomial() {
    // Include both endpoint limits and their neighbors. T_n has
    // amplitude 1 and its derivative has maximum magnitude n².
    let near = 1_f32.next_down();
    let grid = (-2048..=2048).map(|i| i as f32 / 2048.);
    for x in grid.chain([near, -near]) {
        let theta = f64::from(x).acos();
        for n in 0..BASIS {
            let (value, slope) = clenshaw(x, |k| if k == n { 1. } else { 0. });
            let order = n as f64;
            let angle = order * theta;
            let derivative = if x.abs() == 1. {
                let sign = if n.is_multiple_of(2) { x } else { 1. };
                sign as f64 * order * order
            } else {
                order * angle.sin() / theta.sin()
            };
            assert!((value as f64 - angle.cos()).abs() < 4e-6, "T_{n}({x})");
            assert!((slope as f64 - derivative).abs() < 1.2e-4, "T_{n}'({x})");
        }
    }
}

#[test]
fn exponent_screen_preserves_virial_threshold() {
    for e in 1..=2046 {
        let r = f64::from_bits(e << 52);
        for radius in [r.next_down(), r, r.next_up()] {
            let g = 8. / radius;
            for value in [g.next_down(), g, g.next_up(), f64::NAN] {
                let gradient = [1. / f64::MAX, -value, -0.];
                assert_eq!(
                    sensitive(radius, gradient),
                    radius * super::maxabs(gradient) >= 8. || !super::finite(gradient)
                );
            }
        }
    }
}

#[test]
fn guarded_reciprocal_and_distance_keep_the_shell_margin() {
    for seed in [f32::NAN, f32::INFINITY, -1., 0., 0.99, 1.01] {
        assert!(distance_pair(1., seed).is_none());
    }
    // Include both sides of each FP32 binade and deliberately perturb
    // the seed across the residual limit in both directions.
    for exponent in -6..=12 {
        for i in 0..=1024 {
            let d2 = (2_f64.powi(exponent) * (1. + i as f64 / 1024.)).min(65. * 65.);
            let r = d2.sqrt();
            let bits = (r.recip() as f32).to_bits();
            for offset in [-16, -9, -8, -4, -1, 0, 1, 4, 8, 9, 16] {
                let seed = f32::from_bits(bits.checked_add_signed(offset).unwrap());
                let pair = distance_pair(d2, seed);
                if offset == 0 {
                    assert!(pair.is_some());
                } else if offset.abs() == 16 {
                    assert!(pair.is_none());
                }
                if let Some([length, inv]) = pair {
                    assert!((length - r).abs() <= 4. * f64::EPSILON * r);
                    assert!((inv - r.recip()).abs() <= 4. * f64::EPSILON / r);
                    assert!(length.mul_add(length, -d2).abs() < 1e-11);
                }
            }
        }
    }
}

#[test]
fn positive_radius_order_and_cutoff_guard_match_fp64() {
    let corner = (1_f64 / 64. - 9e-9).sqrt();
    for cutoff in [
        1. / 16.,
        corner,
        0.125,
        8. * corner,
        16. * corner,
        3.17,
        64.,
    ] {
        for r in [
            -0.,
            0.,
            f64::from_bits(1),
            cutoff.next_down(),
            cutoff,
            cutoff.next_up(),
        ] {
            assert_eq!(within(r, cutoff), r > 0. && r < cutoff);
        }
        let square = cutoff * cutoff;
        for (r, a) in [
            (cutoff, 2.),
            (2., cutoff),
            (cutoff, 0.0625),
            (0.0625, cutoff),
        ] {
            let short = (r / 8.).max(a / 16.);
            let pair = Pair {
                radial: r,
                angular: a,
                short,
                radial2: ((r * r).to_bits() >> 32) as u32,
                angular2: ((a * a).to_bits() >> 32) as u32,
                ..Pair::default()
            };
            for x in [
                1. / 64.,
                square - 1e-8,
                square,
                square + 1e-8,
                short * short - 1e-8,
                short * short,
                short * short + 1e-8,
            ] {
                for d in [x.next_down(), x, x.next_up()] {
                    let close = |v: f64| v.mul_add(v, -d).abs() <= 1e-8;
                    assert_eq!(
                        uncertain(d, pair),
                        d < 1. / 64. || close(r) || close(a) || close(short),
                        "{d} {r} {a}"
                    );
                }
            }
        }
    }
}
