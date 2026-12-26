//! AVX-512 NEP4. A packet holds up to eight neighbors of one species.
//! Reorder the radial sum to contract the basis once per species, before
//! applying the radial weights. The reverse pass uses its transpose.
use super::model::MAX_BASIS;
use super::network::Dense;
use super::parameters::{Expansion, Prepared, expand_square, truncate_square};
use crate::avx512::{Avx512, V, ZERO, cutoff, horizontal, lanes, transpose, vector};
use crate::force::{Accumulator, Kernel};
use crate::geometry::dot;
use crate::neighbors::{LocalImages, Neighbors, Point, Range};
use std::arch::x86_64::*;

include!(concat!(env!("OUT_DIR"), "/wide_angular.rs"));

mod across;

pub(crate) struct Wide {
    cpu: Avx512,
    model: Prepared<Dense>,
    radial: Vec<Projection>,
}

// Both orientations of a radial coefficient matrix. Store all output
// tiles for a given input together so one broadcast serves all of them.
struct Projection {
    columns: Vec<V>,
    rows: Vec<V>,
}
impl Projection {
    fn new(p: &Expansion) -> Self {
        let n = p.channels;
        let m = p.coefficients.len() / n;
        fn pack(inputs: usize, outputs: usize, f: impl Fn(usize, usize) -> f64) -> Vec<V> {
            let mut out = Vec::with_capacity(inputs * outputs.div_ceil(8));
            for i in 0..inputs {
                for j in (0..outputs).step_by(8) {
                    out.push(vector(std::array::from_fn(|k| {
                        if j + k < outputs { f(i, j + k) } else { 0. }
                    })));
                }
            }
            out
        }
        Self {
            columns: pack(m, n, |i, j| p.coefficients[i * n + j]),
            rows: pack(n, m, |i, j| p.coefficients[j * n + i]),
        }
    }
}
// The descriptor and scratch buffers both have room for the zero-padded
// last tile. Angular descriptors after the radial part are written later.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn project(weights: &[V], input: &[f64], output: &mut [f64]) {
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn block<const N: usize>(weights: &[V], input: &[f64], output: &mut [[f64; 8]]) {
        let out = output.first_chunk_mut::<N>().unwrap();
        let mut sums = out.map(vector);
        for (row, &x) in weights.as_chunks::<N>().0.iter().zip(input) {
            for i in 0..N {
                sums[i] = _mm512_fmadd_pd(row[i], _mm512_set1_pd(x), sums[i]);
            }
        }
        *out = sums.map(lanes);
    }
    const {
        assert!(super::model::MAX_CHANNELS <= 32 && MAX_BASIS <= 32);
    }
    // Both dimensions are positive. The output buffer can be larger
    // than the padded projection, so use the packed row width.
    let out = output.as_chunks_mut::<8>().0;
    match weights.len() / input.len() {
        1 => block::<1>(weights, input, out),
        2 => block::<2>(weights, input, out),
        3 => block::<3>(weights, input, out),
        4 => block::<4>(weights, input, out),
        _ => unreachable!(),
    }
}
const NO_PACKET: usize = usize::MAX;

#[derive(Default)]
struct Layout {
    groups: Vec<Group>,
    offsets: Vec<usize>,
    // Same order. The forward sweep needs image IDs and the reverse
    // sweep needs real atom IDs. Both fit the packed list index bound.
    edges: Vec<u32>,
    // Empty when every edge is already a real atom index.
    owners: Vec<u32>,
    buckets: Vec<Vec<u32>>,
    first: usize,
    batch_eight: bool,
    // Estimate once per assignment. Actual masks change each step.
    merge_angles: bool,
    isolated_energy: f64,
    // Per-species center IDs in this assignment. Grouping short rows
    // can reorder these. Geometry and costs stay in original row order.
    centers: Vec<Vec<usize>>,
}
struct Group {
    pair: usize,
    start: usize,
    end: usize,
}

#[derive(Clone, Copy)]
// These four vectors are the only geometry needed by every force
// evaluation. A virial needs the displacement too. Keep it out of the
// stream in force-only and energy-only steps, as well as optional ZBL.
struct Packet {
    unit: [V; 3],
    inverse: V,
}

#[derive(Default)]
pub(crate) struct Scratch {
    costs: Vec<u64>,
    images: LocalImages,
    layout: Layout,
    sites: [Site; 8],
    columns: Vec<V>,
    column_gradient: Vec<V>,
    across: across::Across,
}
#[derive(Default)]
struct Site {
    packets: Vec<Packet>,
    // Length of the prefix through the last active packet of each
    // species group. Computed from current distances on every step.
    packet_counts: Vec<usize>,
    distances: Vec<V>,
    angular_mask: Vec<u8>,
    // Up to one pair of consecutive angular packets, identified
    // by their original radial packet indices. Intervening packets
    // without active angular lanes are allowed.
    joined: [usize; 2],
    contact_lanes: u32,
    delta: Vec<[V; 3]>,
    repulsion: Vec<V>,
    basis: Vec<V>,
    basis_sums: Vec<V>,
    radial_derivative: Vec<V>,
    angular: Vec<V>,
    angular_derivative: Vec<V>,
    harmonics: Vec<V>,
    moments: Vec<V>,
    // Temporary component sums before the network, then dU/d(moment)
    // and finally harmonic derivatives on the way back.
    panel: Vec<V>,
    // Component tile, then channel, then eight consecutive dU/d(moment)
    // values. Each tile is a contiguous matrix in the reverse sweep.
    adjoints: Vec<[f64; 8]>,
    q: Vec<f64>,
    gradient: Vec<f64>,
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn repair_geometry(list: &Neighbors, i: usize, ids: &[u32], delta: [V; 3]) -> ([V; 3], V, Packet) {
    let mut xyz = delta.map(lanes);
    let mut radii = [f64::INFINITY; 8];
    let mut unit = [[0.; 8]; 3];
    let mut inverse = [0.; 8];
    for (lane, &id) in ids.iter().enumerate() {
        let d = list.corrected(i, id, xyz.map(|v| v[lane]));
        let (r, u, inv) = super::contact_geometry(d);
        radii[lane] = r;
        inverse[lane] = inv;
        for a in 0..3 {
            xyz[a][lane] = d[a];
            unit[a][lane] = u[a];
        }
    }
    (
        xyz.map(vector),
        vector(radii),
        Packet {
            unit: unit.map(vector),
            inverse: vector(inverse),
        },
    )
}

impl Wide {
    pub fn new(model: Prepared, cpu: Avx512) -> Self {
        Self {
            cpu,
            radial: model
                .pairs
                .iter()
                .map(|p| Projection::new(&p.radial))
                .collect(),
            model: model.pack(Dense::pack),
        }
    }
}
impl Layout {
    fn group(&self, i: usize) -> &[Group] {
        let i = i - self.first;
        &self.groups[self.offsets[i]..self.offsets[i + 1]]
    }
}

impl Range for Wide {
    fn grouping_cutoff(&self) -> Option<f64> {
        let r = self.model.pairs[0].angular.cutoff;
        self.model
            .pairs
            .iter()
            .all(|p| p.angular.cutoff == r)
            .then_some(r)
    }
    const HALF: bool = false;
    fn uniform_avx(&self) -> Option<Avx512> {
        self.model
            .pairs
            .iter()
            .all(|p| p.radius == self.model.max_radius)
            .then_some(self.cpu)
    }
    fn minimum(&self) -> f64 {
        self.model.minimum()
    }
    fn maximum(&self) -> f64 {
        self.model.max_radius
    }
    fn cutoff(&self, i: usize, j: usize) -> f64 {
        self.model.cutoff(i, j)
    }
}
impl Kernel for Wide {
    type Scratch = Scratch;
    fn stage_atoms(
        &mut self,
        system: &crate::System,
        types: &mut Vec<usize>,
    ) -> crate::Result<usize> {
        let old = self.model.stage(system, types, Dense::pack)?;
        expand_square(&mut self.radial, old, self.model.networks.len(), |i| {
            Projection::new(&self.model.pairs[i].radial)
        });
        Ok(old)
    }
    fn restore_atoms(&mut self, types: &mut Vec<usize>, previous: usize) {
        truncate_square(&mut self.radial, self.model.networks.len(), previous);
        self.model.rollback(types, previous);
    }

    fn avx512(&self) -> Option<Avx512> {
        Some(self.cpu)
    }

    const PREPARE: bool = true;
    const LOCAL_IMAGES: bool = true;
    fn work_costs(s: &Scratch) -> &[u64] {
        &s.costs
    }
    fn center_cost(&self) -> usize {
        self.model.site_weight()
    }
    fn prepare(&self, list: &Neighbors, rows: std::ops::Range<usize>, skin: f64, s: &mut Scratch) {
        let map = &mut s.layout;
        map.first = rows.start;
        let base_offset = list.offsets[rows.start];
        let real = list.owners.len() == self.model.types.len();
        map.edges.clear();
        map.edges.reserve(list.offsets[rows.end] - base_offset);
        map.owners.clear();
        map.groups.clear();
        map.offsets.clear();
        // Group by species, then by angular sphere, angular skin,
        // remaining interaction sphere, and the rest of the buffer.
        // This affects order only. Check current radii on every step.
        let nt = self.model.networks.len();
        let buckets = &mut map.buckets;
        buckets.resize_with(4 * nt, Vec::new);
        map.centers.resize_with(nt, Vec::new);
        for ids in &mut map.centers {
            ids.clear();
        }
        let mut blocks = 0;
        let mut angular_blocks = 0;
        let d = self.model.dim;
        // Relative costs for the next partition. The dense layer and
        // invariants are per center, the projection per species. Only
        // packets inside the angular radius at build time contribute
        // moment work to the estimate. This never prunes interactions.
        let center = (128 + d.descriptors() * d.hidden / 20) as u64;
        let radial = (14 + d.radial_basis * 2) as u64;
        let angular = if d.l_max == 0 {
            0
        } else {
            (32 + d.angular * (d.components() + d.angular_basis) / 3) as u64
        };
        s.costs.clear();
        let (mut saved, mut candidates) = (0usize, 0usize);
        map.isolated_energy = 0.;
        for i in rows.clone() {
            let first = map.groups.len();
            map.offsets.push(first);
            let kind = self.model.types[i];
            // Keep an offset for every row, even the isolated centers
            // that need no descriptor or network batch until a rebuild.
            if list.offsets[i] == list.offsets[i + 1] {
                map.isolated_energy += self.model.isolated_energies[kind];
                s.costs.push(1);
                continue;
            }
            map.centers[kind].push(i);
            for bucket in buckets.iter_mut() {
                bucket.clear();
            }
            let base = kind * nt;
            let species = |j| {
                if nt == 1 {
                    0
                } else {
                    self.model.types[if real { j } else { list.owners[j] }]
                }
            };
            if let Some(row) = list.grouped_row(i) {
                for (id, shell) in row {
                    buckets[4 * species(id as usize) + shell].push(id);
                }
            } else {
                // Species-dependent ranges. Use the same two predicates
                // as the fused uniform-radius search.
                for &id in list.row(i) {
                    let j = id as usize;
                    let t = species(j);
                    let d = list.delta(i, j);
                    let r = self.model.pairs[base + t].angular.cutoff;
                    let r2 = dot(d, d);
                    let shell = usize::from(r2 > r * r)
                        + usize::from(r2 > (r + skin).powi(2) + list.distance_guard);
                    let outer = self.model.pairs[base + t].radius;
                    let shell = shell + usize::from(shell == 2 && r2 > outer * outer);
                    buckets[4 * t + shell].push(id);
                }
            }
            let mut start = map.edges.len();
            let mut packets = 0;
            let mut possible = 0;
            let mut active = 0;
            let mut count = 0usize;
            for (t, group) in buckets.as_chunks::<4>().0.iter().enumerate() {
                active += group[0].len().div_ceil(8);
                count += group[0].len();
                possible += (group[0].len() + group[1].len()).div_ceil(8);
                for bucket in group {
                    map.edges.extend_from_slice(bucket);
                }
                let end = map.edges.len();
                if end != start {
                    packets += (end - start).div_ceil(8);
                    map.groups.push(Group {
                        pair: base + t,
                        start,
                        end,
                    });
                }
                start = end;
            }
            // Species boundaries create slack after projection. If
            // the active lanes would fit in fewer packets, budget
            // at most one saved moment contraction for this center.
            let gain = usize::from(active > count.div_ceil(8));
            saved += gain;
            candidates += active;
            s.costs.push(
                center
                    + 96 * (map.groups.len() - first) as u64
                    + packets as u64 * radial
                    + (active - gain) as u64 * angular,
            );
            blocks = blocks.max(packets);
            angular_blocks = angular_blocks.max(possible);
        }
        // Avoid per-packet tests when at most one slot in eight
        // could be recovered across this assignment at build time.
        map.merge_angles = saved > candidates / 8;
        // A private layout renumbers even real atoms. Save the global
        // force destinations before replacing any coordinate index.
        if !real || list.local {
            map.owners
                .extend(map.edges.iter().map(|&id| list.owners[id as usize] as u32));
        }
        map.offsets.push(map.groups.len());
        if list.local {
            s.images.reindex(list, rows, &mut map.edges);
        }
        // Eight centers share a weight tile when the main per-site
        // working data fit in three quarters of a 1 MiB L2. Estimate ordinary
        // geometry, radial derivatives, angular values and derivatives,
        // harmonics, moments and adjoints. Never depend on observation
        // flags or retained capacity from earlier worker assignments.
        let stride = d.components().next_multiple_of(8);
        let vectors = blocks * (d.radial_basis + 5)
            + angular_blocks * (2 * d.angular + stride)
            + 2 * d.angular.div_ceil(8) * stride;
        let count = map.centers.iter().map(Vec::len).max().unwrap_or(0);
        map.batch_eight = count >= 8 && vectors <= 768 * 1024 / (8 * size_of::<V>());
        let sites = if map.batch_eight {
            let width = d.descriptors().next_multiple_of(8);
            s.columns.resize(width, ZERO);
            s.column_gradient.resize(width, ZERO);
            8
        } else {
            count.min(3)
        };
        s.across.prepare(map, list, d, &mut s.costs, center);
        for s in &mut s.sites[..sites] {
            let d = self.model.dim;
            let angular_slots = angular_blocks * d.angular;
            // A new species can split a row into more groups without
            // increasing its packet count. There is always at least one
            // species, so this also detects an uninitialized site.
            if blocks <= s.packets.len()
                && angular_slots <= s.angular.len()
                && nt <= s.packet_counts.len()
            {
                continue;
            }
            if d.angular > MAX_DIRECT_CHANNELS {
                s.basis.resize(2 * d.angular_basis, ZERO);
            }
            s.basis_sums.resize(d.radial_basis, ZERO);
            s.packets.resize(
                blocks,
                Packet {
                    unit: [ZERO; 3],
                    inverse: ZERO,
                },
            );
            s.delta.resize(blocks, [ZERO; 3]);
            s.distances.resize(blocks, ZERO);
            s.angular_mask.resize(blocks, 0);
            s.packet_counts.resize(nt, 0);
            s.repulsion.resize(blocks, ZERO);
            s.radial_derivative.resize(blocks * d.radial_basis, ZERO);
            s.angular.resize(angular_slots, ZERO);
            s.angular_derivative.resize(angular_slots, ZERO);
            // Zero-padding the harmonic dimension lets the reverse pass
            // multiply complete 8-wide tiles even at odd degrees.
            let panels = d.angular.div_ceil(8);
            s.harmonics.resize(angular_blocks * stride, ZERO);
            s.moments.resize(panels * stride, ZERO);
            s.panel.resize(stride, ZERO);
            s.adjoints.resize(panels * stride, [0.; 8]);
            s.q.resize(d.descriptors().next_multiple_of(8), 0.);
            s.gradient.resize(s.q.len(), 0.);
        }
    }

    fn compute<const E: bool, const W: bool>(
        &self,
        list: &Neighbors,
        positions: &[crate::Vec3],
        _rows: std::ops::Range<usize>,
        scratch: &mut Scratch,
        out: &mut Accumulator,
    ) {
        #[cfg(feature = "profile")]
        {
            out.profile.packet_width = 8;
        }
        // SAFETY: this kernel can be constructed only with an Avx512 token.
        unsafe {
            self.run::<E, W>(list, positions, scratch, out);
        }
        #[cfg(feature = "profile")]
        {
            out.profile.radial_slots = 8 * out.profile.packets;
            out.profile.angular_slots = 8 * out.profile.angular_packets;
        }
    }
}

// State for the cutoff-weighted Chebyshev recurrence. The initial
// previous and current terms have orders zero and one.
struct Chebyshev {
    prev: V,
    dprev: V,
    cur: V,
    dcur: V,
    two_x: V,
    two_dx: V,
}

impl Chebyshev {
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn new(expansion: &Expansion, r: V, mask: u8) -> Self {
        let v = _mm512_set1_pd;
        let inv = v(expansion.inverse);
        let t = _mm512_maskz_mul_pd(mask, inv, r);
        let (fc, dfc) = cutoff(t);
        let fc = _mm512_maskz_mov_pd(mask, fc);
        let dfc = _mm512_maskz_mul_pd(mask, dfc, inv);
        let a = _mm512_sub_pd(t, v(1.));
        let x = _mm512_fmadd_pd(_mm512_add_pd(a, a), a, v(-1.));
        let dx = _mm512_mul_pd(v(4. * expansion.inverse), a);
        let two_x = _mm512_add_pd(x, x);
        let two_dx = _mm512_add_pd(dx, dx);
        // After normalization at setup, each basis function is f_c T_k.
        // It satisfies the same recurrence as T_k. Differentiate alongside it.
        Self {
            prev: fc,
            dprev: dfc,
            cur: _mm512_mul_pd(x, fc),
            dcur: _mm512_fmadd_pd(x, dfc, _mm512_mul_pd(dx, fc)),
            two_x,
            two_dx,
        }
    }

    // Consume this order (starting at one) and form the next.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn advance(&mut self) -> (V, V) {
        let Self {
            prev,
            dprev,
            cur,
            dcur,
            two_x,
            two_dx,
        } = *self;
        self.prev = cur;
        self.dprev = dcur;
        // Only one FMA on the chain of current derivatives.
        self.dcur = _mm512_fmadd_pd(two_x, dcur, _mm512_fmsub_pd(two_dx, cur, dprev));
        self.cur = _mm512_fmsub_pd(two_x, cur, prev);
        (cur, dcur)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn basis<const SUM: bool>(expansion: &Expansion, r: V, mask: u8, f: &mut [V], df: &mut [V]) {
    let mut series = Chebyshev::new(expansion, r, mask);
    let (fc, dfc) = (series.prev, series.dprev);
    let (b0, rest) = f.split_first_mut().unwrap();
    let (db0, deriv) = df.split_first_mut().unwrap();
    *b0 = if SUM { _mm512_add_pd(*b0, fc) } else { fc };
    *db0 = dfc;
    let mut next = |y: &mut V, dy: &mut V| {
        let (cur, dcur) = series.advance();
        *y = if SUM { _mm512_add_pd(*y, cur) } else { cur };
        *dy = dcur;
    };
    // Amortize loop control over four orders, preserving arbitrary tails.
    let (blocks, rest) = rest.as_chunks_mut::<4>();
    let (dblocks, deriv) = deriv.as_chunks_mut::<4>();
    for (q, d) in blocks.iter_mut().zip(dblocks) {
        for i in 0..4 {
            next(&mut q[i], &mut d[i]);
        }
    }
    for (q, d) in rest.iter_mut().zip(deriv) {
        next(q, d);
    }
}

// Ten channels use twenty accumulators, leaving twelve ZMM registers
// for the recurrence, weights and temporaries.
const MAX_DIRECT_CHANNELS: usize = 10;

// Direct projection needs no basis buffer. Consume each polynomial
// and its derivative in order, updating all channels together.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn project_angular<const A: usize>(
    expansion: &Expansion,
    r: V,
    mask: u8,
    g: &mut [V],
    dg: &mut [V],
) {
    let mut series = Chebyshev::new(expansion, r, mask);
    let (fc, dfc) = (series.prev, series.dprev);
    debug_assert_eq!(expansion.channels, A);
    let mut acc = [ZERO; A];
    let mut deriv = [ZERO; A];
    let (first, rows) = expansion
        .coefficients
        .as_chunks::<A>()
        .0
        .split_first()
        .unwrap();
    for q in 0..A {
        let c = _mm512_set1_pd(first[q]);
        acc[q] = _mm512_fmadd_pd(c, fc, ZERO);
        deriv[q] = _mm512_fmadd_pd(c, dfc, ZERO);
    }
    let mut step = |row: &[f64; A]| {
        let (cur, dcur) = series.advance();
        for q in 0..A {
            let c = _mm512_set1_pd(row[q]);
            acc[q] = _mm512_fmadd_pd(c, cur, acc[q]);
            deriv[q] = _mm512_fmadd_pd(c, dcur, deriv[q]);
        }
    };
    let (blocks, rows) = rows.as_chunks::<4>();
    for block in blocks {
        for row in block {
            step(row);
        }
    }
    for row in rows {
        step(row);
    }
    g.copy_from_slice(&acc);
    dg.copy_from_slice(&deriv);
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn sum_angular(pair: &Expansion, r: V, mask: u8, g: &mut [V], dg: &mut [V], work: &mut [V]) {
    let na = pair.channels;
    match na {
        1 => project_angular::<1>(pair, r, mask, g, dg),
        2 => project_angular::<2>(pair, r, mask, g, dg),
        3 => project_angular::<3>(pair, r, mask, g, dg),
        4 => project_angular::<4>(pair, r, mask, g, dg),
        5 => project_angular::<5>(pair, r, mask, g, dg),
        6 => project_angular::<6>(pair, r, mask, g, dg),
        7 => project_angular::<7>(pair, r, mask, g, dg),
        8 => project_angular::<8>(pair, r, mask, g, dg),
        9 => project_angular::<9>(pair, r, mask, g, dg),
        MAX_DIRECT_CHANNELS => project_angular::<MAX_DIRECT_CHANNELS>(pair, r, mask, g, dg),
        _ => tiled_angular(pair, r, mask, g, dg, work),
    }
}

// Reuse the expanded basis for every tile in a wider projection.
// Isolate this loop so inlining stays available for the tile tails.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn tiled_angular(pair: &Expansion, r: V, mask: u8, g: &mut [V], dg: &mut [V], work: &mut [V]) {
    let na = pair.channels;
    let (f, df) = work.split_at_mut(work.len() / 2);
    basis::<false>(pair, r, mask, f, df);
    let mut at = 0;
    // Fuse the remaining channels into one (possibly short) tile.
    // Each basis vector and derivative is then read once per tile.
    macro_rules! tile {
        ($n:literal) => {{
            let rows = pair
                .coefficients
                .chunks_exact(na)
                .map(|w| w[at..].first_chunk::<$n>().unwrap());
            let (values, derivatives) = linear(f, df, rows);
            g[at..at + $n].copy_from_slice(&values);
            dg[at..at + $n].copy_from_slice(&derivatives);
        }};
    }
    while at + 8 <= na {
        tile!(8);
        at += 8;
    }
    match na - at {
        0 => {}
        1 => tile!(1),
        2 => tile!(2),
        3 => tile!(3),
        4 => tile!(4),
        5 => tile!(5),
        6 => tile!(6),
        7 => tile!(7),
        _ => unreachable!(),
    }
}

impl Wide {
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn run<const E: bool, const W: bool>(
        &self,
        list: &Neighbors,
        positions: &[crate::Vec3],
        s: &mut Scratch,
        out: &mut Accumulator,
    ) {
        let Scratch {
            images,
            layout,
            sites,
            columns,
            column_gradient,
            across,
            ..
        } = s;
        if E {
            out.energy += layout.isolated_energy;
        }
        let coords = images.positions(list, positions);
        let d = self.model.dim;
        if !across.is_empty() {
            across.run::<E, W>(
                &self.model,
                coords,
                if list.local { layout.first } else { 0 },
                columns,
                column_gradient,
                out,
            );
        }
        for (net, centers) in self.model.networks.iter().zip(&layout.centers) {
            let mut ids = centers.as_slice();
            while !ids.is_empty() {
                let size = if layout.batch_eight && ids.len() >= 8 {
                    8
                } else {
                    ids.len().min(3)
                };
                let (batch, rest) = ids.split_at(size);
                // For short final tiles use the eight sites as the SIMD
                // lanes. Each extra channel costs eight accumulators.
                let share_tail = size == 8 && d.l_max != 0 && (1..=3).contains(&(d.angular % 8));
                for (&id, slot) in batch.iter().zip(sites.iter_mut()) {
                    self.input::<E, W>(list, coords, layout, (id, slot), out, share_tail);
                }
                #[cfg(feature = "profile")]
                {
                    out.profile.batches += 1;
                }
                if share_tail {
                    start_site!(tail);
                    shared_invariants::<false>(d, sites, &[]);
                    charge_site!(out.profile.invariants, tail);
                }
                start_site!(network);
                let [a, b, c, ..] = sites;
                let e = match size {
                    8 => net.evaluate_eight::<E>(
                        sites
                            .each_mut()
                            .map(|slot| (slot.q.as_slice(), slot.gradient.as_mut_slice())),
                        columns,
                        column_gradient,
                    ),
                    3 => net.evaluate::<E, 3>(
                        [&a.q, &b.q, &c.q],
                        [&mut a.gradient, &mut b.gradient, &mut c.gradient],
                    ),
                    2 => net.evaluate::<E, 2>([&a.q, &b.q], [&mut a.gradient, &mut b.gradient]),
                    _ => net.evaluate::<E, 1>([&a.q], [&mut a.gradient]),
                };
                if E {
                    out.energy += e;
                }
                charge_site!(out.profile.network, network);
                if share_tail {
                    start_site!(tail);
                    shared_invariants::<true>(d, sites, column_gradient);
                    charge_site!(out.profile.invariants, tail);
                }
                for (&id, slot) in batch.iter().zip(sites.iter_mut()).rev() {
                    self.output::<W>(layout, id, slot, out, share_tail);
                }
                ids = rest;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn input<const E: bool, const W: bool>(
        &self,
        list: &Neighbors,
        coords: &[Point],
        map: &Layout,
        (i, s): (usize, &mut Site),
        out: &mut Accumulator,
        share_tail: bool,
    ) {
        start_site!(forward);
        let angles = if map.merge_angles {
            self.forward::<E, W, true>(list, coords, map, i, s, out)
        } else {
            self.forward::<E, W, false>(list, coords, map, i, s, out)
        };
        start_site!(moments_time);
        let d = self.model.dim;

        let nc = d.components().next_multiple_of(8);
        if nc != 0 {
            let na = d.angular;
            for (tile, dst) in s.moments.chunks_exact_mut(nc).enumerate() {
                let from = 8 * tile;
                let w = &s.angular[..angles * na];
                let h = &s.harmonics[..angles * nc];
                // The shared path sums eight components together.
                // Regular tiles use at most 16 channel-component sums.
                match (na - from).min(8) {
                    1 if share_tail => component_sums::<1>(w, na, from, h, &mut s.panel[..nc]),
                    2 if share_tail => component_sums::<2>(w, na, from, h, &mut s.panel[..nc]),
                    3 if share_tail => component_sums::<3>(w, na, from, h, &mut s.panel[..nc]),
                    1 => moments::<1, 8>(w, na, from, h, dst),
                    2 => moments::<2, 8>(w, na, from, h, dst),
                    3 => moments::<3, 5>(w, na, from, h, dst),
                    4 => moments::<4, 4>(w, na, from, h, dst),
                    5 => moments::<5, 3>(w, na, from, h, dst),
                    6 => moments::<6, 2>(w, na, from, h, dst),
                    7 => moments::<7, 2>(w, na, from, h, dst),
                    _ => moments::<8, 2>(w, na, from, h, dst),
                }
            }
            if list.has_corrections() {
                // A single angular neighbor gives rotationally invariant
                // descriptors, so dU/d(direction) vanishes exactly.
                let scale = _mm512_set1_pd(if s.contact_lanes == 1 {
                    0.
                } else {
                    super::CONTACT_SCALE
                });
                for x in &mut s.angular[..angles * na] {
                    *x = _mm512_mul_pd(*x, scale);
                }
            }
        }
        charge_site!(out.profile.moments, moments_time);
        charge_site!(out.profile.forward, forward);
        start_site!(angular_time);
        invariants::<false>(d, s, share_tail);
        charge_site!(out.profile.invariants, angular_time);
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn output<const W: bool>(
        &self,
        map: &Layout,
        i: usize,
        s: &mut Site,
        out: &mut Accumulator,
        share_tail: bool,
    ) {
        start_site!(angular_time);
        invariants::<true>(self.model.dim, s, share_tail);
        charge_site!(out.profile.invariants, angular_time);
        start_site!(backward);
        if map.merge_angles {
            self.backward::<W, true>(map, i, s, out)
        } else {
            self.backward::<W, false>(map, i, s, out)
        };
        charge_site!(out.profile.backward, backward);
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn forward<const E: bool, const W: bool, const JOIN: bool>(
        &self,
        list: &Neighbors,
        coords: &[Point],
        map: &Layout,
        i: usize,
        s: &mut Site,
        out: &mut Accumulator,
    ) -> usize {
        let d = self.model.dim;
        let (nr, br, na, nc) = (
            d.radial,
            d.radial_basis,
            d.angular,
            d.components().next_multiple_of(8),
        );
        let v = _mm512_set1_pd;
        let center = &coords[if list.local { i - map.first } else { i }];
        let (x, y, z) = (v(center.0[0]), v(center.0[1]), v(center.0[2]));
        let mut packets = 0;
        let mut angles = 0;
        let mut prev = NO_PACKET;
        s.contact_lanes = 0;
        if JOIN {
            s.joined = [NO_PACKET; 2];
        }
        s.q[..nr].fill(0.);
        for (t, group) in map.group(i).iter().enumerate() {
            let pair = &self.model.pairs[group.pair];

            // Issue independent distance operations before consuming any
            // of them. Padded lanes have infinite r and zero reciprocal,
            // so all three physical cutoff masks naturally exclude them.
            let first = packets;
            for chunk in map.edges[group.start..group.end].chunks(8) {
                let mask = ((1u16 << chunk.len()) - 1) as u8;
                // SAFETY: this permutation covers only live row IDs. When
                // local, reindex() mapped each ID into this worker's table.
                // A nonempty packet implies at least one such coordinate.
                let [qx, qy, qz] = unsafe { crate::avx512::gather(coords, chunk) };
                let delta = [
                    _mm512_sub_pd(qx, x),
                    _mm512_sub_pd(qy, y),
                    _mm512_sub_pd(qz, z),
                ];
                if list.has_corrections() {
                    let (d, r, packet) = repair_geometry(list, i, chunk, delta);
                    s.distances[packets] = r;
                    if W {
                        s.delta[packets] = d;
                    }
                    s.contact_lanes +=
                        _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, v(pair.angular.cutoff)).count_ones();
                    s.packets[packets] = packet;
                    packets += 1;
                    continue;
                }
                let [dx, dy, dz] = delta;
                let r2 = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                    _mm512_mul_pd(dz, dz),
                );
                let r = _mm512_sqrt_pd(_mm512_mask_mov_pd(v(f64::INFINITY), mask, r2));
                let inverse = _mm512_div_pd(v(1.), r);
                let unit = delta.map(|x| _mm512_mul_pd(x, inverse));
                s.distances[packets] = r;
                if W {
                    s.delta[packets] = delta;
                }
                s.packets[packets] = Packet { unit, inverse };
                packets += 1;
            }
            // The final packets often hold only the outer skin.
            // Reclaim their slots for the next group. The reverse pass
            // truncates the matching owner range to this same prefix.
            while packets > first
                && _mm512_cmp_pd_mask::<_CMP_LT_OQ>(s.distances[packets - 1], v(pair.radius)) == 0
            {
                packets -= 1;
                #[cfg(feature = "profile")]
                {
                    out.profile.skipped_packets += 1;
                }
            }
            s.packet_counts[t] = packets - first;
            if first == packets {
                continue;
            }
            for packet in first..packets {
                let unit = s.packets[packet].unit;
                let r = s.distances[packet];
                let mr = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, v(pair.radial.cutoff));
                let ma = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, v(pair.angular.cutoff));
                if let Some(zbl) = &pair.zbl {
                    s.repulsion[packet] = repel::<E>(zbl, r, out);
                }
                let angular = ma != 0 && nc != 0;
                #[cfg(feature = "profile")]
                {
                    out.profile.packets += 1;
                    out.profile.radial_lanes += mr.count_ones() as usize;
                    if angular {
                        out.profile.angular_packets += 1;
                        out.profile.angular_lanes += ma.count_ones() as usize;
                    }
                }
                s.angular_mask[packet] = if angular { ma } else { 0 };
                let df = &mut s.radial_derivative[packet * br..(packet + 1) * br];
                // The first retained packet assigns every basis lane,
                // even if only angular or ZBL interactions are active.
                // Empty groups skip projection and never read the sums.
                if packet == first {
                    basis::<false>(&pair.radial, r, mr, &mut s.basis_sums[..br], df);
                } else {
                    basis::<true>(&pair.radial, r, mr, &mut s.basis_sums[..br], df);
                }
                if angular {
                    // Evaluate each species with its own cutoff and
                    // expansion before testing the masks for a merge.
                    let start = angles * na;
                    let row = start..start + na;
                    sum_angular(
                        &pair.angular,
                        r,
                        ma,
                        &mut s.angular[row.clone()],
                        &mut s.angular_derivative[row],
                        &mut s.basis,
                    );
                    // On success, overwrite the previous harmonics
                    // with a single combined set. Its moment and
                    // derivative passes now see just one packet.
                    let unit = if JOIN
                        && prev != NO_PACKET
                        && ma.reverse_bits() & s.angular_mask[prev] == 0
                    {
                        angles -= 1;
                        #[cfg(feature = "profile")]
                        {
                            out.profile.angular_packets -= 1;
                            out.profile.joined_packets += 1;
                        }
                        merge_projection(s, prev, packet, angles, na);
                        std::array::from_fn(|k| merge_lanes(s.packets[prev].unit[k], unit[k], ma))
                    } else {
                        unit
                    };
                    prev = if JOIN && s.joined[0] == NO_PACKET {
                        packet
                    } else {
                        NO_PACKET
                    };
                    let harmonics_out = &mut s.harmonics[angles * nc..(angles + 1) * nc];
                    harmonics(unit, d.l_max, harmonics_out);
                    angles += 1;
                }
            }
            let mut sums = [0.; MAX_BASIS];
            let (blocks, tail) = s.basis_sums[..br].as_chunks::<8>();
            for (input, total) in blocks.iter().zip(sums.as_chunks_mut::<8>().0) {
                *total = lanes(horizontal(*input));
            }
            for (v, &input) in sums[br - tail.len()..].iter_mut().zip(tail) {
                *v = _mm512_reduce_add_pd(input);
            }
            project(&self.radial[group.pair].columns, &sums[..br], &mut s.q);
        }
        angles
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn backward<const W: bool, const JOIN: bool>(
        &self,
        map: &Layout,
        i: usize,
        s: &mut Site,
        out: &mut Accumulator,
    ) {
        let d = self.model.dim;
        let (nr, br, na, nc) = (
            d.radial,
            d.radial_basis,
            d.angular,
            d.components().next_multiple_of(8),
        );
        let mut center = [ZERO; 3];
        let mut virial = [[ZERO; 3]; 3];
        let mut packet = 0;
        let mut angle = 0;
        let owners = if map.owners.is_empty() {
            &map.edges
        } else {
            &map.owners
        };
        for (t, group) in map.group(i).iter().enumerate() {
            let pair = &self.model.pairs[group.pair];
            if s.packet_counts[t] == 0 {
                continue;
            }
            let mut coeff = [0.; MAX_BASIS];
            project(&self.radial[group.pair].rows, &s.gradient[..nr], &mut coeff);
            for chunk in owners[group.start..group.end]
                .chunks(8)
                .take(s.packet_counts[t])
            {
                let edge = s.packets[packet];
                let mut radial = if pair.zbl.is_some() {
                    s.repulsion[packet]
                } else {
                    ZERO
                };
                let dr = &s.radial_derivative[packet * br..(packet + 1) * br];
                for (&c, &df) in coeff.iter().zip(dr) {
                    radial = _mm512_fmadd_pd(_mm512_set1_pd(c), df, radial);
                }
                let mut tangent = [ZERO; 3];
                let mask = s.angular_mask[packet];
                if mask != 0 {
                    if JOIN && packet == s.joined[1] {
                        // The first packet left our angular
                        // contribution in the panel. Undo its lane
                        // reversal before adding it to this species.
                        radial = _mm512_add_pd(radial, right_lanes(s.panel[0], mask));
                        tangent = std::array::from_fn(|k| right_lanes(s.panel[1 + k], mask));
                    } else {
                        let join = JOIN && packet == s.joined[0];
                        let mut geometry = edge;
                        let mut base = radial;
                        if join {
                            let p = s.joined[1];
                            let other = s.packets[p];
                            let m = s.angular_mask[p];
                            geometry.unit = std::array::from_fn(|k| {
                                merge_lanes(edge.unit[k], other.unit[k], m)
                            });
                            geometry.inverse = merge_lanes(edge.inverse, other.inverse, m);
                            // Split the angular contribution before
                            // adding it to either radial contribution.
                            base = ZERO;
                        }
                        let y = &s.harmonics[angle * nc..(angle + 1) * nc];
                        let start = angle * na;
                        let ga = &s.angular[start..start + na];
                        let dga = &s.angular_derivative[start..start + na];
                        let update = contract(y, ga, dga, &s.adjoints, base, &mut s.panel);
                        tangent =
                            angular_gradient(geometry.unit, geometry.inverse, y, &s.panel, d.l_max);
                        angle += 1;
                        if join {
                            // The panel has at least eight entries
                            // when angular channels are active. It
                            // stays idle until the next angular mask.
                            s.panel[0] = update;
                            s.panel[1..4].copy_from_slice(&tangent);
                            tangent = tangent.map(|v| _mm512_maskz_mov_pd(mask, v));
                            radial = _mm512_mask_add_pd(radial, mask, radial, update);
                        } else {
                            radial = update;
                        }
                    }
                }
                let force: [V; 3] =
                    std::array::from_fn(|k| _mm512_fmadd_pd(edge.unit[k], radial, tangent[k]));
                for (c, f) in center.iter_mut().zip(force) {
                    *c = _mm512_add_pd(*c, f);
                }
                if W {
                    for (row, r) in virial.iter_mut().zip(s.delta[packet]) {
                        for (w, f) in row.iter_mut().zip(force) {
                            *w = _mm512_fnmadd_pd(r, f, *w);
                        }
                    }
                }
                packet += 1;
                let [fx, fy, fz] = force.map(lanes);
                // Distinct images can map to the same owner. Apply
                // each lane in turn so none of those updates is lost.
                for (lane, &id) in chunk.iter().enumerate() {
                    let f = &mut out.force[id as usize];
                    f[0] -= fx[lane];
                    f[1] -= fy[lane];
                    f[2] -= fz[lane];
                }
            }
        }
        for (c, f) in out.force[i].iter_mut().zip(center) {
            *c += _mm512_reduce_add_pd(f);
        }
        if W {
            for (row, sums) in out.virial.iter_mut().zip(virial) {
                for (v, w) in row.iter_mut().zip(sums) {
                    *v += _mm512_reduce_add_pd(w);
                }
            }
        }
    }
}

// Reuse each pair of radial values for a tile of spherical components.
// Independent accumulators keep several FMA chains in flight.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn contract(
    y: &[V],
    ga: &[V],
    dga: &[V],
    weights: &[[f64; 8]],
    mut radial: V,
    derivative: &mut [V],
) -> V {
    let stride = ga.len().next_multiple_of(8);
    debug_assert_eq!(ga.len(), dga.len());
    debug_assert_eq!(derivative.len(), y.len());
    debug_assert_eq!(weights.len(), y.len() / 8 * stride);
    for ((tile, weights), deriv) in y
        .as_chunks::<8>()
        .0
        .iter()
        .zip(weights.chunks_exact(stride))
        .zip(derivative.as_chunks_mut::<8>().0)
    {
        let (au, ar) = linear(ga, dga, weights.iter());
        *deriv = au;
        for i in 0..8 {
            radial = _mm512_fmadd_pd(tile[i], ar[i], radial);
        }
    }
    radial
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn linear<'a, const N: usize>(
    ga: &[V],
    dga: &[V],
    rows: impl Iterator<Item = &'a [f64; N]>,
) -> ([V; N], [V; N]) {
    let mut ar = [ZERO; N];
    let mut au = [ZERO; N];
    for ((&g, &dg), w) in ga.iter().zip(dga).zip(rows) {
        for i in 0..N {
            let weight = _mm512_set1_pd(w[i]);
            ar[i] = _mm512_fmadd_pd(weight, dg, ar[i]);
            au[i] = _mm512_fmadd_pd(weight, g, au[i]);
        }
    }
    (au, ar)
}

/// A short final tile runs once per remaining channel across eight sites.
/// Store each channel's transposed moments in a different site's unused
/// last tile. The reverse pass needs them after the network evaluation.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn shared_invariants<const BACK: bool>(
    d: super::Dimensions,
    sites: &mut [Site; 8],
    gradient: &[V],
) {
    let width = d.angular % 8;
    debug_assert!((1..=3).contains(&width));
    let nc = d.components().next_multiple_of(8);
    let tile = d.angular / 8 * nc;
    let mut buffer = [[0.; 8]; super::model::MAX_L + 6];
    let count = d.l_max + d.extra.iter().filter(|&&b| b).count();
    let bands = &mut buffer[..count];
    for lane in 0..width {
        let n = d.angular - width + lane;
        let index = |band| d.radial + n + band * d.angular;
        if BACK {
            for (l, band) in bands.iter_mut().enumerate() {
                *band = lanes(gradient[index(l)]);
            }
        } else {
            for offset in (0..nc).step_by(8) {
                let block = std::array::from_fn(|j| sites[j].panel[offset + lane]);
                sites[lane].moments[tile + offset..tile + offset + 8]
                    .copy_from_slice(&transpose(block));
            }
        }

        let s = &mut sites[lane];
        invariant_tile::<BACK>(
            d,
            &s.moments[tile..],
            if BACK { &mut s.panel } else { &mut [] },
            bands.as_flattened_mut(),
            8,
            8,
        );
        if BACK {
            for k in 0..nc / 8 {
                let dst = k * d.angular.next_multiple_of(8) + n;
                let block = sites[lane].panel.as_chunks::<8>().0[k];
                for (s, x) in sites.iter_mut().zip(transpose(block)) {
                    s.adjoints[dst] = lanes(x);
                }
            }
        } else {
            for (l, band) in bands.iter().enumerate() {
                for (s, &x) in sites.iter_mut().zip(band) {
                    s.q[index(l)] = x;
                }
            }
        }
    }
}

// Read or write one band at a time. In the regular layout q advances
// by the number of angular channels. For a shared tile its stride is
// eight sites. Only the reverse pass needs a derivative buffer g.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
#[inline]
fn invariant_tile<const BACK: bool>(
    d: super::Dimensions,
    m: &[V],
    g: &mut [V],
    q: &mut [f64],
    stride: usize,
    width: usize,
) {
    let mut slot = 0;
    let mask = ((1u16 << width) - 1) as u8;
    let read = |data: &[f64], slot| {
        let from = &data[slot..slot + width];
        // SAFETY: the mask covers exactly the in-bounds slice.
        unsafe { _mm512_maskz_loadu_pd(mask, from.as_ptr()) }
    };
    let write = |data: &mut [f64], slot, value| {
        let to = &mut data[slot..slot + width];
        // SAFETY: the mask covers exactly the exclusive slice.
        unsafe {
            _mm512_mask_storeu_pd(to.as_mut_ptr(), mask, value);
        }
    };
    // A degree-l band has a fixed 2l+1 components. Expose that
    // trip count without specializing on the fitted model's l_max.
    macro_rules! powers {
        ($($l:literal),*) => {
            $(if d.l_max >= $l {
                let band = $l * $l - 1..$l * ($l + 2);
                if BACK {
                    let v = read(q, slot);
                    let factor = _mm512_add_pd(v, v);
                    for (a, &y) in g[band.clone()].iter_mut().zip(&m[band]) {
                        *a = _mm512_mul_pd(factor, y);
                    }
                } else {
                    let mut sum = ZERO;
                    for &y in &m[band] {
                        sum = _mm512_fmadd_pd(y, y, sum);
                    }
                    write(q, slot, sum);
                }
                slot += stride;
            })*
        };
    }
    const {
        assert!(super::model::MAX_L == 8);
    }
    powers!(1, 2, 3, 4, 5, 6, 7, 8);
    for (which, &on) in d.extra.iter().enumerate() {
        if on {
            let scale = if BACK { read(q, slot) } else { ZERO };
            let value = extra::<BACK>(which, m, g, scale);
            if !BACK {
                write(q, slot, value);
            }
            slot += stride;
        }
    }
}

// In a regular tile each lane carries a different angular channel.
// The reverse sweep transposes the adjoint back to contiguous components.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn invariants<const BACK: bool>(d: super::Dimensions, s: &mut Site, share_tail: bool) {
    let nc = d.components().next_multiple_of(8);
    if nc == 0 {
        return;
    }
    let g = &mut s.panel;
    let q = if BACK { &mut s.gradient } else { &mut s.q };
    let end = s.moments.len() - usize::from(share_tail) * nc;
    for (tile, m) in s.moments[..end].chunks_exact(nc).enumerate() {
        let n = tile * 8;
        let width = (d.angular - n).min(8);
        invariant_tile::<BACK>(
            d,
            m,
            if BACK { g } else { &mut [] },
            &mut q[d.radial + n..],
            d.angular,
            width,
        );
        if BACK {
            for (k, t) in g.as_chunks::<8>().0.iter().enumerate() {
                let start = k * d.angular.next_multiple_of(8) + n;
                if width == 1 {
                    // Only the first channel is consumed. Avoid an
                    // entire transpose and seven unused stores.
                    s.adjoints[start] = t.map(|x| lanes(x)[0]);
                    continue;
                }
                let entries = transpose(*t);
                for (q, v) in s.adjoints[start..start + 8].iter_mut().zip(entries) {
                    *q = lanes(v);
                }
            }
        }
    }
}

// Reduce neighbors for each of the A channels into vectors of eight
// consecutive components, ready to transpose across sites.
// This part of the reverse workspace is idle until the network finishes.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn component_sums<const A: usize>(w: &[V], stride: usize, from: usize, h: &[V], dst: &mut [V]) {
    // Eight live component sums per channel. Even the shortest last
    // block has three components (l(l+2) mod 8 is 0, 3 or 7), so we
    // leave the zero padding needed for the adjoint transpose intact.
    const {
        assert!(A >= 1 && A <= 3);
    }
    let n = dst.len();
    for (i, d) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let tile = accumulate::<A, 8>(w, stride, from, h, n, i * 8);
        for (k, dst) in d[..A].iter_mut().enumerate() {
            // Index through the borrowed tile. Array::map here makes
            // LLVM 20 copy the whole tile for each remaining channel.
            *dst = horizontal(std::array::from_fn(|i| tile[i][k]));
        }
    }
}

// Sum over packets in registers. Each tile covers A channels and
// C spherical components. Horizontal reduction then changes the SIMD
// axis from neighbors to channels for the rotation invariants.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn moments<const A: usize, const C: usize>(
    w: &[V],
    stride: usize,
    from: usize,
    h: &[V],
    dst: &mut [V],
) {
    let n = dst.len();
    let (tiles, tail) = dst.as_chunks_mut::<C>();
    for (i, d) in tiles.iter_mut().enumerate() {
        moment_tile::<A, C>(w, stride, from, h, n, i * C, d);
    }
    for (i, d) in tail.iter_mut().enumerate() {
        moment_tile::<A, 1>(
            w,
            stride,
            from,
            h,
            n,
            tiles.len() * C + i,
            std::array::from_mut(d),
        );
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn moment_tile<const A: usize, const C: usize>(
    w: &[V],
    stride: usize,
    from: usize,
    h: &[V],
    n: usize,
    index: usize,
    dst: &mut [V; C],
) {
    let tile = accumulate::<A, C>(w, stride, from, h, n, index);
    for i in 0..C {
        dst[i] = if A == 1 {
            _mm512_set1_pd(_mm512_reduce_add_pd(tile[i][0]))
        } else {
            horizontal(std::array::from_fn(
                |j| if j < A { tile[i][j] } else { ZERO },
            ))
        };
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn accumulate<const A: usize, const C: usize>(
    w: &[V],
    stride: usize,
    from: usize,
    h: &[V],
    n: usize,
    index: usize,
) -> [[V; A]; C] {
    let mut tile = [[ZERO; A]; C];
    for (weight, component) in w.chunks_exact(stride).zip(h.chunks_exact(n)) {
        let v = &weight[from..from + A];
        let y = &component[index..index + C];
        for i in 0..C {
            for j in 0..A {
                tile[i][j] = _mm512_fmadd_pd(v[j], y[i], tile[i][j]);
            }
        }
    }
    tile
}

// Choose the high end of a packed register for the second
// angular mask. The two sets of occupied lanes must be disjoint.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn merge_lanes(left: V, right: V, mask: u8) -> V {
    let order = _mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    _mm512_mask_permutexvar_pd(left, mask.reverse_bits(), order, right)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn right_lanes(combined: V, mask: u8) -> V {
    let order = _mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    _mm512_maskz_permutexvar_pd(mask, order, combined)
}

// Avoid duplicating the optional lane merge in the large forward sweep
// when the compiler puts these functions in the same codegen unit.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn merge_projection(s: &mut Site, left: usize, right: usize, angle: usize, na: usize) {
    let m = s.angular_mask[right];
    debug_assert_eq!(m.reverse_bits() & s.angular_mask[left], 0);
    s.joined = [left, right];
    for buf in [&mut s.angular, &mut s.angular_derivative] {
        let (a, b) = buf[angle * na..(angle + 2) * na].split_at_mut(na);
        for (x, &y) in a.iter_mut().zip(b.iter()) {
            *x = merge_lanes(*x, y, m);
        }
    }
}

#[cfg(test)]
mod tests;

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn repel<const E: bool>(zbl: &super::parameters::Repulsion, r: V, out: &mut Accumulator) -> V {
    let v = _mm512_set1_pd;
    let mut dzbl = ZERO;
    let mut live = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, v(zbl.outer));
    if live != 0 {
        let mut deriv = [0.; 8];
        let distances = lanes(r);
        while live != 0 {
            let lane = live.trailing_zeros() as usize;
            live &= live - 1;
            let (u, du) = zbl.half_pair(distances[lane]);
            if E {
                out.energy += u;
            }
            deriv[lane] = du;
        }
        dzbl = vector(deriv);
    }
    dzbl
}
