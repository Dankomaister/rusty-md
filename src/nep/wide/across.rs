//! Pack rows with the same sequence of neighbor species across centers.
//! Every lane then stays on one environment, from the first displacement
//! through the reverse network and both components of the force.

use super::*;
use crate::nep::Dimensions;

// Only consider short rows with poor SIMD occupancy per species.
// These limits govern packing, never the number of neighbors evaluated.
const CAP: usize = 8;
const FILL: usize = 8;
type Key = [u8; CAP];

struct Batch {
    centers: [u32; 8],
    net: usize,
    end: usize,
    size: usize,
}

struct Column {
    pair: usize,
    ids: [u32; 8],
    owners: [u32; 8],
}

#[derive(Default)]
pub(super) struct Across {
    keys: Vec<(Key, usize)>,
    batches: Vec<Batch>,
    edges: Vec<Column>,
    work: Panels,
}

#[derive(Default)]
struct Panels {
    bonds: Vec<Derivative>,
    moments: Vec<V>,
    adjoints: Vec<V>,
    tangents: Vec<V>,
    basis: Vec<V>,
    radial: Vec<V>,
}

struct Derivative {
    delta: [V; 3],
    unit: [V; 3],
    inverse: V,
    zbl: V,
    dr: Vec<V>,
    active: bool,
    angular: bool,
    g: Vec<V>,
    dg: Vec<V>,
    harmonics: Vec<V>,
}

impl Across {
    pub(super) fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    pub(super) fn prepare(
        &mut self,
        map: &mut Layout,
        list: &Neighbors,
        d: Dimensions,
        costs: &mut [u64],
        center: u64,
    ) {
        self.batches.clear();
        self.edges.clear();
        let nt = map.centers.len();
        if !map.batch_eight
            || list.has_contacts()
            || nt > u8::MAX as usize
            || map.edges.len() > map.groups.len() * FILL
        {
            return;
        }
        // Rows with possible contacts keep the original edge path so
        // they can use exact differences if a contact becomes active.
        // On image lists we preserved global owners before remapping.
        let owners = if map.owners.is_empty() {
            &map.edges
        } else {
            &map.owners
        };
        let row = |i: usize| {
            let j = i - map.first;
            &map.groups[map.offsets[j]..map.offsets[j + 1]]
        };
        let mut longest = 0;
        for (net, ids) in map.centers.iter_mut().enumerate() {
            if ids.len() < 5 {
                continue;
            }
            // A zero marks the end. Equal keys share pair parameters at
            // every position, even when active cutoffs differ by lane.
            // Sort ties by the original center ID for reproducible sums.
            self.keys.clear();
            ids.retain(|&id| {
                let r = row(id);
                let mut key = [0u8; CAP];
                let mut n = 0;
                for g in r {
                    let end = n + (g.end - g.start);
                    if end > CAP {
                        return true;
                    }
                    key[n..end].fill((g.pair % nt + 1) as u8);
                    n = end;
                }
                // Each species can already use up to eight lanes of an
                // ordinary packet. Skip a move when it is over 3/4 full.
                if n > 6 * r.len() {
                    return true;
                }
                self.keys.push((key, id));
                false
            });
            self.keys.sort_unstable();
            for run in self.keys.chunk_by(|a, b| a.0 == b.0) {
                for chunk in run.chunks(8) {
                    let size = chunk.len();
                    // Use the ordinary path for half-full or smaller groups.
                    // Otherwise duplicate the last valid index and mask the
                    // surplus lanes in both the forward and reverse passes.
                    if size <= 4 {
                        ids.extend(chunk.iter().map(|t| t.1));
                        continue;
                    }
                    let batch: [(Key, usize); 8] = std::array::from_fn(|k| chunk[k.min(size - 1)]);
                    let centers = batch.map(|t| t.1 as u32);
                    let starts = batch.map(|t| row(t.1)[0].start);
                    for (n, &v) in batch[0].0.iter().take_while(|&&v| v > 0).enumerate() {
                        let pair = net * nt + usize::from(v) - 1;
                        self.edges.push(Column {
                            pair,
                            ids: starts.map(|x| map.edges[x + n]),
                            owners: starts.map(|x| owners[x + n]),
                        });
                        longest = longest.max(n + 1);
                    }
                    // Scale the previous per-row packet estimate by
                    // the number of columns per center. Equal keys have
                    // equal row and species counts. Keep each network's
                    // fixed cost, and never inflate the original estimate.
                    let groups = row(batch[0].1);
                    let count = groups.last().unwrap().end - groups[0].start;
                    let original = (size * groups.len()) as u64;
                    for &id in &centers[..size] {
                        let prior = &mut costs[id as usize - map.first];
                        *prior = (*prior).min(center + (*prior - center) * count as u64 / original);
                    }
                    self.batches.push(Batch {
                        size,
                        centers,
                        net,
                        end: self.edges.len(),
                    });
                }
            }
        }
        if longest == 0 {
            return;
        }
        let p = &mut self.work;
        let nc = d.components();
        p.moments.resize(d.angular * nc, ZERO);
        p.adjoints.resize(d.angular * nc, ZERO);
        p.tangents.resize(nc, ZERO);
        p.basis
            .resize(2 * d.angular_basis.max(d.radial_basis), ZERO);
        p.radial.resize(d.radial, ZERO);
        if p.bonds.len() < longest {
            p.bonds.resize_with(longest, || Derivative {
                delta: [ZERO; 3],
                unit: [ZERO; 3],
                inverse: ZERO,
                zbl: ZERO,
                dr: vec![ZERO; d.radial],
                active: false,
                angular: false,
                g: vec![ZERO; d.angular],
                dg: vec![ZERO; d.angular],
                harmonics: vec![ZERO; nc],
            });
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    pub(super) fn run<const E: bool, const W: bool>(
        &mut self,
        model: &Prepared<Dense>,
        coords: &[Point],
        first: usize,
        q: &mut [V],
        gradient: &mut [V],
        out: &mut Accumulator,
    ) {
        let d = model.dim;
        let p = &mut self.work;
        let mut start = 0;
        for b in &self.batches {
            let active = u8::MAX >> (8 - b.size);
            let edges = &self.edges[start..b.end];
            start = b.end;
            start_site!(forward);
            let centers = b.centers.map(|i| i - first as u32);
            // SAFETY: centers are live IDs in this assignment, with
            // the offset of this worker's coordinates subtracted.
            let center = unsafe { crate::avx512::gather(coords, &centers) };
            q.fill(ZERO);
            p.moments.fill(ZERO);
            for (edge, item) in edges.iter().zip(&mut p.bonds) {
                // SAFETY: each ID is copied from a valid row after
                // the worker-local coordinate conversion, if any.
                let xyz = unsafe { crate::avx512::gather(coords, &edge.ids) };
                let delta = std::array::from_fn(|j| _mm512_sub_pd(xyz[j], center[j]));
                let [x, y, z] = delta;
                let r = _mm512_sqrt_pd(_mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(x, x), _mm512_mul_pd(y, y)),
                    _mm512_mul_pd(z, z),
                ));
                let v = _mm512_set1_pd;
                let pair = &model.pairs[edge.pair];
                // A column can consist entirely of skin entries. Retest on
                // every step, including the independent range of ZBL.
                item.active = active & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, v(pair.radius)) != 0;
                if !item.active {
                    #[cfg(feature = "profile")]
                    {
                        out.profile.skipped_packets += 1;
                    }
                    continue;
                }
                item.inverse = _mm512_div_pd(v(1.), r);
                item.unit = delta.map(|x| _mm512_mul_pd(x, item.inverse));
                if W {
                    item.delta = delta;
                }
                let mr = active & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, v(pair.radial.cutoff));
                let ma = active & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, v(pair.angular.cutoff));
                item.zbl = if let Some(zbl) = &pair.zbl {
                    repel::<E>(zbl, _mm512_mask_mov_pd(v(f64::INFINITY), active, r), out)
                } else {
                    ZERO
                };
                sum_angular(
                    &pair.radial,
                    r,
                    mr,
                    &mut p.radial,
                    &mut item.dr,
                    &mut p.basis[..2 * d.radial_basis],
                );
                for (y, &x) in q.iter_mut().zip(&p.radial) {
                    *y = _mm512_add_pd(*y, x);
                }
                item.angular = ma != 0 && d.l_max > 0;
                #[cfg(feature = "profile")]
                {
                    out.profile.packets += 1;
                    out.profile.radial_lanes += mr.count_ones() as usize;
                    if item.angular {
                        out.profile.angular_packets += 1;
                        out.profile.angular_lanes += ma.count_ones() as usize;
                    }
                }
                if item.angular {
                    sum_angular(
                        &pair.angular,
                        r,
                        ma,
                        &mut item.g,
                        &mut item.dg,
                        &mut p.basis[..2 * d.angular_basis],
                    );
                    harmonics(item.unit, d.l_max, &mut item.harmonics);
                    start_site!(moments);
                    for (row, &y) in p.moments.chunks_exact_mut(d.components()).zip(&item.g) {
                        for (m, &h) in row.iter_mut().zip(&item.harmonics) {
                            *m = _mm512_fmadd_pd(y, h, *m);
                        }
                    }
                    charge_site!(out.profile.moments, moments);
                }
            }
            charge_site!(out.profile.forward, forward);
            start_site!(invariant);
            across_invariants::<false>(d, &p.moments, &mut p.adjoints, q);
            charge_site!(out.profile.invariants, invariant);
            start_site!(net);
            let en = model.networks[b.net].columns::<E>(
                q.as_chunks::<8>().0,
                gradient.as_chunks_mut::<8>().0,
                active,
            );
            if E {
                out.energy += en;
            }
            #[cfg(feature = "profile")]
            {
                out.profile.batches += 1;
                out.profile.grouped_centers += b.size;
            }
            charge_site!(out.profile.network, net);
            start_site!(reverse);
            across_invariants::<true>(d, &p.moments, &mut p.adjoints, gradient);
            charge_site!(out.profile.invariants, reverse);
            start_site!(back);
            let mut total = [ZERO; 3];
            let mut virial = [[ZERO; 3]; 3];
            for (edge, item) in edges.iter().zip(&p.bonds) {
                if !item.active {
                    continue;
                }
                let mut radial = item.zbl;
                for (&g, &x) in gradient.iter().zip(&item.dr) {
                    radial = _mm512_fmadd_pd(g, x, radial);
                }
                let mut tangent = [ZERO; 3];
                if item.angular {
                    p.tangents.fill(ZERO);
                    for ((row, &y), &dy) in p
                        .adjoints
                        .chunks_exact(d.components())
                        .zip(&item.g)
                        .zip(&item.dg)
                    {
                        let mut v = ZERO;
                        for ((t, &h), &a) in p.tangents.iter_mut().zip(&item.harmonics).zip(row) {
                            v = _mm512_fmadd_pd(a, h, v);
                            *t = _mm512_fmadd_pd(y, a, *t);
                        }
                        radial = _mm512_fmadd_pd(v, dy, radial);
                    }
                    tangent = angular_gradient(
                        item.unit,
                        item.inverse,
                        &item.harmonics,
                        &p.tangents,
                        d.l_max,
                    );
                }
                let force: [V; 3] =
                    std::array::from_fn(|j| _mm512_fmadd_pd(item.unit[j], radial, tangent[j]));
                for (v, f) in total.iter_mut().zip(force) {
                    *v = _mm512_add_pd(*v, f);
                }
                if W {
                    for (row, r) in virial.iter_mut().zip(item.delta) {
                        for (v, f) in row.iter_mut().zip(force) {
                            *v = _mm512_fnmadd_pd(r, f, *v);
                        }
                    }
                }
                // Several neighbors, including periodic replicas, can
                // have the same owner. Apply every contribution in order.
                let [x, y, z] = force.map(lanes);
                for (l, id) in edge.owners.into_iter().take(b.size).enumerate() {
                    let f = &mut out.force[id as usize];
                    f[0] -= x[l];
                    f[1] -= y[l];
                    f[2] -= z[l];
                }
            }
            let [x, y, z] = total.map(lanes);
            for (l, id) in b.centers.into_iter().take(b.size).enumerate() {
                let f = &mut out.force[id as usize];
                f[0] += x[l];
                f[1] += y[l];
                f[2] += z[l];
            }
            if W {
                for (row, sums) in out.virial.iter_mut().zip(virial) {
                    for (v, w) in row.iter_mut().zip(sums) {
                        *v += _mm512_reduce_add_pd(_mm512_maskz_mov_pd(active, w));
                    }
                }
            }
            charge_site!(out.profile.backward, back);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn across_invariants<const BACK: bool>(d: Dimensions, m: &[V], adjoints: &mut [V], q: &mut [V]) {
    if d.l_max == 0 {
        return;
    }
    let mut buffer = [[0.; 8]; super::super::model::MAX_L + 6];
    let count = d.l_max + d.extra.iter().filter(|&&b| b).count();
    let bands = &mut buffer[..count];
    let nc = d.components();
    for (n, (w, g)) in m
        .chunks_exact(nc)
        .zip(adjoints.chunks_exact_mut(nc))
        .enumerate()
    {
        let index = |k| d.radial + n + k * d.angular;
        if BACK {
            for (k, v) in bands.iter_mut().enumerate() {
                *v = lanes(q[index(k)]);
            }
        }
        invariant_tile::<BACK>(d, w, g, bands.as_flattened_mut(), 8, 8);
        if !BACK {
            for (k, &v) in bands.iter().enumerate() {
                q[index(k)] = vector(v);
            }
        }
    }
}
