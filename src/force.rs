//! Shared force scheduling. Private buffers allow neighbor scatters.
//! A kernel producing whole force rows writes straight into the result.
use crate::geometry::{add, sub};
use crate::neighbors::{Builder, Neighbors, Range};
use crate::team::{Team, partition};
use crate::{Result, Settings, Statistics, System, Tensor, Vec3};
use std::cell::RefCell;
use std::ops::Range as Rows;

pub(crate) trait Kernel: Range + Send + Sync + 'static {
    type Scratch: Default + Send + Sync;
    /// Stage the per-atom mapping, preserving the previous mapping and
    /// number of packed species. Pair kernels are species independent.
    fn stage_atoms(&mut self, _system: &System, _types: &mut Vec<usize>) -> Result<usize> {
        Ok(0)
    }
    fn restore_atoms(&mut self, _types: &mut Vec<usize>, _previous: usize) {}
    /// The integrator uses the same capability as the force kernel.
    #[cfg(target_arch = "x86_64")]
    fn avx512(&self) -> Option<crate::avx512::Avx512> {
        None
    }
    /// Each worker overwrites its output slice, indexed relative to
    /// rows.start. Scatter kernels receive an entire private force array.
    const OWN_ROWS: bool = false;
    const LOCAL_IMAGES: bool = false;
    /// Rebuild-time packing and scratch growth, local to assigned rows.
    const PREPARE: bool = false;
    /// Fixed cost of one center in equivalent buffered neighbors.
    fn center_cost(&self) -> usize {
        4
    }
    /// Optional per-row estimates from the last assignment. Structural
    /// counts only. Wall times would make the dynamics scheduling-dependent.
    fn work_costs(_s: &Self::Scratch) -> &[u64] {
        &[]
    }
    /// Estimate useful force workers at each rebuild. Pair kernels
    /// approximately minimize parallel work / p + per-worker cost * p.
    /// Only centers with neighbors need a site calculation.
    /// Each such center owns at least one directed entry. The
    /// caller keeps one worker even when there are no entries.
    fn parallelism(atoms: usize, entries: usize) -> usize {
        atoms.min(entries)
    }
    fn prepare(
        &self,
        _list: &Neighbors,
        _rows: Rows<usize>,
        _skin: f64,
        _scratch: &mut Self::Scratch,
    ) {
    }
    fn compute<const E: bool, const W: bool>(
        &self,
        list: &Neighbors,
        positions: &[crate::Vec3],
        rows: Rows<usize>,
        scratch: &mut Self::Scratch,
        out: &mut Accumulator,
    );
}

#[derive(Default)]
pub(crate) struct Output<F = Vec<Vec3>> {
    #[cfg(feature = "profile-workers")]
    pub profile: crate::WorkerProfile,
    pub force: F,
    pub energy: f64,
    pub virial: Tensor,
}

/// Scatter kernels receive their private buffer. Kernels with exclusive
/// rows borrow a slice of the final forces, relative to their row start.
pub(crate) type Accumulator<'a> = Output<&'a mut [Vec3]>;

impl Accumulator<'_> {
    /// g = d U_i / d (r_j - r_i). The center receives +g, j receives -g.
    /// `W_ab = -d U / d strain_ba = -d_a g_b`, including self images.
    #[inline]
    pub fn neighbor<const W: bool>(&mut self, j: usize, d: Vec3, g: Vec3) {
        self.force[j] = sub(self.force[j], g);
        if W {
            for (row, r) in self.virial.iter_mut().zip(d) {
                for (w, f) in row.iter_mut().zip(g) {
                    *w -= r * f;
                }
            }
        }
    }
}

#[repr(align(128))]
#[derive(Default)]
struct Work<S> {
    rows: Rows<usize>,
    scratch: S,
    out: Output,
}

pub(crate) struct Evaluator<K: Kernel> {
    pub kernel: K,
    pub list: Neighbors,
    #[cfg(feature = "profile-workers")]
    pub workers: Vec<crate::WorkerProfile>,
    prefix: Vec<u64>,
    bins: Builder,
    // Analysis can borrow the team through an immutable trajectory.
    // The exclusive MD path uses get_mut, with no runtime borrow checks.
    pub team: RefCell<Team>,
    work: Vec<Work<K::Scratch>>,
    skin: f64,
    spare: Option<Box<Buffers<K::Scratch>>>,
}

// Allocate a second set of list-dependent buffers only on the first edit.
// The team, model, binning workspace and partition scratch are shared.
#[derive(Default)]
struct Buffers<S> {
    types: Vec<usize>,
    list: Neighbors,
    work: Vec<Work<S>>,
    #[cfg(feature = "profile-workers")]
    workers: Vec<crate::WorkerProfile>,
}

pub(crate) struct Trial<'a, K: Kernel> {
    pub evaluator: &'a mut Evaluator<K>,
    previous: usize,
    accepted: bool,
}

impl<K: Kernel> Trial<'_, K> {
    pub fn accept(mut self) {
        self.accepted = true;
    }
}

impl<K: Kernel> Drop for Trial<'_, K> {
    fn drop(&mut self) {
        if !self.accepted {
            let e = &mut self.evaluator;
            e.swap_buffers();
            e.kernel
                .restore_atoms(&mut e.spare.as_mut().unwrap().types, self.previous);
        }
    }
}

impl<K: Kernel> Evaluator<K> {
    pub fn new(kernel: K, options: &Settings, n: usize) -> Result<Self> {
        let team = Team::new(options.workers)?;
        let work = (0..options.workers.min(n))
            .map(|_| Work {
                out: Output {
                    force: vec![[0.; 3]; if K::OWN_ROWS { 0 } else { n }],
                    ..Default::default()
                },
                ..Default::default()
            })
            .collect();
        Ok(Self {
            kernel,
            team: RefCell::new(team),
            work,
            list: Neighbors::default(),
            #[cfg(feature = "profile-workers")]
            workers: Vec::with_capacity(options.workers.min(n)),
            prefix: Vec::new(),
            bins: Builder::default(),
            skin: options.skin,
            spare: None,
        })
    }

    fn swap_buffers(&mut self) {
        let spare = self.spare.as_mut().unwrap();
        std::mem::swap(&mut self.work, &mut spare.work);
        std::mem::swap(&mut self.list, &mut spare.list);
        #[cfg(feature = "profile-workers")]
        std::mem::swap(&mut self.workers, &mut spare.workers);
    }

    pub fn trial(&mut self, system: &System) -> Result<Trial<'_, K>> {
        let spare = self.spare.get_or_insert_with(Box::default);
        let n = system.positions.len();
        let count = self.team.get_mut().len().min(n);
        if count > spare.work.len() {
            spare.work.resize_with(count, Work::default);
        }
        if !K::OWN_ROWS {
            for worker in &mut spare.work[..count] {
                worker.out.force.resize(n, [0.; 3]);
            }
        }
        let previous = self.kernel.stage_atoms(system, &mut spare.types)?;
        self.swap_buffers();
        Ok(Trial {
            evaluator: self,
            previous,
            accepted: false,
        })
    }

    pub fn rebuild(&mut self, system: &System, stats: &mut Statistics) -> Result<()> {
        start_clock!(rebuild);
        self.list.rebuild(
            &mut self.bins,
            self.team.get_mut(),
            &system.cell,
            &system.positions,
            &self.kernel,
            self.skin,
        )?;
        #[cfg(feature = "profile-workers")]
        {
            stats.profile.binning += self.bins.profile.binning;
            stats.profile.rebasing += self.bins.profile.rebasing;
            stats.profile.packing += self.bins.profile.packing;
            stats.profile.search += self.bins.profile.search;
            stats.profile.assembly += self.bins.profile.assembly;
        }
        start_clock!(balance);
        // Removing unused images by reindexing is profitable only
        // for longer-lived lists. Estimate reuse deterministically from
        // completed lifetimes, independent of observer and segment length.
        let long_lived = self.skin > 0.
            && stats
                .force_evaluations
                .checked_div(stats.neighbor_builds)
                .is_none_or(|steps| steps >= 24);
        let n = system.positions.len();
        let participants = K::parallelism(n, self.list.len()).clamp(1, self.work.len().min(n));
        let work = &mut self.work[..participants];
        // Potential collisions need the original image indices and the
        // current global ghost positions before force workers start.
        // For dense, independently owned rows, splitting coordinate
        // refresh across workers also pays off without ghosts.
        self.list.local = K::LOCAL_IMAGES
            && !self.list.has_contacts()
            && participants > 1
            && long_lived
            && (self.list.coords.len() > n || (K::OWN_ROWS && self.list.len() > n))
            && (!K::OWN_ROWS || !self.list.few_centers());
        if long_lived && !self.list.local {
            self.list.compact(&mut self.bins);
        }
        self.list.remove_common_shifts(&mut self.bins);
        // NEP's per-species tails and shorter angular range can make
        // buffered edge counts a poor predictor of elapsed time. Read
        // all the previous assignments before changing any boundaries.
        self.prefix.clear();
        if participants > 1
            && stats.active_workers == participants
            && !K::work_costs(&work[0].scratch).is_empty()
        {
            let mut sum = 0;
            self.prefix.reserve(n + 1);
            self.prefix.push(0);
            for w in work.iter() {
                let costs = K::work_costs(&w.scratch);
                debug_assert_eq!(costs.len(), w.rows.len());
                for &v in costs {
                    sum += v;
                    self.prefix.push(sum);
                }
            }
            partition(work, n, |i| self.prefix[i], |w, r| w.rows = r);
        } else {
            let site = self.kernel.center_cost() as u64;
            let offsets = &self.list.offsets;
            partition(
                work,
                n,
                |i| i as u64 * site + offsets[i] as u64,
                |w, r| w.rows = r,
            );
        }
        charge!(stats.profile.balance, balance);
        if K::PREPARE || self.list.local {
            start_clock!(layout);
            self.team.get_mut().run(work, |_, w| {
                self.kernel
                    .prepare(&self.list, w.rows.clone(), self.skin, &mut w.scratch);
            });
            charge!(stats.profile.layout, layout);
        }
        charge!(stats.profile.rebuild, rebuild);
        stats.neighbor_builds += 1;
        stats.buffered_entries = self.list.len();
        stats.active_workers = participants;
        Ok(())
    }

    /// Every force from the current models vanishes on an empty
    /// list. Isolated NEP sites can still have energy, so evaluate
    /// the force kernel and scheduled outputs as usual.
    pub fn needs_kick(&self) -> bool {
        self.list.len() != 0
    }

    pub fn evaluate<const E: bool, const W: bool>(
        &mut self,
        positions: &[Vec3],
        output: &mut Output,
        stats: &mut Statistics,
    ) {
        let model = &self.kernel;
        let list = &self.list;
        let work = &mut self.work[..stats.active_workers];
        start_clock!(compute);
        let perform = |w: &mut Work<K::Scratch>, dst: &mut [Vec3]| {
            start_clock!(worker);
            let mut out = Accumulator {
                force: if K::OWN_ROWS { dst } else { &mut w.out.force },
                ..Default::default()
            };
            #[cfg(feature = "profile-workers")]
            {
                out.profile = crate::WorkerProfile {
                    delay: worker - compute,
                    first: w.rows.start,
                    centers: w.rows.len(),
                    edges: list.offsets[w.rows.end] - list.offsets[w.rows.start],
                    ..Default::default()
                };
            }
            if !K::OWN_ROWS {
                // Half-list rows scatter only to j >= i. Earlier
                // entries are neither initialized nor reduced.
                let first = if K::HALF { w.rows.start } else { 0 };
                out.force[first..].as_flattened_mut().fill(0.);
            }
            model.compute::<E, W>(list, positions, w.rows.clone(), &mut w.scratch, &mut out);
            if E {
                w.out.energy = out.energy;
            }
            if W {
                w.out.virial = out.virial;
            }
            #[cfg(feature = "profile-workers")]
            {
                charge!(out.profile.elapsed, worker);
                w.out.profile = out.profile;
            }
        };
        if !K::OWN_ROWS {
            self.team.get_mut().run(work, |_, w| perform(w, &mut []));
        } else if work.len() == 1 {
            perform(&mut work[0], &mut output.force);
        } else if work.len() <= 32 {
            direct::<_, _, 32>(self.team.get_mut(), &mut output.force, work, perform);
        } else {
            direct::<_, _, { crate::team::MAX_WORKERS }>(
                self.team.get_mut(),
                &mut output.force,
                work,
                perform,
            );
        }
        charge!(stats.profile.compute, compute);
        #[cfg(feature = "profile-workers")]
        {
            self.workers.clear();
            let mut longest = std::time::Duration::ZERO;
            let mut total = std::time::Duration::ZERO;
            for w in work.iter() {
                let p = w.out.profile;
                self.workers.push(p);
                longest = longest.max(p.elapsed);
                total += p.elapsed;
                stats.profile.moments += p.moments;
                stats.profile.forward += p.forward;
                stats.profile.invariants += p.invariants;
                stats.profile.network += p.network;
                stats.profile.backward += p.backward;
            }
            stats.profile.worker_longest += longest;
            stats.profile.worker_sum += total;
            stats.profile.worker_mean += total / work.len() as u32;
        }
        start_clock!(merging);
        // Scatter kernels give the caller their first force array.
        // No force copies or additions are needed for exclusive rows.
        if E {
            output.energy = work[0].out.energy;
        }
        if W {
            output.virial = work[0].out.virial;
        }
        if !K::OWN_ROWS {
            std::mem::swap(&mut output.force, &mut work[0].out.force);
        }
        if !K::OWN_ROWS && work.len() > 1 {
            // A second dispatch only pays when the caller would have
            // to merge tens of KiB of private forces. Count full buffers
            // as a cheap upper bound, including on half lists.
            if output.force.len().saturating_mul(work.len() - 1) >= 2048 {
                parallel(self.team.get_mut(), &mut output.force, work, K::HALF);
            } else {
                reduce(&mut output.force, 0, &work[1..], K::HALF);
            }
        }
        for worker in &work[1..] {
            if E {
                output.energy += worker.out.energy;
            }
            if W {
                for (row, v) in output.virial.iter_mut().zip(worker.out.virial) {
                    *row = add(*row, v);
                }
            }
        }
        charge!(stats.profile.reduce, merging);
        stats.force_evaluations += 1;
        stats.energy_evaluations += u64::from(E);
        stats.virial_evaluations += u64::from(W);
    }
}

// Temporary stack borrows only. Use the small array for ordinary
// teams and keep the much larger fallback in a separate stack frame.
#[inline(never)]
fn direct<S: Send, F: Fn(&mut Work<S>, &mut [Vec3]) + Sync, const N: usize>(
    team: &mut Team,
    out: &mut [Vec3],
    work: &mut [Work<S>],
    perform: F,
) {
    let count = work.len();
    let mut tasks: [Option<(&mut Work<S>, &mut [Vec3])>; N] = [const { None }; N];
    let n = out.len();
    let mut tail = out;
    for (w, task) in work.iter_mut().zip(&mut tasks) {
        debug_assert_eq!(w.rows.start, n - tail.len());
        let (chunk, rest) = tail.split_at_mut(w.rows.len());
        *task = Some((w, chunk));
        tail = rest;
    }
    debug_assert!(tail.is_empty());
    team.run(&mut tasks[..count], |_, task| {
        let (w, chunk) = task.take().unwrap();
        perform(w, chunk)
    })
}

// Accumulate several worker streams per pass over the destination.
// Keep the original addition order, including across chunk boundaries.
fn merge<S, const N: usize>(out: &mut [Vec3], start: usize, group: &[Work<S>]) {
    let rows = start..start + out.len();
    let dst = out.as_flattened_mut();
    let src: [_; N] = std::array::from_fn(|i| group[i].out.force[rows.clone()].as_flattened());
    for (i, total) in dst.iter_mut().enumerate() {
        let mut sum = *total;
        for v in src {
            sum += v[i];
        }
        *total = sum;
    }
}

// At most eight streams keep the loop vectorizable on the portable
// backend. Each task only modifies its own subrange of output.
fn reduce<S>(out: &mut [Vec3], base: usize, workers: &[Work<S>], half: bool) {
    for group in workers.chunks(8) {
        // The contribution of a half-list worker starts with its
        // first assigned center. Prefixes can contain stale values.
        let limit = base + out.len();
        let mut start = if half {
            base.max(group[0].rows.start)
        } else {
            base
        };
        let first = if half { 1 } else { group.len() };
        for n in first..=group.len() {
            let end = group.get(n).map_or(limit, |w| limit.min(w.rows.start));
            if end <= start {
                continue;
            }
            let dst = &mut out[start - base..end - base];
            match n {
                1 => merge::<_, 1>(dst, start, group),
                2 => merge::<_, 2>(dst, start, group),
                3 => merge::<_, 3>(dst, start, group),
                4 => merge::<_, 4>(dst, start, group),
                5 => merge::<_, 5>(dst, start, group),
                6 => merge::<_, 6>(dst, start, group),
                7 => merge::<_, 7>(dst, start, group),
                8 => merge::<_, 8>(dst, start, group),
                _ => unreachable!(),
            }
            start = end;
        }
    }
}

// Use the original worker order for each slice. Round the grain to
// whole groups of eight triples (three cache lines each). Leave at
// least 128 atoms per task except at the end.
fn parallel<S: Sync>(team: &mut Team, out: &mut [Vec3], workers: &[Work<S>], half: bool) {
    // Borrow disjoint output slices until Team::run joins. Cap the
    // stack used by these temporary slice descriptors at about 1 KiB.
    const SLICES: usize = 64;
    debug_assert!(workers.len() <= team.len());
    let width = out
        .len()
        .div_ceil(workers.len().min(SLICES))
        .max(128)
        .next_multiple_of(8);
    let mut chunks: [&mut [Vec3]; SLICES] = std::array::from_fn(|_| &mut [][..]);
    let count = out.len().div_ceil(width);
    for (p, chunk) in chunks.iter_mut().zip(out.chunks_mut(width)) {
        *p = chunk;
    }
    team.run(&mut chunks[..count], |i, chunk| {
        reduce(chunk, i * width, &workers[1..], half);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusive_slices_follow_changing_row_boundaries() {
        let mut team = Team::new(5).unwrap();
        let mut jobs: Vec<_> = (0..5)
            .map(|index| Work {
                rows: 0..0,
                scratch: index,
                out: Output::default(),
            })
            .collect();
        let mut force = [[f64::NAN; 3]; 259];
        for pass in 1..=64 {
            let count = 2 + pass % 4;
            let work = &mut jobs[..count];
            let length = count + (pass * 43) % 253;
            let peak = (pass * 37) % length;
            partition(
                work,
                length,
                |i| i as u64 + u64::from(i > peak) * 1000,
                |w, rows| w.rows = rows,
            );
            let write = |w: &mut Work<usize>, output: &mut [Vec3]| {
                assert_eq!(output.len(), w.rows.len());
                for (i, dst) in w.rows.clone().zip(output) {
                    *dst = [pass as f64, w.scratch as f64, i as f64];
                }
            };
            for large in [false, true] {
                force.fill([f64::NAN; 3]);
                let out = &mut force[1..=length];
                if large {
                    direct::<_, _, { crate::team::MAX_WORKERS }>(&mut team, out, work, write);
                } else {
                    direct::<_, _, 32>(&mut team, out, work, write);
                }
                for (index, w) in work.iter().enumerate() {
                    for i in w.rows.clone() {
                        assert_eq!(out[i], [pass as f64, index as f64, i as f64]);
                    }
                }
                assert!(force[0][0].is_nan() && force[length + 1][0].is_nan());
            }
        }
    }

    #[test]
    fn merge_preserves_worker_order_and_ignores_stale_prefixes() {
        let mut team = Team::new(4).unwrap();
        let mut rng = crate::random::Stream::new(31, 829);
        for half in [false, true] {
            for n in [7usize, 37, 257, 1025] {
                for count in 1..=n.min(19) {
                    let mut expected = vec![[0.; 3]; n];
                    let work: Vec<_> = (0..count)
                        .map(|w| {
                            let rows = n * w / count..n * (w + 1) / count;
                            let start = if half { rows.start } else { 0 };
                            let mut force = vec![[f64::NAN; 3]; n];
                            for (v, f) in expected[start..].iter_mut().zip(&mut force[start..]) {
                                *f = std::array::from_fn(|_| rng.normal());
                                *v = add(*v, *f);
                            }
                            Work {
                                rows,
                                scratch: (),
                                out: Output {
                                    force,
                                    ..Default::default()
                                },
                            }
                        })
                        .collect();
                    let mut result = work[0].out.force.clone();
                    reduce(&mut result, 0, &work[1..], half);
                    assert_eq!(result, expected);
                    // Slice boundaries need not match partitions,
                    // even within a group of workers.
                    result.clone_from(&work[0].out.force);
                    for (i, piece) in result.chunks_mut(27).enumerate() {
                        reduce(piece, 27 * i, &work[1..], half);
                    }
                    assert_eq!(result, expected);
                    if (2..=team.len()).contains(&count) {
                        result.clone_from(&work[0].out.force);
                        parallel(&mut team, &mut result, &work, half);
                        assert_eq!(result, expected);
                    }
                }
            }
        }
    }
}
