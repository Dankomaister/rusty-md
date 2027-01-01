//! NVIDIA device code and execution programs.
use cuda_device::{cuda_module, kernel};
mod analysis;
pub(crate) mod batch;
mod driver;
mod dynamics;
mod edit;
pub(crate) mod expr;
mod fit;
mod force;
mod geometry;
mod isolation;
mod launch;
mod nep;
mod placement;
mod program;
pub(crate) mod query;
mod reduction;
pub(crate) mod region;
pub(crate) use driver::GroupField;
pub(crate) use program::query::{
    Builder, Formula, Prepared, Publication, ScriptEdit, Snapshot, TrialTest,
};
pub(crate) use program::{Measurement, Queue, Resident, Sampler};
mod storage;

launch::device_program! {
    #[kernel]
    pub fn cell_queries(x: u64, y: u64, error: u64, n: usize, wrap: u32) {
        batch::apply(
            storage::Array::at(x),
            storage::Array::at(y),
            storage::Array::at(error),
            n,
            wrap,
        )
    }

    #[kernel]
    pub fn sampling_status(address: u64, query:u64, measurement:u64, code:u32) {
        let v=storage::view(address);
        if !v.failed() && ((query!=0 && query::table(query).error.read(0)!=0) || (measurement!=0 && storage::Array::<u32>::at(measurement).read(0)!=0)) {
            v.fail_sample(code);
        }
    }

    #[kernel]
    pub fn measure(address: u64, m: u64, mask: u64, selected: u64, edits: u64, init: u32) {
        analysis::measure(
            storage::view(address),
            analysis::meter(m),
            mask,
            selected,
            edits,
            init,
        )
    }
    #[kernel]
    pub fn rdf_index(address: u64, m: u64) {
        analysis::rdf_index(storage::view(address), analysis::meter(m))
    }
    #[kernel]
    pub fn histogram(address: u64, m: u64, mask: u64) {
        analysis::histogram::<false>(storage::view(address), analysis::meter(m), mask)
    }
    #[kernel]
    pub fn replay_shells(address:u64,m:u64,mask:u64) {
        analysis::histogram::<true>(storage::view(address), analysis::meter(m), mask)
    }
    #[kernel]
    pub fn average(address: u64, m: u64) {
        analysis::average(storage::view(address), analysis::meter(m))
    }
    #[kernel]
    pub fn commit_rdf(address: u64, m: u64) {
        analysis::commit_rdf(storage::view(address), analysis::meter(m))
    }
    #[kernel]
    pub fn draw_region(
        address: u64,
        t: u64,
        draw: u64,
        seed: u64,
        event: u64,
        attempts: usize,
        point: u64,
    ) {
        placement::sample::<false>(
            storage::view(address),
            query::table(t),
            storage::Array::at(draw),
            seed,
            event,
            attempts,
            storage::Array::at(point),
        )
    }
    #[kernel]
    pub fn draw_region_simple(
        address: u64,
        t: u64,
        draw: u64,
        seed: u64,
        event: u64,
        attempts: usize,
        point: u64,
    ) {
        placement::sample::<true>(
            storage::view(address),
            query::table(t),
            storage::Array::at(draw),
            seed,
            event,
            attempts,
            storage::Array::at(point),
        )
    }
    #[kernel]
    pub fn place(address: u64, t: u64, draw: u64, event: u64, events: u64, cap: usize) {
        placement::place::<false>(
            storage::view(address),
            query::table(t),
            storage::Array::at(draw),
            event,
            storage::Array::at(events),
            cap,
        )
    }
    #[kernel]
    pub fn place_simple(address: u64, t: u64, draw: u64, event: u64, events: u64, cap: usize) {
        placement::place::<true>(
            storage::view(address),
            query::table(t),
            storage::Array::at(draw),
            event,
            storage::Array::at(events),
            cap,
        )
    }
    #[kernel]
    pub fn commit_event(events: u64, output: u64) {
        placement::commit(storage::Array::at(events), storage::Array::at(output))
    }

    #[kernel]
    pub fn region_setup(address: u64, t: u64, start: usize, end: usize, draw: u64, fixed: u32) {
        if storage::view(address).failed() {
            return;
        }
        region::prepare(query::table(t), start, end, draw, fixed!=0);
    }
    #[kernel]
    pub fn contains(address: u64, t: u64, slot: usize) {
        region::select::<false>(storage::view(address), query::table(t), slot)
    }
    #[kernel]
    pub fn contains_simple(address: u64, t: u64, slot: usize) {
        region::select::<true>(storage::view(address), query::table(t), slot)
    }

    #[kernel]
    pub fn publish(
        address: u64,
        t: u64,
        slot: usize,
        scope: usize,
        record: u64,
        values: u64,
        sample: u32,
        start: usize,
        end: usize,
    ) {
        let v = storage::view(address);
        let table = query::table(t);
        if start < end {
            expr::scalar(v, table, start, end);
            cuda_device::warp::sync_mask(u32::MAX);
            if cuda_device::warp::lane_id() != 0 {
                return;
            }
        }
        expr::publish(
            v,
            table,
            slot,
            scope,
            storage::Array::at(record),
            storage::Array::at(values),
            sample,
        )
    }
    #[kernel]
    pub fn isolate_rows(address: u64, trial: u64, mask: u64, t: u64, guard: u32) {
        isolation::select(
            storage::view(address),
            storage::Array::at(trial),
            storage::Array::at(mask),
            t,
            guard,
        )
    }

    #[kernel]
    pub fn isolate_edges(address: u64, trial: u64) {
        isolation::filter(storage::view(address), storage::view(trial))
    }

    #[kernel]
    pub fn observation(address: u64, t: u64) {
        let v = storage::view(address);
        let q = query::table(t);
        let error = isolation::error(v);
        if error != 0 {
            q.fail(error);
        } else if v.n != 0 {
            q.isolated.set(0, v.obs.get(0));
        }
    }
    #[kernel]
    pub fn scalar(address: u64, t: u64, start: usize, end: usize) {
        expr::scalar(storage::view(address), query::table(t), start, end)
    }
    #[kernel]
    pub fn predicate(address: u64, t: u64, slot: usize) {
        query::select(storage::view(address), query::table(t), slot)
    }
    #[kernel]
    pub fn capture(address: u64, t: u64, slot: usize, ids: u64) {
        query::capture(
            storage::view(address),
            query::table(t),
            slot,
            storage::Array::at(ids),
        )
    }
    #[kernel]
    pub fn summary(address: u64, t: u64, slot: usize, guard: u32) {
        if storage::view(address).failed() || !query::table(t).active(guard) {
            return;
        }
        query::reduce(storage::view(address), query::table(t), slot)
    }
    #[kernel]
    pub fn group_offsets(address:u64,t:u64,slot:usize,guard:u32){
        if storage::view(address).failed() || !query::table(t).active(guard){
            return;
        }
        query::offsets(storage::view(address),query::table(t),slot)
    }
    #[kernel]
    pub fn moments(address: u64, t: u64, slot: usize, guard: u32) {
        if storage::view(address).failed() || !query::table(t).active(guard) {
            return;
        }
        query::moments(storage::view(address), query::table(t), slot)
    }

    #[kernel]
    pub fn plan_change(address: u64, op: u32, mask: u64, t: u64, guard: u32) {
        if t != 0 && !query::table(t).active(guard) {
            storage::view(address)
                .change
                .set(0, storage::Change::default());
            return;
        }
        edit::plan(storage::view(address), op, storage::Array::at(mask))
    }

    #[kernel]
    pub fn peak(address: u64, result: u64, table: u64, slot: usize) {
        let v = storage::view(address);
        if table == 0 {
            let peak = reduction::max_force(v, |_| true);
            if force::index() == 0 {
                storage::Array::<f64>::at(result).set(0, peak);
            }
        } else {
            expr::peak(v, query::table(table), slot);
        }
    }

    #[kernel]
    pub fn pack_rows(address: u64, output: u64) {
        let v = storage::view(address);
        let i = force::index();
        if i < v.change.get(0).n as usize {
            let j = v.order.get(i);
            let a = v.atom.get(j);
            storage::Array::at(output).set(
                i,
                storage::Input {
                    id: a.id,
                    species: a.species,
                    mass: a.mass,
                    p: v.p.get(j),
                    v: v.v.get(j),
                },
            );
        }
    }

    #[kernel]
    pub fn change_extent(address:u64, n:usize, begin:usize, end:usize) {
        let table=storage::Array::<storage::View>::at(address);
        let mut v=table.get(0);
        v.n=n;
        v.begin=begin;
        v.end=end;
        table.set(0,v);
    }

    #[kernel]
    pub fn copy_rows(address: u64, source: u64, op: u32) {
        edit::copy(storage::view(address), storage::view(source), op)
    }

    #[kernel]
    pub fn nep_assemble(address: u64, need: u32) {
        nep::assemble::<false, false>(storage::view(address), need, false)
    }

    #[kernel]
    pub fn nep_assemble_groups(address: u64, need: u32) {
        nep::assemble::<false, true>(storage::view(address), need, false)
    }

    #[kernel]
    pub fn nep_kick(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
        kinetic: u32,
    ) {
        nep::kick(&view, &plan, address, kinetic != 0)
    }

    #[kernel]
    pub fn nep_project_mixed(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
    ) {
        nep::mixed::project::<false>(&view.live(address), &plan)
    }

    #[kernel]
    pub fn nep_project_factored(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
    ) {
        nep::mixed::project::<true>(&view.live(address), &plan)
    }

    #[kernel]
    pub fn nep_batch_64(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
        need: u32,
    ) {
        nep::batch::network::<64, false>(&view.live(address), &plan, need)
    }

    #[kernel]
    pub fn nep_batch_128(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
        need: u32,
    ) {
        nep::batch::network::<128, false>(&view.live(address), &plan, need)
    }

    #[kernel]
    pub fn nep_batch_factored_64(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
        need: u32,
    ) {
        nep::batch::network::<64, true>(&view.live(address), &plan, need)
    }

    #[kernel]
    pub fn nep_batch_factored_128(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
        need: u32,
    ) {
        nep::batch::network::<128, true>(&view.live(address), &plan, need)
    }

    #[kernel]
    pub fn nep_network_64(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
        need: u32,
    ) {
        nep::mixed::network::<64,false>(&view.live(address), &plan, need)
    }

    #[kernel]
    pub fn nep_network_128(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
        need: u32,
    ) {
        nep::mixed::network::<128,false>(&view.live(address), &plan, need)
    }

    #[kernel]
    pub fn nep_network_local_64(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
        need: u32,
    ) {
        nep::mixed::network::<64,true>(&view.live(address), &plan, need)
    }

    #[kernel]
    pub fn nep_network_local_128(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
        need: u32,
    ) {
        nep::mixed::network::<128,true>(&view.live(address), &plan, need)
    }

    #[kernel]
    pub fn nep_backward_mixed(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
    ) {
        nep::mixed::backward::<false>(&view.live(address), &plan)
    }

    #[kernel]
    pub fn nep_backward_factored(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
    ) {
        nep::mixed::backward::<true>(&view.live(address), &plan)
    }

    #[kernel]
    pub fn nep_refine(
        view: crate::cuda::storage::View,
        address: u64,
        angles: crate::cuda::storage::Array<u32>,
        need: u32,
    ) {
        nep::refine::run(&view.live(address), angles, need)
    }

    #[kernel]
    pub fn nep_backward_short(address: u64) {
        nep::backward::<24>(storage::view(address))
    }

    #[kernel]
    pub fn nep_backward(address: u64) {
        nep::backward::<80>(storage::view(address))
    }

    #[kernel]
    pub fn nep_adjoint_2(address: u64) {
        nep::invariants::<true,3>(storage::view(address))
    }

    #[kernel]
    pub fn nep_adjoint_3(address: u64) {
        nep::invariants::<true,4>(storage::view(address))
    }

    #[kernel]
    pub fn nep_adjoint(address: u64) {
        nep::invariants::<true,6>(storage::view(address))
    }

    #[kernel]
    pub fn nep_derivatives(address: u64) {
        nep::derivatives(storage::view(address))
    }

    #[kernel]
    pub fn nep_neural(address: u64, need: u32) {
        nep::neural(storage::view(address), need)
    }

    #[kernel]
    pub fn nep_invariants(address: u64) {
        nep::invariants::<false,6>(storage::view(address))
    }

    #[kernel]
    pub fn nep_moments(address: u64) {
        nep::moments(storage::view(address))
    }

    #[kernel]
    pub fn nep_radial_map(address: u64, back: u32) {
        nep::radial_map(storage::view(address), back != 0)
    }

    #[kernel]
    pub fn nep_geometry(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
        need: u32,
    ) {
        nep::geometry::<false>(&view.live(address), &plan, need >= 3)
    }

    #[kernel]
    pub fn nep_geometry_factored(
        view: crate::cuda::storage::View,
        address: u64,
        plan: crate::cuda::nep::Plan,
        need: u32,
    ) {
        nep::geometry::<true>(&view.live(address), &plan, need >= 3)
    }

    #[kernel]
    pub fn nep_bonds_8(address: u64) {
        nep::bonds::<9, false, 1>(storage::view(address))
    }

    #[kernel]
    pub fn nep_mono_8(address: u64) {
        nep::bonds::<9, true, 1>(storage::view(address))
    }

    #[kernel]
    pub fn nep_bonds_12(address: u64) {
        nep::bonds::<13, false, 1>(storage::view(address))
    }

    #[kernel]
    pub fn nep_mono_12(address: u64) {
        nep::bonds::<13, true, 1>(storage::view(address))
    }

    #[kernel]
    pub fn nep_bonds_16(address: u64) {
        nep::bonds::<17, false, 1>(storage::view(address))
    }

    #[kernel]
    pub fn nep_mono_16(address: u64) {
        nep::bonds::<17, true, 1>(storage::view(address))
    }

    #[kernel]
    pub fn nep_bonds(address: u64) {
        nep::bonds::<32, false, 4>(storage::view(address))
    }

    #[kernel]
    pub fn nep_mono(address: u64) {
        nep::bonds::<32, true, 4>(storage::view(address))
    }

    #[kernel]
    pub fn nep_check(address: u64) {
        nep::check(storage::view(address))
    }

    #[kernel]
    pub fn nep_prepare(address: u64) {
        nep::prepare(storage::view(address))
    }

    #[kernel]
    pub fn lattice(address: u64, a: usize, b: usize, c: usize) {
        dynamics::lattice(storage::view(address), a, b, c)
    }

    #[kernel]
    pub fn initialize(address: u64, b: usize, c: usize, t: f64, seed: u64) {
        dynamics::initialize(storage::view(address), b, c, t, seed)
    }

    #[kernel]
    pub fn configure(
        address: u64,
        mode: u32,
        t: f64,
        tau: f64,
        seed: u64,
        query: u64,
        slot: usize,
    ) {
        let target = if query == 0 {
            t
        } else {
            let q = query::table(query);
            if q.error.read(0) != 0 {
                return;
            }
            q.values.get(slot).float()
        };
        dynamics::configure(storage::view(address), mode, target, tau, seed)
    }

    #[kernel]
    pub fn ramp(address: u64, end: f64, duration: f64) {
        dynamics::ramp(storage::view(address), end, duration)
    }

    #[kernel]
    pub fn control(address: u64, driven: u32, query: u64, slot: usize) {
        dynamics::control(storage::view(address), driven, query, slot)
    }

    #[kernel]
    pub fn drift(address: u64, mode: u32, deferred: u32) {
        dynamics::drift(storage::view(address), mode, deferred != 0)
    }

    #[kernel]
    pub fn drift_nhc(address: u64) {
        let v = storage::view(address);
        if cuda_device::thread::threadIdx_x() < 2 {
            dynamics::control(v, 0, 0, 0);
        }
        cuda_device::thread::sync_threads();
        dynamics::drift(v, 1, false);
    }

    #[kernel]
    pub fn candidate_rows(address: u64) {
        force::candidate_rows::<false>(storage::view(address))
    }

    #[kernel]
    pub fn slab_index(address: u64) {
        force::slabs::build(storage::view(address))
    }

    #[kernel]
    pub fn slab_rows(address: u64) {
        force::candidate_rows::<true>(storage::view(address))
    }

    #[kernel]
    pub fn slab_lj(address: u64) {
        force::slab_pair::<true>(storage::view(address))
    }

    #[kernel]
    pub fn slab_morse(address: u64) {
        force::slab_pair::<false>(storage::view(address))
    }

    #[kernel]
    pub fn neighbors(address: u64, screened:u32) {
        force::build(storage::view(address),screened!=0)
    }

    #[kernel]
    pub fn prepare_pair(address:u64) {
        force::prepare_pair(storage::view(address))
    }

    #[kernel]
    pub fn screen_lj(
        view: crate::cuda::storage::View,
        address: u64,
    ) {
        force::pair::<true, true>(&view.live(address), 0, false, None)
    }

    #[kernel]
    pub fn screen_morse(
        view: crate::cuda::storage::View,
        address: u64,
    ) {
        force::pair::<false, true>(&view.live(address), 0, false, None)
    }

    #[kernel]
    pub fn lennard_jones(
        view: crate::cuda::storage::View,
        address: u64,
        need: u32,
        screened: u32,
    ) {
        force::pair::<true, false>(&view.live(address), need, screened != 0, None)
    }

    #[kernel]
    pub fn lennard_jones_sample_kick(view: crate::cuda::storage::View, address: u64, need: u32) {
        force::sample_kick::<true>(&view.live(address), need)
    }

    #[kernel]
    pub fn lennard_jones_kick(
        view: crate::cuda::storage::View,
        address: u64,
        screened: u32,
        kinetic: u32,
    ) {
        force::pair::<true, false>(&view.live(address), 0, screened != 0, Some(kinetic != 0))
    }

    #[kernel]
    pub fn morse(
        view: crate::cuda::storage::View,
        address: u64,
        need: u32,
        screened: u32,
    ) {
        force::pair::<false, false>(&view.live(address), need, screened != 0, None)
    }

    #[kernel]
    pub fn morse_sample_kick(view: crate::cuda::storage::View, address: u64, need: u32) {
        force::sample_kick::<false>(&view.live(address), need)
    }

    #[kernel]
    pub fn morse_kick(
        view: crate::cuda::storage::View,
        address: u64,
        screened: u32,
        kinetic: u32,
    ) {
        force::pair::<false, false>(&view.live(address), 0, screened != 0, Some(kinetic != 0))
    }

    #[kernel]
    pub fn kick(address: u64, kinetic:u32) {
        dynamics::kick(storage::view(address),kinetic!=0)
    }

    #[kernel]
    pub fn refresh_kinetic(address:u64) {
        dynamics::refresh_kinetic(storage::view(address))
    }

    #[kernel]
    pub fn finish_nve(address:u64) {
        dynamics::finish::<false>(storage::view(address), 0, 0, 1, false, false)
    }

    #[kernel]
    pub fn finish_nhc(address: u64) {
        dynamics::finish::<true>(storage::view(address), 1, 0, 1, true, false)
    }

    #[kernel]
    pub fn finish_drift_nve(address: u64) {
        dynamics::finish_drift::<0, false>(storage::view(address))
    }

    #[kernel]
    pub fn finish_drift_nhc(address: u64) {
        dynamics::finish_drift::<1, true>(storage::view(address))
    }

    #[kernel]
    pub fn finish_drift_svr(address: u64) {
        dynamics::finish_drift::<2, true>(storage::view(address))
    }

    #[kernel]
    pub fn finish_scale_nhc(address: u64, need: u32) {
        let v = storage::view(address);
        if cuda_device::thread::threadIdx_x() < 32 {
            dynamics::finish::<true>(v, 1, need, 1, false, false);
        }
        cuda_device::thread::sync_threads();
        dynamics::scale(v);
    }

    #[kernel]
    pub fn finish(address: u64, mode: u32, need: u32, advance: u32, defer: u32) {
        let parallel = cuda_device::thread::blockDim_x() > 32;
        dynamics::finish::<true>(storage::view(address), mode, need, advance, defer != 0, parallel)
    }

    #[kernel]
    pub fn check_input(address: u64) {
        use storage::{ERROR, view};
        let v = view(address);
        let mut status = v.status.get(0);
        if !v.failed() {
            status.error = v.flags.get(ERROR);
            v.status.set(0, status);
        }
    }

    #[kernel]
    pub fn join(address: u64, peer: u64) {
        use storage::{ERROR, REQUIRED, view};
        let primary = view(address);
        let other = view(peer);
        primary.flags.raise(ERROR, other.flags.get(ERROR));
        primary.flags.raise(REQUIRED, other.flags.get(REQUIRED));
    }

    #[kernel]
    pub fn scale(address: u64) {
        dynamics::scale(storage::view(address))
    }
}

use crate::{CudaDevices, Error, Result, invalid};
use cuda_core::{CudaContext, peer, sys};
use std::sync::Arc;

impl From<cuda_core::DriverError> for Error {
    fn from(err: cuda_core::DriverError) -> Self {
        Self(format!("CUDA driver error: {err}"))
    }
}

fn capability(id: usize, cc: (i32, i32)) -> Result<()> {
    if cc < (8, 0) {
        return invalid(format!(
            "CUDA device {id} has unsupported compute capability {}.{}. Need 8.0 or later",
            cc.0, cc.1
        ));
    }
    Ok(())
}

// A rank writes only its own rows in primary memory. The primary also
// reads all ranks' edge and gradient buffers during the reverse gather.
// No two non-primary ranks dereference one another's allocations.
fn links(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (1..n).flat_map(|i| [(0, i), (i, 0)])
}

fn peer_link(from: &Arc<CudaContext>, to: &Arc<CudaContext>, enable: bool) -> Result<()> {
    let a = from.ordinal();
    let b = to.ordinal();
    if !peer::can_access_peer(from, to)? {
        return invalid(format!("CUDA peer access required from device {a} to {b}"));
    }
    if enable {
        peer::enable_peer_access(from, to).map_err(|e| {
            Error(format!(
                "CUDA peer access from device {a} to {b} failed: {e}"
            ))
        })?;
    }
    Ok(())
}

fn device_requirements(ctx: &CudaContext) -> Result<()> {
    use cuda_core::IntoResult;
    let id = ctx.ordinal();
    capability(id, ctx.compute_capability()?)?;
    let mut unified = 0;
    // SAFETY: cuDeviceGetAttribute initializes one live integer on success.
    unsafe {
        sys::cuDeviceGetAttribute(
            &mut unified,
            sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,
            ctx.cu_device(),
        )
        .result()?;
    }
    if unified == 0 {
        return invalid(format!(
            "CUDA device {id} needs unified addressing for resident table pointers"
        ));
    }
    Ok(())
}

pub(crate) fn require_available(selected: CudaDevices) -> Result<()> {
    programs(selected).map(drop)
}

fn programs(selected: CudaDevices) -> Result<Vec<Arc<kernels::LoadedModule>>> {
    if let Some(err) = sys::cuda_driver_load_error() {
        return invalid(format!("CUDA driver unavailable: {err}"));
    }
    let count =
        CudaContext::device_count().map_err(|e| Error(format!("CUDA devices unavailable: {e}")))?;
    for id in selected.ordinals() {
        if id >= count as usize {
            return invalid(format!("CUDA device {id} unavailable ({count} visible)"));
        }
    }
    // Backend::require_available covers the executable as well as the
    // hardware. Resolve every entry on every selected ordinal before
    // allocating trajectory storage. Rank and batch setup reuse the cache.
    let modules = selected
        .ordinals()
        .map(program::module)
        .collect::<Result<Vec<_>>>()?;
    for (from, to) in links(modules.len()) {
        peer_link(&modules[from].context, &modules[to].context, false)?;
    }
    Ok(modules)
}

#[test]
fn old_device_diagnostic() {
    assert!(
        capability(3, (7, 5))
            .unwrap_err()
            .to_string()
            .contains("device 3")
    );
    capability(0, (8, 0)).unwrap();
}

#[test]
fn required_directional_links() {
    assert_eq!(links(1).count(), 0);
    assert_eq!(links(2).collect::<Vec<_>>(), [(0, 1), (1, 0)]);
    assert_eq!(
        links(4).collect::<Vec<_>>(),
        [(0, 1), (1, 0), (0, 2), (2, 0), (0, 3), (3, 0)]
    );
}
