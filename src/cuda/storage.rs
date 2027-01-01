//! The device ABI. A view is a table of persistent addresses, owned by a
//! trajectory. Only plain values cross this boundary. No host references,
//! allocator state, trait objects or Rust enum discriminants are transferred.
//!
//! Launch invariants for the private device helpers
//!
//! * The host holds every allocation (including peer memory) until its last
//!   use completes. Replacing a table first invalidates captured graphs.
//! * The edit owner can change a dormant view's extents before the
//!   next fork. An isolated selection publishes its own extents after
//!   a warp barrier. Other kernels see immutable tables.
//! * An atom index is below n. Each row owns stride edge slots. All row,
//!   atom, and workspace products are checked before allocating.
//! * Kernels assign one writer per element or use atomic operations. Phase
//!   boundaries in a stream, and events between streams, order all reuse.
use super::driver::Buffer;
use crate::{
    Tensor, Vec3,
    thermostat::{Chain, Svr},
};
use cuda_core::DeviceCopy;
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use std::marker::PhantomData;

#[repr(transparent)]
#[derive(Clone, Copy, Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct Array<T>(u64, PhantomData<T>);

// SAFETY: An address is a copyable number, including the null value for
// unused fields. Only the device side of a live view dereferences it.
unsafe impl<T: DeviceCopy> DeviceCopy for Array<T> {}

impl<T: DeviceCopy> Array<T> {
    #[inline(always)]
    pub fn is_null(self) -> bool {
        self.0 == 0
    }

    pub fn at(address: u64) -> Self {
        Self(address, PhantomData)
    }
    pub fn of(allocation: &Buffer<T>) -> Self {
        Self(allocation.cu_deviceptr(), PhantomData)
    }

    #[inline(always)]
    pub fn offset(self, i: usize) -> Self {
        Self(self.0 + (i * size_of::<T>()) as u64, PhantomData)
    }

    /// Index of a cached slot in its own allocation. Only called for
    /// local reverse gradients, never with an address on a peer.
    #[inline(always)]
    pub fn index_from(self, base: Self) -> usize {
        (self.0 - base.0) as usize / size_of::<T>()
    }

    #[inline(always)]
    pub fn get(self, i: usize) -> T {
        // SAFETY: See the enclosing module's allocation and index invariants.
        unsafe { (self.0 as *const T).add(i).read() }
    }

    /// # Safety
    /// The slice must be inside one live allocation and initialized.
    /// No writer can access any of its elements throughout the borrow.
    #[inline(always)]
    pub unsafe fn slice(&self, n: usize) -> &[T] {
        // SAFETY: See the caller's span and ordering requirements.
        unsafe { std::slice::from_raw_parts(self.0 as *const T, n) }
    }

    /// # Safety
    /// The caller owns all entries exclusively for the entire borrow.
    /// The slice must be inside one initialized, live device allocation.
    #[inline(always)]
    pub unsafe fn slice_mut(&mut self, n: usize) -> &mut [T] {
        // SAFETY: See the caller's ownership and bounds requirements.
        unsafe { std::slice::from_raw_parts_mut(self.0 as *mut T, n) }
    }

    #[inline(always)]
    pub fn set(self, i: usize, value: T) {
        // SAFETY: The thread owns this slot for this phase, see above.
        unsafe { (self.0 as *mut T).add(i).write(value) }
    }
}

impl Array<f64> {
    /// Distances and the initial infinity are nonnegative. Their bit
    /// patterns have the same ordering as unsigned integers.
    pub fn minimum_distance(self, index: usize, value: f64) {
        use cuda_device::atomic::DeviceAtomicU64;
        // SAFETY: An f64 allocation is eight-byte aligned. During the
        // contact sweep all writers use atomic min. Block barriers separate
        // these updates from the ordinary initialization and final reads.
        unsafe { DeviceAtomicU64::from_ptr((self.0 as *mut u64).add(index)) }
            .fetch_min(value.to_bits(), AtomicOrdering::Relaxed);
    }
}

impl Array<u32> {
    #[inline(always)]
    pub fn reserve(self, index: usize, n: u32) -> u32 {
        // SAFETY: All writers to this aligned counter use atomic add.
        // Its first reader runs in a later launch on the same stream.
        unsafe { DeviceAtomicU32::from_ptr((self.0 as *mut u32).add(index)) }
            .fetch_add(n, AtomicOrdering::Relaxed)
    }

    #[inline(always)]
    pub fn raise(self, index: usize, value: u32) {
        // SAFETY: Naturally aligned device word. All concurrent writers use
        // this atomic and the next non-atomic read is in a later kernel.
        unsafe { DeviceAtomicU32::from_ptr((self.0 as *mut u32).add(index)) }
            .fetch_max(value, AtomicOrdering::Relaxed);
    }

    #[inline(always)]
    pub fn read(self, index: usize) -> u32 {
        // SAFETY: Matching atomic access to a valid flag in the same scope.
        unsafe { DeviceAtomicU32::from_ptr((self.0 as *mut u32).add(index)) }
            .load(AtomicOrdering::Relaxed)
    }
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Input {
    pub p: Vec3,
    pub v: Vec3,
    pub mass: f64,
    pub id: i64,
    pub species: usize,
}

impl Array<Input> {
    /// Each row can hold up to sixteen 32-lane deferred-work masks.
    /// The primary stream orders these uses with all typed accesses.
    pub fn masks(self) -> Array<u32> {
        const {
            assert!(
                size_of::<Input>() >= 16 * size_of::<u32>()
                    && align_of::<Input>() >= align_of::<u32>()
            )
        }
        Array::at(self.0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Atom {
    pub mass: f64,
    pub kick: f64,
    pub id: i64,
    pub species: usize,
}

/// Integer translations with each index in -1..=1.
pub(super) const TRANSLATIONS: usize = 3 * 3 * 3;

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Translation {
    pub high: Vec3,
    pub low: Vec3,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Cell {
    pub h: Tensor,
    pub inv: Tensor,
    pub volume: f64,
    pub defect: f64,
    /// At most one candidate per pair in a diagonal cell.
    pub single: usize,
    pub diagonal: usize,
    /// Immutable one-period shifts, shared by trials and peer ranks.
    pub shifts: Array<Translation>,
    /// Maximum absolute row sum of the Cartesian lattice matrix.
    pub width: f64,
    /// Smallest nonzero absolute lattice coefficient.
    pub minimum: f64,
    /// Largest radius for species admitted to the current trajectory.
    pub cutoff: f64,
}

/// A decoded neighbor carries an atom index, ordered species pair
/// and exact integral image components.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Edge {
    pub target: u32,
    pub pair: u32,
    pub shift: Vec3,
}

/// A rank owns both arrays for the lifetime of its list. Most edges
/// use only the eight-byte record. Keep a full shift at the same slot
/// for every other edge. Size both arrays at the same time and reuse
/// them between list expansions.
#[repr(C)]
#[derive(Clone, Copy, Default, DeviceCopy)]
pub(super) struct Edges {
    pub ids: Array<PackedEdge>,
    pub wide: Array<Vec3>,
}

impl Edges {
    #[inline(always)]
    pub fn offset(self, slot: usize) -> Self {
        Self {
            ids: self.ids.offset(slot),
            wide: self.wide.offset(slot),
        }
    }
    #[inline(always)]
    pub fn get(self, slot: usize) -> Edge {
        self.ids.get(slot).expand(|| self.wide.get(slot))
    }
    #[inline(always)]
    pub fn set(self, slot: usize, e: Edge) {
        let packed = PackedEdge::encode(e);
        self.ids.set(slot, packed);
        if packed.is_wide() {
            self.wide.set(slot, e.shift);
        }
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Default, DeviceCopy)]
pub(super) struct PackedEdge {
    target: u32,
    payload: u32,
}

impl PackedEdge {
    // At most i32::MAX atoms per simulation. The top bit selects the
    // separate FP64 shift and leaves the entire payload for the pair.
    const WIDE: u32 = 1 << 31;
    const PAIRS: u32 = 1 << 20;

    #[inline(always)]
    fn is_wide(&self) -> bool {
        self.target & Self::WIDE != 0
    }

    #[inline(always)]
    fn encode(edge: Edge) -> Self {
        let Edge {
            target,
            pair,
            shift,
        } = edge;
        // Shifts are integral. The OR of the unsigned magnitudes is
        // at most one exactly when every component is ±0 or ±1. The
        // top nibbles (0, 8, 3, 11) distinguish all four bit patterns.
        let magnitude = (shift[0].to_bits() | shift[1].to_bits() | shift[2].to_bits()) << 1;
        if magnitude <= 1_f64.to_bits() << 1 && pair < Self::PAIRS {
            let [x, y, z] = shift.map(|x| (x.to_bits() >> 60) as u32);
            Self {
                target,
                payload: pair | (x << 20) | (y << 24) | (z << 28),
            }
        } else {
            Self {
                target: target | Self::WIDE,
                payload: pair,
            }
        }
    }

    #[inline(always)]
    pub fn expand(&self, wide: impl FnOnce() -> Vec3) -> Edge {
        let target = self.target & !Self::WIDE;
        let x = self.payload;
        let (pair, shift) = if self.is_wide() {
            (x, wide())
        } else {
            let shift = std::array::from_fn(|k| {
                // Keep the sign and top three exponent bits. The low
                // eight exponent bits are all ones only for ±1.
                let nib = x >> (20 + k * 4);
                let hi = (nib << 28) | ((nib & 1).wrapping_neg() & 0x0ff0_0000);
                f64::from_bits((hi as u64) << 32)
            });
            (x & (Self::PAIRS - 1), shift)
        };
        Edge {
            target,
            pair,
            shift,
        }
    }
}

impl Edge {
    #[inline(always)]
    pub(super) fn j(&self) -> usize {
        self.target as usize
    }
}

/// A capacity unit for a local force (three FP64 values) and an
/// owned pair (two u32 slot indices). The live rank extent determines
/// the layout. No peer can write into this allocation.
#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct Exchange([u64; 4]);

#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct ForceXY(pub [f64; 2]);

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Interaction {
    pub family: u32,
    pub p: [f64; 4],
    pub cutoff: f64,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Site {
    pub energy: f64,
    pub virial: Tensor,
}

impl Array<Site> {
    /// Site is repr(C), with one energy followed by the nine virials
    /// in row order. The size check excludes any padding.
    pub(super) fn fields(self) -> Array<f64> {
        const { assert!(size_of::<Site>() == 10 * size_of::<f64>()) };
        Array::at(self.0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Bath {
    pub mode: u32,
    pub seed: u64,
    pub tau: f64,
    pub target: f64,
    pub scale: f64,
    /// NHC pre-scale for the next drift inside a multi-step graph.
    pub next_scale: f64,
    pub energy: f64,
    pub start: f64,
    pub end: f64,
    pub duration: f64,
    pub origin: u64,
}

/// Returned only for a requested observable or explicit direct access.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Observation {
    pub step: u64,
    pub time: f64,
    pub kinetic: f64,
    pub temperature: f64,
    pub target: f64,
    pub bath: f64,
    pub potential: f64,
    pub virial: Tensor,
}

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Counts {
    pub edits: u64,
    pub builds: u64,
    pub entries: u64,
    pub forces: u64,
    pub energies: u64,
    pub virials: u64,
}

/// The status is the only mandatory read at an API completion boundary.
/// A capacity fault suspends the program after drift and before force.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Status {
    pub step: u64,
    pub error: u32,
    pub required: u32,
}

// A block contains the usual current record plus RECENT - 1 older
// records. Store the older fields in reverse order of detail so a
// single transfer can omit unrequested potentials and virials.
pub(super) const RECENT: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct History {
    virial: [Tensor; RECENT - 1],
    potential: [f64; RECENT - 1],
    values: [[f64; 5]; RECENT - 1],
    steps: [u64; RECENT - 1],
}

impl Array<History> {
    #[inline(always)]
    pub(super) fn save(mut self, sample: Observation, need: u32) {
        let index = sample.step as usize % RECENT;
        if index == 0 || self.is_null() {
            return;
        }
        // SAFETY: Only the primary's finish leader uses the array during
        // this launch. It owns the interval preceding the status word.
        let record = &mut unsafe { self.slice_mut(1) }[0];
        let k = index - 1;
        record.steps[k] = sample.step;
        record.values[k] = [
            sample.time,
            sample.kinetic,
            sample.temperature,
            sample.target,
            sample.bath,
        ];
        if need >= 2 {
            record.potential[k] = sample.potential;
        }
        if need >= 3 {
            record.virial[k] = sample.virial;
        }
    }
}

impl History {
    pub fn load(&self, i: usize) -> Observation {
        let [time, kinetic, temperature, target, bath] = self.values[i];
        Observation {
            step: self.steps[i],
            time,
            kinetic,
            temperature,
            target,
            bath,
            potential: self.potential[i],
            virial: self.virial[i],
        }
    }
}

/// Contiguous so a callback gets its status and only the requested
/// observation prefix with one completion boundary. Work without a
/// callback reads just Status.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Completion {
    pub history: History,
    pub status: Status,
    pub obs: Observation,
}

// read_result transfers a suffix of the history, the status and the
// corresponding prefix of the last record. Each suffix must start
// exactly on the first requested field, with no intervening padding.
const _: () = {
    use core::mem::offset_of;
    let records = RECENT - 1;
    let end = offset_of!(Completion, status);
    assert!(end == records * size_of::<Observation>());
    assert!(end == size_of::<History>());
    assert!(end + size_of::<Status>() == offset_of!(Completion, obs));
    assert!(end - offset_of!(History, potential) == records * offset_of!(Observation, virial));
    assert!(end - offset_of!(History, values) == records * offset_of!(Observation, potential));
    assert!(end - offset_of!(History, steps) == records * size_of::<u64>());
};

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy, Default)]
pub(super) struct Change {
    // The host needs only this eight-byte prefix to size the candidate.
    pub n: u32,
    pub error: u32,
    pub id: i64,
    pub cursor: u64,
    pub cutoff: f64,
}

pub(super) const ERROR: usize = 0;
pub(super) const REBUILD: usize = 1;
pub(super) const REQUIRED: usize = 2;
// Reverse slots are valid only after a screen since the last rebuild.
// Zero is always safe, including when a failed configuration clears flags.
pub(super) const MAPPED: usize = 3;
pub(super) const PAIRS: usize = 4;
pub(super) const FLAGS: usize = 5;

pub(super) const OVERLAP: u32 = 1;
pub(super) const BAD_IMAGE: u32 = 2;
pub(super) const BAD_FORCE: u32 = 3;
pub(super) const BAD_KINETIC: u32 = 4;
pub(super) const BAD_STEP: u32 = 5;
pub(super) const BAD_SCALE: u32 = 6;
pub(super) const BAD_THERMAL: u32 = 7;
pub(super) const BAD_CHAIN: u32 = 8;
pub(super) const BAD_SVR: u32 = 9;
pub(super) const BAD_SAMPLE: u32 = 10;
pub(super) const BAD_KICK: u32 = 11;
pub(super) const BAD_CELL: u32 = 12;
pub(super) const BAD_TARGET: u32 = 13;
pub(super) const BAD_WEIGHT: u32 = 14;
pub(super) const BAD_COEFFICIENT: u32 = 15;
pub(super) const BAD_REVERSE: u32 = 16;
// Independent of the error code retained in the failing query.
pub(super) const TARGET_EXPRESSION: u32 = 17;
pub(super) const BAD_DISPLACEMENT: u32 = 18;

#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct View {
    pub n: usize,
    pub begin: usize,
    pub end: usize,
    pub stride: usize,
    pub dt: f64,
    pub skin: f64,
    pub cell: Array<Cell>,
    pub model: Interaction,
    pub pair: Array<[f64; 4]>,
    pub fit: u64,
    pub ranks: usize,
    pub tables: Array<u64>,
    pub source: Array<Input>,
    pub input: Array<Input>,
    pub order: Array<usize>,
    // Disjoint primary-stream scratch for output, group offsets or RDF masks.
    pub packed: Array<Input>,
    pub change: Array<Change>,
    pub original: usize,
    pub next_id: Array<u64>,
    pub atom: Array<Atom>,
    pub p: Array<Vec3>,
    pub v: Array<Vec3>,
    pub f: Array<Vec3>,
    pub reference: Array<Vec3>,
    pub slabs: Array<u32>,
    pub edge: Edges,
    pub degree: Array<u32>,
    pub site: Array<Site>,
    pub kinetic: Array<f64>,
    pub bath: Array<Bath>,
    pub chain: Array<Chain>,
    pub svr: Array<Svr>,
    pub obs: Array<Observation>,
    pub history: Array<History>,
    pub counters: Array<Counts>,
    pub status: Array<Status>,
    pub flags: Array<u32>,
    pub root: Array<u32>,
    // Optional directed pair scratch on the same rank as edge.
    pub exchange: u64,
}

#[inline(always)]
pub(super) fn view(address: u64) -> &'static View {
    // SAFETY: Each private entry point receives a device address of the
    // immutable table. No returned reference escapes its kernel.
    unsafe { &*(address as *const View) }
}

#[inline(always)]
pub(super) fn owner(v: &View, i: usize) -> &View {
    if v.ranks == 1 {
        return v;
    }
    let rank = ((i + 1) * v.ranks - 1) / v.n;
    view(v.tables.get(rank))
}

impl View {
    /// Borrow the tensor without copying the shift metadata into each
    /// thread. Force launches run between cell updates on every rank.
    #[inline(always)]
    pub fn force_cell(&self) -> &Cell {
        // SAFETY: Initialization or isolation published this cell before
        // the force pass. No rank can edit it until the pass completes.
        unsafe { &self.cell.slice(1)[0] }
    }

    /// Graph parameters hold live extents except for an isolated
    /// selection. Its device-side compaction sets n and end together
    /// before the first force pass. The host supplies zero as a marker.
    #[inline(always)]
    pub fn live(mut self, address: u64) -> Self {
        if self.n == 0 {
            let active = view(address);
            self.n = active.n;
            self.end = active.end;
        }
        self
    }

    #[inline(always)]
    pub fn failed(&self) -> bool {
        self.status.get(0).error != 0 || self.status.get(0).required != 0
    }

    #[inline(always)]
    pub fn fail(&self, code: u32) {
        self.flags.raise(ERROR, code)
    }

    // Sample failures stop queued work at the current, completed step.
    // The calling kernel has a single publisher and checked failed().
    pub fn fail_sample(&self, code: u32) {
        let mut status = self.status.get(0);
        status.error = code;
        self.status.set(0, status);
    }
}

impl Array<u64> {
    #[inline(always)]
    pub fn reserve(self, index: usize, n: u64) -> u64 {
        use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU64};
        // SAFETY: Each rank owns one naturally aligned counter. All
        // access during reservation is atomic. The next phase is ordered
        // by the launch stream.
        unsafe { DeviceAtomicU64::from_ptr((self.0 as *mut u64).add(index)) }
            .fetch_add(n, AtomicOrdering::Relaxed)
    }

    #[inline(always)]
    pub fn increment(self, index: usize) {
        self.reserve(index, 1);
    }
}

#[test]
fn packed_neighbors_round_trip_targets_pairs_and_image_bits() {
    assert_eq!(size_of::<PackedEdge>(), 8);
    let components = [0., -0., 1., -1., 2., -3., 4503599627370496.];
    for x in components {
        for y in components {
            for z in components {
                let shift: [f64; 3] = [x, y, z];
                for pair in [
                    0,
                    118 * 118 - 1,
                    PackedEdge::PAIRS - 1,
                    PackedEdge::PAIRS,
                    u32::MAX,
                ] {
                    for target in [0, i32::MAX as u32 - 1] {
                        let key = PackedEdge::encode(Edge {
                            target,
                            pair,
                            shift,
                        });
                        let wide = pair >= PackedEdge::PAIRS || shift.iter().any(|v| v.abs() > 1.);
                        assert_eq!(key.is_wide(), wide);
                        let decoded = key.expand(|| {
                            assert!(wide);
                            shift
                        });
                        assert_eq!((decoded.target, decoded.pair), (target, pair));
                        assert_eq!(decoded.shift.map(f64::to_bits), shift.map(f64::to_bits));
                    }
                }
            }
        }
    }
}
