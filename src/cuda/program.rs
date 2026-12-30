//! One trajectory, partitioned by central atom. The first device owns
//! the integrator and global reductions. Other ranks read the same positions
//! through peer mappings and own disjoint rows, including their list storage.
//! Events order the fork and join. Neither is issued in the single-rank case.
use super::{driver::*, fit::Fit, kernels, storage::*, *};
use crate::{
    Ensemble, Potential, Sample, Settings, Statistics, System, Vec3,
    pair::{Lj, Morse},
    positive,
    simulation::Need,
    thermostat::{Chain, Svr},
};
use cuda_core::{CudaEvent, CudaStream};
use std::cell::{OnceCell, RefCell};
mod edit;
mod feedback;
use feedback::Feedback;
mod isolated;
mod measurement;
#[cfg(test)]
mod probes;
mod samples;
pub(crate) use measurement::Measurement;
pub(crate) use samples::{Queue, Sampler};
pub(crate) mod query;

use crate::Initialization as Initial;

struct Arrays {
    tables: Buffer<u64>,
    cell: Buffer<Cell>,
    source: Arc<Buffer<Input>>,
    shifts: Option<Arc<Buffer<Translation>>>,
    input: Buffer<Input>,
    packed: Buffer<Input>,
    peak: Buffer<f64>,
    order: Buffer<i64>,
    change: Buffer<Change>,
    next_id: Buffer<u64>,
    atom: Buffer<Atom>,
    p: Buffer<Vec3>,
    v: Buffer<Vec3>,
    f: Buffer<Vec3>,
    reference: Buffer<Vec3>,
    degree: Buffer<u32>,
    site: Buffer<Site>,
    kinetic: Buffer<f64>,
    bath: Buffer<Bath>,
    chain: Buffer<Chain>,
    svr: Buffer<Svr>,
    completion: Buffer<Completion>,
    counters: Buffer<Counts>,
}

impl Arrays {
    fn new(
        stream: &CudaStream,
        source: Arc<Buffer<Input>>,
        shifts: Option<Arc<Buffer<Translation>>>,
        h: crate::Tensor,
        cap: usize,
        tables: &[u64],
    ) -> Result<Self> {
        let lattice = Cell {
            h,
            shifts: shifts.as_deref().map_or_else(Array::default, Array::of),
            ..Cell::default()
        };
        Ok(Self {
            tables: Buffer::from_host(stream, tables)?,
            cell: Buffer::from_host(stream, &[lattice, lattice])?,
            source,
            shifts,
            input: allocation(stream, 1)?,
            packed: allocation(stream, cap)?,
            peak: allocation(stream, 1)?,
            // The same space holds a length-prefixed list of selected
            // IDs between edit, force and isolation phases.
            order: allocation(stream, cap + 1)?,
            change: allocation(stream, 1)?,
            next_id: allocation(stream, 2)?,
            atom: allocation(stream, cap)?,
            p: allocation(stream, cap)?,
            v: allocation(stream, cap)?,
            f: allocation(stream, cap)?,
            reference: allocation(stream, cap)?,
            degree: allocation(stream, cap)?,
            site: allocation(stream, cap)?,
            kinetic: allocation(stream, cap)?,
            bath: allocation(stream, 1)?,
            chain: allocation(stream, 1)?,
            svr: allocation(stream, 1)?,
            completion: allocation(stream, 1)?,
            counters: allocation(stream, 1)?,
        })
    }

    fn view(
        &self,
        n: usize,
        model: Interaction,
        options: Settings,
        root: &Buffer<u32>,
        rank: &Rank,
    ) -> View {
        View {
            n,
            begin: rank.begin,
            end: rank.end,
            stride: rank.stride,
            dt: options.dt,
            skin: options.skin,
            cell: Array::of(&self.cell),
            model,
            pair: rank.pair.as_deref().map_or(Array::at(0), Array::of),
            fit: rank.fit.as_ref().map_or(0, Fit::address),
            exchange: rank.exchange.as_ref().map_or(0, Buffer::cu_deviceptr),
            ranks: self.tables.len(),
            tables: Array::of(&self.tables),
            source: Array::of(&self.source),
            input: Array::of(&self.input),
            // Each slot can store either a signed ID or a row index.
            // These phases never overlap, including across peer ranks.
            order: Array::at(self.order.cu_deviceptr()),
            packed: Array::of(&self.packed),
            change: Array::of(&self.change),
            original: self.source.len(),
            next_id: Array::of(&self.next_id),
            atom: Array::of(&self.atom),
            p: Array::of(&self.p),
            v: Array::of(&self.v),
            f: Array::of(&self.f),
            reference: Array::of(&self.reference),
            degree: Array::of(&self.degree),
            edge: Array::of(&rank.edges),
            site: Array::of(&self.site),
            kinetic: Array::of(&self.kinetic),
            bath: Array::of(&self.bath),
            chain: Array::of(&self.chain),
            svr: Array::of(&self.svr),
            obs: self.completion.observation(),
            counters: Array::of(&self.counters),
            status: self.completion.status(),
            root: Array::of(root),
            flags: Array::of(&rank.flags),
        }
    }
}

fn module_advice(error: &cuda_host::EmbeddedModuleError) -> &'static str {
    use cuda_core::DriverError;
    use cuda_host::EmbeddedModuleError::Driver;
    match error {
        Driver(DriverError(sys::cudaError_enum_CUDA_ERROR_JIT_COMPILATION_DISABLED)) => {
            "Enable PTX JIT or assemble a native image with tools/cuda_package.py"
        }
        Driver(DriverError(sys::cudaError_enum_CUDA_ERROR_JIT_COMPILER_NOT_FOUND)) => {
            "Install the driver's PTX compiler or assemble a native image with tools/cuda_package.py"
        }
        Driver(DriverError(sys::cudaError_enum_CUDA_ERROR_UNSUPPORTED_PTX_VERSION)) => {
            "Use a driver that supports the compiled PTX version or a compatible native image"
        }
        Driver(DriverError(sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY)) => {
            "Insufficient device memory to load the CUDA module"
        }
        _ => {
            "Select a compatible CUDA_OXIDE_DEVICE_ARCH and build with tools/cuda-oxide.sh build --release"
        }
    }
}

// Retain a single cuda-core owner per primary context. The pinned runtime
// pools streams by raw context handle and discards that pool on the drop
// of *any* owner. Separate Context::new calls for the same ordinal would
// lose idle stream handles while the loaded module keeps the context alive.
// Only the context and immutable code are shared across live trajectories.
pub(super) fn module(id: usize) -> Result<Arc<kernels::LoadedModule>> {
    use std::{
        collections::BTreeMap,
        sync::{Mutex, OnceLock},
    };
    static MODULES: OnceLock<Mutex<BTreeMap<usize, Arc<kernels::LoadedModule>>>> = OnceLock::new();
    let mut modules = MODULES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(code) = modules.get(&id) {
        code.context.bind_to_thread()?;
        return Ok(code.clone());
    }
    let context =
        CudaContext::new(id).map_err(|e| Error(format!("CUDA device {id} unavailable: {e}")))?;
    device_requirements(&context)?;
    let code = Arc::new(kernels::load(&context).map_err(|e| {
        let target = option_env!("CUDA_OXIDE_TARGET").unwrap_or("unspecified");
        let hardware = context
            .compute_capability()
            .map(|(major, minor)| format!("{major}.{minor}"))
            .unwrap_or_else(|_| "unknown".into());
        Error(format!(
            "CUDA device {} (compute capability {hardware}) cannot load the embedded kernels for \
             target {target} ({e}). {}",
            context.ordinal(),
            module_advice(&e)
        ))
    })?);
    modules.insert(id, code.clone());
    Ok(code)
}

struct Rank {
    multiprocessors: usize,
    fit: Option<Fit>,
    pair: Option<Arc<Buffer<[f64; 4]>>>,
    code: Arc<kernels::LoadedModule>,
    stream: Arc<CudaStream>,
    event: CudaEvent,
    table: Buffer<View>,
    flags: Buffer<u32>,
    edges: Buffer<Edge>,
    exchange: Option<Buffer<Exchange>>,
    begin: usize,
    end: usize,
    stride: usize,
}

impl Rank {
    fn new(
        code: &Arc<kernels::LoadedModule>,
        begin: usize,
        end: usize,
        stride: usize,
    ) -> Result<Self> {
        Self::allocate(code, code.context.new_stream()?, begin, end, stride)
    }
    fn allocate(
        code: &Arc<kernels::LoadedModule>,
        stream: Arc<CudaStream>,
        begin: usize,
        end: usize,
        stride: usize,
    ) -> Result<Self> {
        let context = stream.context();
        debug_assert!(Arc::ptr_eq(&code.context, context));
        Ok(Self {
            multiprocessors: context.multiprocessor_count()? as usize,
            fit: None,
            pair: None,
            code: code.clone(),
            event: context.new_event()?,
            table: allocation(&stream, 1)?,
            flags: allocation(&stream, FLAGS)?,
            edges: allocation(&stream, (end - begin) * stride)?,
            exchange: None,
            begin,
            end,
            stride,
            stream,
        })
    }
    // A row takes a warp. With the register use of the exact pair
    // and image kernels, about eight warps can run per SM at once.
    fn rows_per_wave(&self) -> usize {
        8 * self.multiprocessors
    }

    fn row_grid(&self, rebuild_every_step: bool) -> cuda_core::LaunchConfig {
        // For short grids, let each warp finish independently to
        // spread the last rows over more SMs. Unbuffered builds
        // benefit from this even on longer image sweeps.
        let n = self.end - self.begin;
        let block = if n < 2 * self.rows_per_wave() || rebuild_every_step {
            32
        } else {
            128
        };
        grid(n * 32, block)
    }

    /// The launch extent bounds the live row count. The latter is a
    /// device value for an isolated selection. In both cases each center
    /// has a complete list before entering the same force program.
    fn forces(&self, family: u32, level: u32) -> Result<()> {
        let n = self.end - self.begin;
        let grid = self.row_grid(false);
        // SAFETY: Each row has one owner. The screened pair kernel
        // may also write the unique reverse slot in another local row.
        // Its consumer runs later on the same stream. The rank retains
        // every allocation until all readers have joined.
        unsafe {
            if let Some(fit) = &self.fit {
                fit.evaluate(&self.code, &self.stream, self.addr(), n, level)?;
            } else {
                // The extra screen only pays on larger grids.
                // Samples that need energy use the full law directly.
                let screened = level < 2 && n >= self.rows_per_wave();
                let code = &self.code;
                let stream = &self.stream;
                let addr = self.addr();
                if family == 0 {
                    if screened {
                        code.screen_lj(stream, grid, addr)?;
                    }
                    code.lennard_jones(stream, grid, addr, level, screened as u32)?;
                } else {
                    if screened {
                        code.screen_morse(stream, grid, addr)?;
                    }
                    code.morse(stream, grid, addr, level, screened as u32)?;
                }
            }
        }
        Ok(())
    }
    fn addr(&self) -> u64 {
        self.table.cu_deviceptr()
    }
}

fn mode(e: Ensemble) -> u32 {
    match e {
        Ensemble::Nve => 0,
        Ensemble::NoseHoover { .. } => 1,
        Ensemble::Svr { .. } => 2,
    }
}

fn numerical(code: u32) -> Result<()> {
    match code {
        0 => Ok(()),
        OVERLAP => invalid("overlapping atoms or periodic images"),
        BAD_WEIGHT => invalid("scaled NEP4 weight is not representable"),
        BAD_COEFFICIENT => invalid("underflow or overflow normalizing a NEP4 basis coefficient"),
        BAD_REVERSE => invalid("incomplete reverse periodic environment"),
        BAD_IMAGE => invalid("position is outside representable periodic image range"),
        BAD_FORCE => invalid("non-finite force. Check timestep and pair distances"),
        BAD_KINETIC => invalid("non-finite kinetic energy"),
        BAD_DISPLACEMENT => invalid("non-finite displacement during integration"),
        BAD_STEP => invalid("non-finite velocities or positions during integration"),
        BAD_SCALE => invalid("thermostat produced an invalid velocity scale"),
        BAD_THERMAL => invalid("thermal velocity variance is not representable"),
        BAD_CHAIN => invalid("thermostat chain inertia or substep count is not representable"),
        BAD_SVR => {
            invalid("SVR needs nonzero initial velocities and positive finite noise variance")
        }
        BAD_SAMPLE => invalid("non-finite sample. Check timestep and pair distances"),
        BAD_KICK => invalid("invalid timestep to mass ratio"),
        BAD_CELL => invalid("neighbor search range or system size is not representable"),
        BAD_TARGET => invalid("target temperature and coupling time must be positive and finite"),
        _ => invalid(format!("CUDA numerical failure {code}")),
    }
}

#[derive(Default)]
struct Readbacks {
    sample: OnceCell<Observation>,
    kinetic: OnceCell<f64>,
    target: OnceCell<f64>,
}

/// Only an explicit read populates this cache. Once a step starts,
/// the previous output becomes storage for the next requested frame.
/// Nothing reads those positions, velocities or forces until the new
/// transfer succeeds. A failed transfer discards the partial output.
struct Snapshot<T> {
    current: OnceCell<T>,
    previous: std::cell::Cell<Option<T>>,
}

impl<T> Snapshot<T> {
    fn new() -> Self {
        Self {
            current: OnceCell::new(),
            previous: std::cell::Cell::new(None),
        }
    }

    fn advance(&mut self) {
        if let Some(value) = self.current.take() {
            *self.previous.get_mut() = Some(value);
        }
    }

    fn read(&self, refresh: impl FnOnce(Option<T>) -> Result<T>) -> Result<&T> {
        if let Some(value) = self.current.get() {
            return Ok(value);
        }
        let value = refresh(self.previous.take())?;
        Ok(self.current.get_or_init(|| value))
    }
}

const BATCH: u64 = 8;
const LEVELS: usize = Need::Full as usize + 1;

/// A snapshot is created only on an explicit read. These caches never feed
/// the next MD step, including when a segment ends on an observation.
pub(crate) struct Resident {
    // Drop captured handles before any of the addresses they contain.
    graphs: [[Option<Replay>; LEVELS]; 2],
    pub trajectory: u64,
    pub edits: u64,
    storage_revision: u64,
    pub results: u64,
    scratch: RefCell<Option<Box<Resident>>>,
    isolation: RefCell<Option<Box<isolated::Workspace>>>,
    placement: Option<Box<query::PlacementProgram>>,
    events: Option<Buffer<placement::Event>>,
    ranks: Vec<Rank>,
    data: Arrays,
    model: Interaction,
    pub n: usize,
    pub options: Settings,
    pub step: u64,
    pub observed: Need,
    pub driven: u32,
    feedback: Option<Feedback>,
    device_target: bool,
    pub target_need: Need,
    symbols: Vec<String>,
    host: Snapshot<System>,
    forces: Snapshot<Vec<Vec3>>,
    observation: Readbacks,
}

impl Drop for Resident {
    fn drop(&mut self) {
        // A submission error or unwind can leave a partially queued fork.
        // Drain all peer work before freeing allocations in any context.
        if self.ranks.len() > 1 {
            for rank in &self.ranks {
                let _ = rank.stream.synchronize();
            }
        }
    }
}

impl Resident {
    pub fn new(
        system: System,
        potential: Potential,
        options: Settings,
        selected: CudaDevices,
        initial: Initial,
    ) -> Result<Self> {
        if options.workers != 1 {
            return invalid("CUDA requires one host worker. Select GPUs with Backend::cuda");
        }
        if !positive(options.dt) || !options.skin.is_finite() || options.skin < 0. {
            return invalid("expected a positive finite timestep and a finite nonnegative skin");
        }
        system.validate()?;
        options.ensemble.validate_parameters(options.dt)?;
        let repeats = initial.repeats.unwrap_or([1; 3]);
        let n = repeats
            .iter()
            .try_fold(system.ids.len(), |n, &k| n.checked_mul(k))
            .filter(|&n| n > 0 && n <= i32::MAX as usize)
            .ok_or_else(|| Error("invalid replication factors".into()))?;
        let (temp, seed) = initial.thermal.unwrap_or((0., 0));
        if initial.thermal.is_some() && !positive(temp) {
            return invalid("expected positive temperature in K");
        }
        let mut symbols = Vec::new();
        let mut fit = None;
        let model = match potential {
            Potential::LennardJones {
                epsilon,
                sigma,
                cutoff,
            } => {
                // Validate static input exactly as on the CPU. The GPU gets
                // the original parameters and prepares its own coefficients.
                Lj::new(epsilon, sigma, cutoff)?;
                Interaction {
                    family: 0,
                    p: [epsilon, sigma, 0., 0.],
                    cutoff,
                }
            }
            Potential::Morse {
                depth,
                alpha,
                equilibrium,
                cutoff,
            } => {
                Morse::new(depth, alpha, equilibrium, cutoff)?;
                Interaction {
                    family: 1,
                    p: [depth, alpha, equilibrium, 0.],
                    cutoff,
                }
            }
            Potential::Nep4(model) => {
                symbols = model.species().to_vec();
                fit = Some(model);
                Interaction {
                    family: 2,
                    // The lattice kernel examines only present species.
                    cutoff: 0.,
                    p: [0.; 4],
                }
            }
        };
        let mut source = Vec::with_capacity(system.ids.len());
        for (i, symbol) in system.species.iter().enumerate() {
            let species = if let Some(species) = symbols.iter().position(|s| s == symbol) {
                species
            } else if fit.is_some() {
                return invalid(format!("element {symbol:?} missing in NEP4 model"));
            } else {
                symbols.push(symbol.clone());
                symbols.len() - 1
            };
            source.push(Input {
                p: system.positions[i],
                v: system.velocities[i],
                mass: system.masses[i],
                id: system.ids[i],
                species,
            });
        }
        let modules = programs(selected)?;
        let mut ranks = Vec::with_capacity(modules.len());
        for (r, code) in modules.iter().enumerate() {
            let begin = r * n / modules.len();
            let end = (r + 1) * n / modules.len();
            let mut rank = Rank::new(code, begin, end, 64)?;
            if let Some(model) = &fit {
                rank.fit = Some(Fit::new(&rank.stream, model, end - begin, 64)?);
            } else {
                rank.pair = Some(Arc::new(allocation(&rank.stream, 1)?));
            }
            ranks.push(rank);
        }
        let main = &ranks[0];
        let tables = ranks.iter().map(Rank::addr).collect::<Vec<_>>();
        let source = Arc::new(Buffer::from_host(&main.stream, &source)?);
        // One immutable translation table for the replicated lattice.
        // Its lifetime spans all candidate and isolated buffers. Peer
        // reads follow the same setup event as the cell and positions.
        let shifts = if fit.is_none() {
            Some(Arc::new(allocation(&main.stream, TRANSLATIONS)?))
        } else {
            None
        };
        let data = Arrays::new(
            &main.stream,
            source,
            shifts,
            system.cell.vectors(),
            n,
            &tables,
        )?;
        let observed = options.sampling.at(0);
        let mut state = Self {
            graphs: Default::default(),
            trajectory: crate::simulation::next_trajectory(),
            edits: 0,
            storage_revision: 0,
            results: 0,
            scratch: RefCell::new(None),
            isolation: RefCell::new(None),
            placement: None,
            events: None,
            ranks,
            data,
            model,
            n,
            options,
            step: 0,
            observed,
            driven: 0,
            device_target: false,
            feedback: None,
            target_need: Need::Forces,
            symbols,
            host: Snapshot::new(),
            forces: Snapshot::new(),
            observation: Readbacks::default(),
        };
        state.tables()?;
        for rank in &state.ranks {
            if let Some(fit) = &rank.fit {
                fit.prepare(&rank.code, &rank.stream, &rank.table)?;
            } else {
                // SAFETY: Each pair rank has one coefficient block. It is
                // written once before any force launch or trial can read it.
                unsafe {
                    rank.code
                        .prepare_pair(&rank.stream, grid(1, 1), rank.addr())?;
                }
            }
        }
        let root = &state.ranks[0];
        let [a, b, c] = repeats;
        // SAFETY: The source has n/(abc) rows. The cell step precedes the
        // per-row expansion on this stream. No peer work can start yet.
        unsafe {
            root.code
                .lattice(&root.stream, grid(1, 1), root.addr(), a, b, c)?;
            root.code
                .initialize(&root.stream, grid(n, 128), root.addr(), b, c, temp, seed)?;
        }
        if root.fit.is_some() {
            // SAFETY: Initialization and parameter preparation precede this
            // validation. Each lane examines the species of one live atom.
            unsafe {
                root.code
                    .nep_check(&root.stream, grid(n, 128), root.addr())?;
            }
        }
        state.evaluate(observed, false)?;
        state.complete(options.sampling, Some(observed))?;
        state.switch(options.ensemble)?;
        Ok(state)
    }

    fn check_links(&self) -> Result<()> {
        // Check directions again whenever ownership or storage changes.
        // Capability and context lifetimes are fixed. Every workspace
        // growth separately checks available local memory.
        for (from, to) in links(self.ranks.len()) {
            peer_link(
                self.ranks[from].stream.context(),
                self.ranks[to].stream.context(),
                true,
            )?;
        }
        Ok(())
    }

    fn tables(&mut self) -> Result<()> {
        self.check_links()?;
        for i in 0..self.ranks.len() {
            let rank = &mut self.ranks[i];
            // A cached edit can change the live extent without replacing
            // the table. Cover its entire edge allocation. A stride change
            // replaces that allocation and may leave too few rows to
            // screen, even when the new allocation contains more edges.
            rank.exchange = None;
            let cap = rank.edges.len();
            // Sampling energy or virial at every step bypasses
            // the screen entirely. Protocol segments can request
            // individual full steps and still share other steps.
            if rank.pair.is_some()
                && self.options.skin > 0.
                && !matches!(
                    self.options.sampling,
                    crate::Sampling::Energy(1) | crate::Sampling::Full(1)
                )
                && cap / rank.stride >= rank.rows_per_wave()
            {
                rank.exchange = Some(allocation(&rank.stream, cap)?);
            }
            let table = self.data.view(
                self.n,
                self.model,
                self.options,
                &self.ranks[0].flags,
                &self.ranks[i],
            );
            let rank = &mut self.ranks[i];
            rank.table.copy_from_host(&rank.stream, &[table])?;
        }
        Ok(())
    }

    fn evaluate(&self, need: Need, advance: bool) -> Result<()> {
        let root = &self.ranks[0];
        let level = need as u32;
        let mode = mode(self.options.ensemble);
        if self.ranks.len() > 1 || !advance {
            // Freeze input failures before any rank can overwrite its
            // local flags. All peers observe this status through the fork
            // event. The next writer is finish, after the last join.
            // SAFETY: One owner updates one status in the primary stream.
            unsafe {
                root.code
                    .check_input(&root.stream, grid(1, 1), root.addr())?;
            }
        }
        if self.ranks.len() > 1 {
            root.event.record(&root.stream)?;
        }
        for (i, rank) in self.ranks.iter().enumerate() {
            if i > 0 {
                peer_wait(&rank.stream, &root.event)?;
            }
            let n = rank.end - rank.begin;
            let grid = rank.row_grid(self.options.skin == 0.);
            // SAFETY: Each warp has one central row. The neighbor kernel
            // sets the capacity flag before force can read a truncated row.
            // Every rank has direct access to the primary arrays.
            unsafe {
                // A second launch pays for itself when the rank has
                // enough warps of candidate pairs. With a buffered list
                // most launches are idle, so require a longer sweep.
                let warps = if self.options.skin == 0. { 8 } else { 32 };
                let screen =
                    n.saturating_mul(self.n) >= (warps * rank.multiprocessors).saturating_pow(2);
                if screen {
                    rank.code.candidate_rows(&rank.stream, grid, rank.addr())?;
                }
                rank.code
                    .neighbors(&rank.stream, grid, rank.addr(), u32::from(screen))?;
                rank.forces(self.model.family, level)?;
            }
            if i > 0 {
                rank.event.record(&rank.stream)?;
            }
        }
        for rank in &self.ranks[1..] {
            peer_wait(&root.stream, &rank.event)?;
            // SAFETY: The producer event precedes this one-thread peer read.
            unsafe {
                root.code
                    .join(&root.stream, grid(1, 1), root.addr(), rank.addr())?;
            }
        }
        // SAFETY: The primary stream now owns all rows. One warp performs
        // the final reduction. Kicks and scaling have unique atom writers.
        unsafe {
            if root.fit.is_some() {
                root.code
                    .nep_assemble(&root.stream, grid(self.n * 32, 128), root.addr(), level)?;
            }
            let reduce = mode != 0 || level != 0 || !advance;
            if advance {
                root.code.kick(
                    &root.stream,
                    grid(self.n, 128),
                    root.addr(),
                    u32::from(reduce),
                )?;
            }
            if !reduce {
                root.code
                    .finish_nve(&root.stream, grid(32, 32), root.addr())?;
                return Ok(());
            }
            root.code.finish(
                &root.stream,
                grid(32, 32),
                root.addr(),
                mode,
                level,
                u32::from(advance),
            )?;
            if advance && mode != 0 {
                root.code
                    .scale(&root.stream, grid(self.n, 128), root.addr())?;
            }
        }
        Ok(())
    }

    pub fn set_ramp(&mut self, end: f64, duration: f64) -> Result<()> {
        let root = &self.ranks[0];
        // SAFETY: The caller has validated both values at the segment boundary.
        unsafe {
            root.code
                .ramp(&root.stream, grid(1, 1), root.addr(), end, duration)?;
        }
        self.graphs = Default::default();
        self.driven = 1;
        self.feedback = None;
        self.device_target = true;
        self.target_need = Need::Kinetic;
        Ok(())
    }

    fn enqueue(&self, need: Need) -> Result<()> {
        let root = &self.ranks[0];
        let mode = mode(self.options.ensemble);
        // SAFETY: This stream owns the thermostat and velocities, one
        // writer per atom for the drift and one for the global scale.
        unsafe {
            if mode == 1 || self.driven != 0 {
                let (t, out) = if let Some(f) = &self.feedback {
                    f.evaluate(self)?
                } else {
                    (0, 0)
                };
                root.code
                    .control(&root.stream, grid(1, 1), root.addr(), self.driven, t, out)?;
            }
            root.code
                .drift(&root.stream, grid(self.n, 128), root.addr(), mode)?;
        }
        self.evaluate(need, true)
    }

    /// Cache one step and a block of steps per reduction level. A multi-device
    /// program uses the same enqueue sequence with its explicit inter-rank
    /// fork and join. Neither path captures a host-side numerical action.
    fn submit(&mut self, need: Need, batch: bool) -> Result<()> {
        if self.ranks.len() != 1 {
            return self.enqueue(need);
        }
        let block = usize::from(batch);
        let index = need as usize;
        if self.graphs[block][index].is_none() {
            // SAFETY: Resident owns all views, parameter tables, stream and
            // feedback registers. Growth, edits and prescription changes
            // retire the graphs after completing the previous segment.
            let graph = unsafe {
                Replay::capture(&self.ranks[0].stream, || {
                    for _ in 0..if batch { BATCH } else { 1 } {
                        self.enqueue(need)?;
                    }
                    Ok(())
                })?
            };
            self.graphs[block][index] = Some(graph);
        }
        self.graphs[block][index].as_ref().unwrap().launch()
    }

    fn complete(&mut self, sampling: crate::Sampling, evaluation: Option<Need>) -> Result<u64> {
        self.complete_window(sampling, evaluation, None, None)
    }

    fn complete_window(
        &mut self,
        sampling: crate::Sampling,
        evaluation: Option<Need>,
        mut queue: Option<&mut Queue>,
        requested_step: Option<u64>,
    ) -> Result<u64> {
        let advance = evaluation.is_none();
        let requested = requested_step.map_or(Need::Forces, |step| sampling.at(step));
        loop {
            let completion = read_result(
                &self.ranks[0].stream,
                &self.data.completion,
                Request::Complete(requested),
            )?;
            let status = completion.status;
            // Cross-context events order memory access. A fault belongs to
            // the originating context, so check that stream at the same
            // completion boundary before accepting any result or resizing.
            for rank in &self.ranks[1..] {
                rank.stream.synchronize().map_err(|e| {
                    Error(format!(
                        "CUDA device {} failed to complete its trajectory work: {e}",
                        rank.stream.context().ordinal()
                    ))
                })?;
            }
            if !advance && status.error == BAD_KINETIC {
                return invalid("non-finite initial kinetic energy");
            }
            if status.error != 0 && advance {
                self.step = status.step;
                if let Some(q) = queue.as_mut() {
                    q.failure(self, status.error)?;
                }
                self.observed = sampling.at(self.step);
                if matches!(
                    status.error,
                    TARGET_EXPRESSION | BAD_CHAIN | BAD_SVR | BAD_TARGET
                ) && let Some(f) = &self.feedback
                {
                    return Err(f.failure(self, status));
                }
            }
            numerical(status.error)?;
            if status.required == 0 {
                // Storage growth can stop a queued window before the
                // requested boundary. Never publish an intermediate sample.
                if requested > Need::Forces && requested_step == Some(status.step) {
                    self.cache_observation(completion.obs);
                }
                return Ok(status.step);
            }
            self.graphs = Default::default();
            let stride = (status.required as usize).next_power_of_two();
            for rank in &mut self.ranks {
                rank.stride = stride;
                rank.edges = allocation(&rank.stream, (rank.end - rank.begin) * stride)?;
                if let Some(fit) = &mut rank.fit {
                    fit.resize(&rank.stream, rank.end - rank.begin, stride)?;
                }
                let mut flags = [0; FLAGS];
                flags[REBUILD] = 1;
                rank.flags.copy_from_host(&rank.stream, &flags)?;
            }
            self.data.completion.resume(&self.ranks[0].stream)?;
            self.tables()?;
            self.storage_revision += 1;
            let interrupted = status.step + u64::from(advance);
            self.evaluate(
                evaluation.unwrap_or_else(|| {
                    sampling
                        .at(interrupted)
                        .max(self.target_need)
                        .max(queue.as_ref().map_or(Need::Forces, |q| q.need(interrupted)))
                }),
                advance,
            )?;
            if let Some(q) = queue.as_mut() {
                q.resume(self, interrupted)?;
            }
        }
    }

    pub fn run(
        &mut self,
        target: u64,
        sampling: crate::Sampling,
        observe: Option<&mut crate::simulation::Callback<'_>>,
    ) -> Result<()> {
        if let Some(callback) = observe {
            self.callbacks(target, sampling, |gpu, sample| {
                callback(crate::Frame {
                    sample,
                    system: gpu.system()?,
                    forces: gpu.forces()?,
                });
                Ok(())
            })
        } else {
            self.advance(target, sampling, false)
        }
    }

    pub fn run_samples(&mut self, target: u64, mut observe: impl FnMut(Sample)) -> Result<()> {
        self.callbacks(target, self.options.sampling, |_, sample| {
            observe(sample);
            Ok(())
        })
    }

    fn callbacks(
        &mut self,
        target: u64,
        sampling: crate::Sampling,
        mut observe: impl FnMut(&Self, Sample) -> Result<()>,
    ) -> Result<()> {
        let period = match sampling {
            crate::Sampling::None => return self.advance(target, sampling, false),
            crate::Sampling::Kinetic(n) | crate::Sampling::Energy(n) | crate::Sampling::Full(n) => {
                n
            }
        };
        while self.step < target {
            let next = self
                .step
                .saturating_add(period - self.step % period)
                .min(target);
            self.advance(next, sampling, true)?;
            if let Some(sample) = self.sample()? {
                observe(self, sample)?;
            }
        }
        Ok(())
    }

    fn advance(&mut self, target: u64, sampling: crate::Sampling, callback: bool) -> Result<()> {
        if self.step == target {
            return Ok(());
        }
        self.host.advance();
        self.forces.advance();
        self.observation = Readbacks::default();
        // A larger graph amortizes launch cost in short pair kernels.
        // Its recording overhead outweighs the gain for a few steps and
        // the longer NEP sweeps. Keep the same reduction order either way.
        let batchable = self.ranks.len() == 1
            && self.ranks[0].fit.is_none()
            && target - self.step >= BATCH * BATCH;
        while self.step < target {
            let mut step = self.step;
            while step < target {
                let need = sampling.at(step + 1).max(self.target_need);
                let batch = batchable
                    && target - step >= BATCH
                    && (2..=BATCH).all(|k| sampling.at(step + k).max(self.target_need) == need);
                self.submit(need, batch)?;
                step += if batch { BATCH } else { 1 };
            }
            self.step = self.complete_window(sampling, None, None, callback.then_some(target))?;
        }
        self.observed = sampling.at(target);
        Ok(())
    }

    fn cache_observation(&self, obs: Observation) {
        let _ = self.observation.sample.set(obs);
        let _ = self.observation.kinetic.set(obs.kinetic);
        let _ = self.observation.target.set(obs.target);
    }

    fn observation(&self) -> Result<Observation> {
        if let Some(obs) = self.observation.sample.get() {
            return Ok(*obs);
        }
        let obs = read_result(
            &self.ranks[0].stream,
            &self.data.completion,
            Request::Sample(self.observed),
        )?
        .obs;
        self.cache_observation(obs);
        Ok(obs)
    }

    fn ensure_kinetic(&self) -> Result<()> {
        if self.step != 0
            && self.observed == Need::Forces
            && mode(self.options.ensemble) == 0
            && self.observation.kinetic.get().is_none()
        {
            let r = &self.ranks[0];
            // SAFETY: One warp owns the observation after the final kick.
            // No position, velocity, thermostat or counter is modified.
            unsafe {
                r.code.refresh_kinetic(&r.stream, grid(32, 32), r.addr())?;
            }
        }
        Ok(())
    }

    pub fn kinetic(&self) -> Result<f64> {
        if let Some(&k) = self.observation.kinetic.get() {
            return Ok(k);
        }
        self.ensure_kinetic()?;
        let k = read_result(
            &self.ranks[0].stream,
            &self.data.completion,
            Request::Kinetic,
        )?
        .obs
        .kinetic;
        if !k.is_finite() {
            numerical(BAD_KINETIC)?;
        }
        let _ = self.observation.kinetic.set(k);
        Ok(k)
    }

    pub fn sample(&self) -> Result<Option<Sample>> {
        if self.observed == Need::Forces {
            return Ok(None);
        }
        let obs = self.observation()?;
        let mode = mode(self.options.ensemble);
        Ok(Some(Sample {
            step: obs.step,
            time: obs.time,
            kinetic: obs.kinetic,
            temperature: obs.temperature,
            target_temperature: (mode != 0).then_some(obs.target),
            potential: (self.observed >= Need::Energy).then_some(obs.potential),
            virial: (self.observed == Need::Full).then_some(obs.virial),
            bath_energy: (mode == 1).then_some(obs.bath),
        }))
    }

    pub fn current_options(&self) -> Result<Settings> {
        let mut options = self.options;
        if self.device_target {
            let t = if let Some(&t) = self.observation.target.get() {
                t
            } else {
                let value = read_result(
                    &self.ranks[0].stream,
                    &self.data.completion,
                    Request::Target,
                )?
                .obs
                .target;
                let _ = self.observation.target.set(value);
                value
            };
            options.ensemble = options.ensemble.with_temperature(t)?;
        }
        Ok(options)
    }

    pub fn stats(&self) -> Result<Statistics> {
        let c = read(&self.ranks[0].stream, &self.data.counters)?;
        Ok(Statistics {
            particle_edits: self.edits,
            neighbor_builds: c.builds,
            buffered_entries: c.entries as usize,
            force_evaluations: c.forces,
            energy_evaluations: c.energies,
            virial_evaluations: c.virials,
            active_workers: self.ranks.len(),
            #[cfg(feature = "profile-workers")]
            profile: Default::default(),
        })
    }

    pub fn system(&self) -> Result<&System> {
        let stream = &self.ranks[0].stream;
        self.host.read(|previous| {
            if let Some(mut output) = previous {
                // Cell and row metadata are immutable between population
                // changes. Refresh both state vectors, even after a gap
                // with no frame requests or an ensemble switch.
                debug_assert_eq!(output.positions.len(), self.n);
                read_into(stream, &self.data.p, 0, &mut output.positions)?;
                read_into(stream, &self.data.v, 0, &mut output.velocities)?;
                return Ok(output);
            }
            let cell = prefix(stream, &self.data.cell, 1)?[0];
            let atoms = prefix(stream, &self.data.atom, self.n)?;
            Ok(System {
                cell: crate::Cell::prepared(cell.h, cell.inv, cell.volume),
                ids: atoms.iter().map(|a| a.id).collect(),
                masses: atoms.iter().map(|a| a.mass).collect(),
                species: atoms
                    .iter()
                    .map(|a| self.symbols[a.species].clone())
                    .collect(),
                positions: prefix(stream, &self.data.p, self.n)?,
                velocities: prefix(stream, &self.data.v, self.n)?,
            })
        })
    }

    pub fn forces(&self) -> Result<&[Vec3]> {
        let stream = &self.ranks[0].stream;
        self.forces
            .read(|previous| {
                if let Some(mut output) = previous {
                    debug_assert_eq!(output.len(), self.n);
                    read_into(stream, &self.data.f, 0, &mut output)?;
                    Ok(output)
                } else {
                    prefix(stream, &self.data.f, self.n)
                }
            })
            .map(Vec::as_slice)
    }
}

#[cfg(test)]
impl Resident {
    /// Explicit validation readback. Inspect every actual directed row
    /// on the GPU that owns it, including secondary ranks and self images.
    pub(crate) fn directed_images(&self) -> Result<Vec<(usize, usize, [i64; 3])>> {
        let degree = prefix(&self.ranks[0].stream, &self.data.degree, self.n)?;
        let mut images = Vec::new();
        for r in &self.ranks {
            let edges = prefix(&r.stream, &r.edges, (r.end - r.begin) * r.stride)?;
            for i in r.begin..r.end {
                let base = (i - r.begin) * r.stride;
                assert!(degree[i] as usize <= r.stride);
                for e in &edges[base..base + degree[i] as usize] {
                    let shift = e.shift.map(|x| x as i64);
                    assert_eq!(e.shift, shift.map(|x| x as f64));
                    images.push((i, e.j, shift));
                }
            }
        }
        Ok(images)
    }
}

#[test]
fn pair_trajectory() {
    use crate::{Sampling, Simulation};
    let mut system = System::new(
        crate::Cell::orthorhombic([12.; 3]).unwrap(),
        ["Ar"; 3],
        vec![[0.; 3], [3.6, 0., 0.], [8., 1., 0.]],
    )
    .unwrap();
    let law = Potential::LennardJones {
        epsilon: 0.01032,
        sigma: 3.405,
        cutoff: 8.5,
    };
    let options = Settings {
        ensemble: Ensemble::NoseHoover {
            temperature: 120.,
            tau: 50.,
        },
        ..Settings::default()
    };
    let devices = probes::devices();
    let mut device = Resident::new(
        system.clone(),
        law.clone(),
        Settings {
            backend: crate::Backend::Cuda(devices),
            ..options
        },
        devices,
        Initial {
            thermal: Some((150., 13)),
            repeats: None,
        },
    )
    .unwrap();
    system.thermalize(150., 13).unwrap();
    let mut cpu = Simulation::new(system, law, options).unwrap();
    for step in 0..=10 {
        if step != 0 {
            cpu.advance(1).unwrap();
            device.advance(step, Sampling::Full(1), false).unwrap();
        }
        let x = device.sample().unwrap().unwrap();
        let reference = cpu.sample().unwrap();
        assert_eq!(x.step, step);
        assert!(
            (x.kinetic - reference.kinetic).abs() < 1e-12,
            "{x:?} {reference:?}"
        );
        assert!(
            (x.potential.unwrap() - reference.potential.unwrap()).abs() < 1e-12,
            "{x:?} {reference:?}"
        );
        for (f, g) in device
            .forces()
            .unwrap()
            .iter()
            .flatten()
            .zip(cpu.forces().iter().flatten())
        {
            assert!((f - g).abs() < 1e-12, "{f} != {g}");
        }
        let s = device.system().unwrap();
        assert_eq!(s.ids, cpu.system().ids);
        for (a, b) in s
            .positions
            .iter()
            .flatten()
            .zip(cpu.system().positions.iter().flatten())
        {
            assert!((a - b).abs() < 1e-12, "{a} != {b}");
        }
    }
    assert_eq!(device.stats().unwrap().force_evaluations, 11);
}

#[test]
fn a_failed_snapshot_refresh_never_publishes_partial_data() -> Result<()> {
    let mut snapshot = Snapshot::new();
    let first = snapshot.read(|_| Ok(vec![1, 2]))?;
    let allocation = first.as_ptr();
    snapshot.advance();
    snapshot.advance();
    let result = snapshot.read(|previous| {
        let mut output = previous.unwrap();
        assert_eq!(allocation, output.as_ptr());
        output[0] = 3;
        invalid("failed second read")
    });
    assert!(result.is_err());
    let complete = snapshot.read(|previous| {
        assert!(previous.is_none());
        Ok(vec![4, 5])
    })?;
    assert_eq!(complete, &[4, 5]);
    assert!(std::ptr::eq(complete, snapshot.read(|_| unreachable!())?));
    Ok(())
}
