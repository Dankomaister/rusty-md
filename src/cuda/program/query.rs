//! Lower selections and numeric data dependencies once. Every nested group
//! gets a stable mask slot and each consumer follows the producing kernel.
mod placement;
mod value;
use super::{Resident, Result, driver::*, invalid, storage::*};
use crate::cuda::{kernels::LoadedModule, query::*, region::*};
use crate::spatial::{AtomProperty, Group, Selection};
pub(super) use placement::PlacementProgram;
pub(crate) use placement::ScriptEdit;
use std::sync::{Arc, MutexGuard};
pub(crate) use value::{Formula, Publication, TrialTest};

pub(crate) struct Snapshot {
    ids: Buffer<i64>,
}

#[derive(Clone, Copy)]
enum Launch {
    Scalar(usize, usize),
    Peak(usize),
    Reduce(usize, u32),
    Moments(usize, u32),
    Isolate(usize, u32),
    Mask(usize),
    Inside(usize),
    Resolve {
        begin: usize,
        end: usize,
        draw: u64,
        project: bool,
    },
}

pub(crate) struct Builder<'a> {
    pub gpu: &'a Resident,
    ops: Vec<Op>,
    specs: Vec<Spec>,
    periods: usize,
    launches: Vec<Launch>,
    captures: Vec<Arc<Snapshot>>,
    masks: usize,
    groups: Vec<(usize, u32, usize)>,
    reduced: Vec<(usize, u32)>,
    centers: Vec<(usize, u32)>,
    isolated: Vec<u32>,
    guard: u32,
    pub scope: usize,
    pub visible: crate::simulation::Need,
    sensitive: bool,
    publications: Vec<Publication>,
}

impl<'a> Builder<'a> {
    pub fn new(gpu: &'a Resident) -> Self {
        Self {
            gpu,
            ops: Vec::new(),
            specs: Vec::new(),
            periods: 0,
            launches: Vec::new(),
            masks: 0,
            captures: Vec::new(),
            groups: Vec::new(),
            reduced: Vec::new(),
            centers: Vec::new(),
            isolated: Vec::new(),
            guard: 0,
            scope: 0,
            visible: gpu.observed,
            sensitive: false,
            publications: Vec::new(),
        }
    }
    pub fn group(&mut self, g: &Group) -> Result<usize> {
        let id = g.identity();
        if let Some((_, _, slot)) = self
            .groups
            .iter()
            .find(|(k, guard, _)| *k == id && (*guard == 0 || *guard == self.guard))
        {
            return Ok(*slot);
        }
        let slot = g.compile(self)?;
        self.groups.push((id, self.guard, slot));
        Ok(slot)
    }
    pub fn shape(&mut self, mut spec: Spec) -> usize {
        spec.guard = self.guard;
        let slot = self.specs.len();
        if spec.code >= UNION {
            self.specs[spec.a].parent = slot;
            if spec.code < COMPLEMENT {
                self.specs[spec.b].parent = slot;
            }
        }
        if spec.code == PERIODIC {
            spec.period = self.periods;
            self.periods += 1;
        }
        let composite =
            spec.code == PERIODIC && (UNION..=COMPLEMENT).contains(&self.specs[spec.a].code);
        self.specs.push(spec);
        if let Some(Launch::Resolve { end, project, .. }) = self.launches.last_mut() {
            *end += 1;
            *project |= composite;
        } else {
            self.launches.push(Launch::Resolve {
                begin: slot,
                end: slot + 1,
                draw: 0,
                project: composite,
            });
        }
        slot
    }
    fn mask(&mut self, mut op: Op) -> usize {
        op.guard = self.guard;
        op.c = self.masks;
        self.masks += 1;
        self.launches.push(if op.code == INSIDE {
            Launch::Inside(self.ops.len())
        } else {
            Launch::Mask(self.ops.len())
        });
        self.ops.push(op);
        op.c
    }
    pub fn snapshot(&mut self, s: &Arc<Snapshot>) -> Result<usize> {
        if self.gpu.ranks[0].stream.context().ordinal() != s.ids.context().ordinal() {
            return invalid("captured group belongs to another CUDA device");
        }
        let op = Op {
            code: IDS,
            a: s.ids.cu_deviceptr() as usize,
            ..Op::default()
        };
        self.captures.push(s.clone());
        Ok(self.mask(op))
    }
    pub fn selection(&mut self, s: &Selection) -> Result<usize> {
        use Selection::*;
        let mut op = Op::default();
        op.code = match s {
            All => ALL,
            Element(name) => {
                op.a = self
                    .gpu
                    .symbols
                    .iter()
                    .position(|x| x == name)
                    .unwrap_or(usize::MAX);
                ELEMENT
            }
            Id(cmp, id) => {
                op.b = *cmp as usize;
                op.literal = Scalar::integer(*id as i128);
                ID
            }
            Ids(ids) => {
                let mut data = Vec::with_capacity(ids.len() + 1);
                data.push(ids.len() as i64);
                data.extend_from_slice(ids);
                let ids = Buffer::from_host(&self.gpu.ranks[0].stream, &data)?;
                return self.snapshot(&Arc::new(Snapshot { ids }));
            }
            Property(prop, cmp, x) => {
                if !x.is_finite() {
                    return invalid("invalid property comparison or axis");
                }
                op.a = property(*prop)?;
                op.b = *cmp as usize;
                op.literal = Scalar::number(*x);
                PROPERTY
            }
            Group(g) => return self.group(g),
            Not(g) => {
                op.a = self.group(g)?;
                NOT
            }
            Or(l, r) | And(l, r) => {
                op.a = self.group(l)?;
                op.b = self.group(r)?;
                if matches!(s, And(..)) { AND } else { OR }
            }
            Within(r, g) => {
                op.a = self.group(g)?;
                op.literal = Scalar::number(*r);
                WITHIN
            }
            Inside(shape) => {
                op.a = shape.compile(self)?;
                INSIDE
            }
        };
        Ok(self.mask(op))
    }
    pub(super) fn needs_isolation(&self) -> bool {
        !self.isolated.is_empty()
    }
    pub fn finish(mut self, out: usize) -> Result<Prepared> {
        let root = &self.gpu.ranks[0];
        let stream = &root.stream;
        let cap = self.gpu.n.max(8).next_power_of_two();
        if self.ops.is_empty() {
            self.ops.push(Op::default());
        }
        let ops = Buffer::from_host(stream, &self.ops)?;
        if self.specs.is_empty() {
            self.specs.push(Spec::default());
        }
        let mut jobs = None;
        let mut planes = None;
        let mut reduced = None;
        if self
            .launches
            .iter()
            .any(|op| matches!(op, Launch::Resolve { project: true, .. }))
        {
            let max = hull_capacity(&self.specs);
            let extra = crate::exact::clipping::capacity(max);
            jobs = Some(allocation(stream, self.specs.len())?);
            planes = Some(allocation(stream, max)?);
            reduced = Some(allocation(stream, AXES as usize * extra)?);
        }
        let specs = Buffer::from_host(stream, &self.specs)?;
        let shapes = allocation(stream, specs.len())?;
        let cursors = allocation(stream, self.periods.saturating_mul(cap))?;
        let values = allocation(stream, self.ops.len())?;
        let detail = allocation(stream, 1)?;
        let isolated = allocation(stream, 1)?;
        let masks = allocation(stream, cap.saturating_mul(self.masks))?;
        let sums = allocation(stream, self.masks)?;
        let error = allocation(stream, 1)?;
        let table = Buffer::from_host(
            stream,
            &[Table {
                ops: Array::of(&ops),
                specs: Array::of(&specs),
                shapes: Array::of(&shapes),
                cursors: Array::of(&cursors),
                jobs: jobs.as_ref().map_or(Array::at(0), Array::of),
                planes: planes.as_ref().map_or(Array::at(0), Array::of),
                reduced: reduced.as_ref().map_or(Array::at(0), Array::of),
                values: Array::of(&values),
                detail: Array::of(&detail),
                isolated: Array::of(&isolated),
                masks: Array::of(&masks),
                cap,
                sums: Array::of(&sums),
                error: Array::of(&error),
            }],
        )?;
        // Check the entire tree including every Boolean or periodic
        // operand and every selection referenced by a live parameter.
        let simple = self.specs.iter().all(|s| {
            matches!(
                s.code,
                BLOCK | SPHERE | UNION | INTERSECT | DIFFERENCE | COMPLEMENT | PERIODIC
            )
        });
        let fixed_shapes = self
            .specs
            .iter()
            .all(|s| s.guard == 0 && s.register == [0; 12]);
        Ok(Prepared {
            simple,
            fixed_shapes,
            trajectory: self.gpu.trajectory,
            symbols: self.gpu.symbols.len(),
            cap,
            table,
            _ops: ops,
            _specs: specs,
            _shapes: shapes,
            _cursors: cursors,
            _jobs: jobs,
            _planes: planes,
            _reduced: reduced,
            values,
            scope: self.scope,
            visible: self.sensitive.then_some(self.visible),
            _publications: self.publications,
            _detail: detail,
            _isolated: isolated,
            masks,
            sums,
            error,
            _captures: self.captures,
            launches: self.launches,
            out,
            downloads: Default::default(),
            stamp: None,
            moments: false,
        })
    }
}

// A projection visits one convex piece at a time. A plane emits one
// constraint, any bounded subtree can emit its six box faces, and an
// unbounded Boolean node emits at most the sum of its children's costs.
// Postorder includes negated operands and all possible live branches.
fn hull_capacity(specs: &[Spec]) -> usize {
    let mut sizes: Vec<usize> = Vec::with_capacity(specs.len());
    for op in specs {
        let n = match op.code {
            PLANE => 1,
            UNION..=DIFFERENCE => sizes[op.a].saturating_add(sizes[op.b]).max(6),
            COMPLEMENT => sizes[op.a].max(6),
            _ => 6,
        };
        sizes.push(n);
    }
    sizes.into_iter().max().unwrap_or_default()
}

fn property(p: AtomProperty) -> Result<usize> {
    use AtomProperty::*;
    Ok(match p {
        Mass => 0,
        Position(k) if k < 3 => 1 + k,
        Velocity(k) if k < 3 => 4 + k,
        Force(k) if k < 3 => 7 + k,
        Speed => 10,
        ForceNorm => 11,
        Kinetic => 12,
        _ => return invalid("invalid property comparison or axis"),
    })
}

pub(crate) struct Prepared {
    simple: bool,
    fixed_shapes: bool,
    trajectory: u64,
    symbols: usize,
    cap: usize,
    table: Buffer<Table>,
    _ops: Buffer<Op>,
    _specs: Buffer<Spec>,
    _shapes: Buffer<Shape>,
    _cursors: Buffer<Cursor>,
    _jobs: Option<Buffer<enclosure::Job>>,
    _planes: Option<Buffer<crate::exact::clipping::Plane>>,
    _reduced: Option<Buffer<crate::exact::clipping::Row>>,
    values: Buffer<Scalar>,
    scope: usize,
    visible: Option<crate::simulation::Need>,
    _publications: Vec<Publication>,
    _detail: Buffer<Scalar>,
    _isolated: Buffer<Observation>,
    masks: Buffer<u8>,
    sums: Buffer<Summary>,
    error: Buffer<u32>,
    _captures: Vec<Arc<Snapshot>>,
    launches: Vec<Launch>,
    pub(super) out: usize,
    downloads: Downloads,
    stamp: Option<(u64, u64, u64)>,
    moments: bool,
}

pub(in crate::cuda) fn diagnostic(error: u32) -> Result<()> {
    use crate::cuda::{expr::*, placement::*};
    match error {
        MISSING => invalid("requested observable missing at this step"),
        NONFINITE => invalid("non-finite expression result"),
        OVERFLOW => invalid("integer expression overflow"),
        DIV_ZERO => invalid("division by zero"),
        EMPTY_LAST => invalid("last_id of empty selection"),
        EMPTY_TEMP => invalid("temperature requested for an empty group"),
        EMPTY_THERMO => invalid("thermodynamic sample of an empty group"),
        NO_SAMPLE => invalid("computation has no sample yet"),
        INDEX_TYPE => invalid("expected an in-range integer for atom index"),
        BIN_TYPE => invalid("expected an in-range integer for RDF bin"),
        BAD_SEED => invalid("expected an in-range integer for placement seed"),
        BAD_ATTEMPTS => invalid("expected an in-range integer for attempts"),
        EVENT_OVERFLOW => invalid("insertion counter overflow"),
        BAD_PARAMETERS => invalid("insertion needs positive attempts and mass and finite velocity"),
        BAD_VARIANCE => invalid("Maxwell insertion needs a positive representable temperature"),
        BAD_MINIMUM => invalid("minimum separation must be finite and nonnegative"),
        ZERO_VOLUME => invalid("region must be bounded and have positive representable volume"),
        BAD_DISTANCE => invalid("separation exceeds periodic image range"),
        0 => Ok(()),
        crate::cuda::isolation::ERROR_BASE.. => super::isolated::check(error),
        EMPTY => invalid("center of mass or gyration requested for an empty group"),
        SPAN => invalid("ambiguous periodic group image: fractional span reaches half a cell"),
        MOMENT => invalid("unrepresentable group mass moments"),
        DISTANCE => invalid("distance selection spans too many periodic images"),
        INVALID_ID => invalid("expected an in-range integer for atom ID"),
        INVALID_RADIUS => invalid("distance selection needs a positive finite radius"),
        BAD_RANGE => invalid("periodic image bounds exceed numerical range"),
        TOO_MANY => invalid("region spans too many periodic images"),
        enclosure::PIECE_LIMIT => invalid("too many Boolean pieces for sampling bounds"),
        enclosure::PLANE_LIMIT => invalid("plane intersection exceeds sampling limits"),
        UNBOUNDED => invalid("periodic repetition requires a bounded region"),
        121 => invalid("block needs finite, strictly ordered corners"),
        122 | 123 => {
            invalid("cone needs distinct endpoints and nonnegative radii, at least one positive")
        }
        124 => invalid("ellipsoid semiaxes must be positive and finite"),
        125 => invalid("plane needs a finite point and a nonzero finite normal"),
        126 => invalid("singular, ill-conditioned or non-finite lattice"),
        127 => invalid("sphere radius must be positive with a representable square"),
        _ => invalid(format!("CUDA query failed ({error})")),
    }
}

/// Cache only the fields explicitly requested by Rust callers. A
/// publication, edit or step invalidates every field with the mask.
#[derive(Default)]
struct Downloads {
    fields: u8,
    values: Summary,
}

impl Prepared {
    fn download(&mut self, g: &Resident, field: GroupField) -> Result<Summary> {
        let host = &mut self.downloads;
        let bit = 1 << field as u8;
        if host.fields & bit == 0 {
            let item = read_group(&g.ranks[0].stream, &self.sums, self.out, field)?;
            match field {
                GroupField::Count => host.values.n = item.n,
                GroupField::Temperature => {
                    host.values.n = item.n;
                    host.values.temperature = item.temperature;
                    host.fields |= 1 << GroupField::Count as u8;
                }
                GroupField::Kinetic => host.values.kinetic = item.kinetic,
                GroupField::Moments => {
                    host.values.mass = item.mass;
                    host.values.center = item.center;
                    host.values.radius = item.radius;
                }
            }
            host.fields |= bit;
        }
        Ok(host.values)
    }

    pub(super) fn covers(&self, g: &Resident) -> bool {
        self.trajectory == g.trajectory && self.symbols == g.symbols.len() && self.cap >= g.n
    }
    pub fn matches(&self, g: &Resident) -> bool {
        self.covers(g) && self.visible.is_none_or(|level| level == g.observed)
    }
    pub(super) fn address(&self) -> u64 {
        self.table.cu_deviceptr()
    }
    pub fn mask_address(&self) -> u64 {
        self.masks.cu_deviceptr() + (self.out * self.cap) as u64
    }
    pub(super) fn check(&self, g: &Resident) -> Result<()> {
        self.check_code(g, read(&g.ranks[0].stream, &self.error)?)
    }
    fn check_code(&self, g: &Resident, error: u32) -> Result<()> {
        use crate::cuda::expr::*;
        let s = &g.ranks[0].stream;
        if matches!(error, NO_ID | BAD_BIN | BAD_INDEX) {
            let x = read(s, &self._detail)?;
            let n = x.bits();
            return match error {
                NO_ID => invalid(format!("no atom with ID {}", n as i64)),
                BAD_BIN => invalid(format!("RDF bin {n} out of bounds")),
                _ => invalid(format!("atom index {n} out of bounds")),
            };
        }
        diagnostic(error)
    }
    fn launch(&mut self, g: &Resident) -> Result<()> {
        let r = &g.ranks[0];
        self.error.zero_async(&r.stream)?;
        self.enqueue(g)
    }
    // A trajectory controller owns one private zeroed program. Leave its
    // first error and detail intact until the enclosing segment completes.
    pub(super) fn enqueue(&self, g: &Resident) -> Result<()> {
        let r = &g.ranks[0];
        let t = self.address();
        // SAFETY: Each output mask owns cap bytes and n <= cap. All earlier
        // stages execute on this stream, including capture and validation.
        unsafe {
            for op in &self.launches {
                match *op {
                    Launch::Peak(i) => r.code.peak(
                        &r.stream,
                        grid(1, crate::cuda::reduction::PEAK_THREADS),
                        r.addr(),
                        0,
                        t,
                        i,
                    )?,
                    Launch::Scalar(start, end) => {
                        r.code
                            .scalar(&r.stream, grid(1, 32), r.addr(), t, start, end)?
                    }
                    Launch::Reduce(slot, guard) => {
                        r.code
                            .summary(&r.stream, grid(1, 8), r.addr(), t, slot, guard)?
                    }
                    Launch::Moments(slot, guard) => {
                        r.code.group_offsets(
                            &r.stream,
                            grid(g.n, 128),
                            r.addr(),
                            t,
                            slot,
                            guard,
                        )?;
                        r.code
                            .moments(&r.stream, grid(1, 8), r.addr(), t, slot, guard)?
                    }
                    Launch::Isolate(slot, guard) => self.isolate(g, slot, guard)?,
                    Launch::Resolve {
                        begin,
                        end,
                        draw,
                        project,
                    } => r.code.region_setup(
                        &r.stream,
                        grid(1, if project { PROJECT_THREADS } else { 1 }),
                        r.addr(),
                        t,
                        begin,
                        end,
                        draw,
                        u32::from(self.fixed_shapes),
                    )?,
                    Launch::Inside(i) if self.simple => {
                        r.code
                            .contains_simple(&r.stream, grid(g.n, 64), r.addr(), t, i)?
                    }
                    Launch::Inside(i) => {
                        r.code.contains(&r.stream, grid(g.n, 64), r.addr(), t, i)?
                    }
                    Launch::Mask(i) => {
                        r.code
                            .predicate(&r.stream, grid(g.n, 128), r.addr(), t, i)?
                    }
                }
            }
        }
        Ok(())
    }
    pub fn group<'a>(
        g: &Resident,
        group: &'a Group,
        moments: bool,
    ) -> Result<MutexGuard<'a, Option<Self>>> {
        let mut guard = group.device_cache();
        if guard.as_ref().is_none_or(|p| !p.matches(g)) {
            let mut b = Builder::new(g);
            let out = b.group(group)?;
            *guard = Some(b.finish(out)?);
        }
        let q = guard.as_mut().unwrap();
        let stamp = (g.step, g.edits, g.results);
        let r = &g.ranks[0];
        let t = q.address();
        if q.stamp != Some(stamp) {
            q.stamp = None;
            q.downloads = Default::default();
            q.moments = false;
            q.launch(g)?;
            // SAFETY: One eight-lane group reduces the fresh mask.
            unsafe {
                r.code
                    .summary(&r.stream, grid(1, 8), r.addr(), t, q.out, 0)?;
            }
            q.check(g)?;
            q.stamp = Some(stamp);
        }
        if moments && !q.moments {
            // SAFETY: The first reduction already selected a valid anchor
            // for any non-empty group. Empty groups fail before indexing.
            unsafe {
                r.code
                    .group_offsets(&r.stream, grid(g.n, 128), r.addr(), t, q.out, 0)?;
                r.code
                    .moments(&r.stream, grid(1, 8), r.addr(), t, q.out, 0)?;
            }
            if let Err(e) = q.check(g) {
                q.stamp = None;
                return Err(e);
            }
            q.moments = true;
        }
        Ok(guard)
    }
}

impl Resident {
    pub fn summary(&self, group: &Group, field: GroupField) -> Result<Summary> {
        let mut slot = Prepared::group(self, group, matches!(field, GroupField::Moments))?;
        slot.as_mut().unwrap().download(self, field)
    }
    pub fn group_mask(&self, group: &Group) -> Result<Arc<Vec<u8>>> {
        let slot = Prepared::group(self, group, false)?;
        let q = slot.as_ref().unwrap();
        Ok(Arc::new(read_at(
            &self.ranks[0].stream,
            &q.masks,
            q.out * q.cap,
            self.n,
        )?))
    }
    pub fn capture(&self, group: &Group) -> Result<Arc<Snapshot>> {
        let slot = Prepared::group(self, group, false)?;
        let q = slot.as_ref().unwrap();
        let r = &self.ranks[0];
        let ids = allocation(&r.stream, self.n + 1)?;
        // SAFETY: All n members and the length prefix fit in ids. This
        // immutable snapshot owns its allocation even after an edit.
        unsafe {
            r.code.capture(
                &r.stream,
                grid(1, 32),
                r.addr(),
                q.address(),
                q.out,
                ids.cu_deviceptr(),
            )?;
        }
        r.stream.synchronize()?;
        Ok(Arc::new(Snapshot { ids }))
    }
    pub fn ids(&self, group: &Group) -> Result<Vec<i64>> {
        let mut slot = Prepared::group(self, group, false)?;
        let q = slot.as_mut().unwrap();
        let r = &self.ranks[0];
        let n = q.download(self, GroupField::Count)?.n;
        if n == 0 {
            return Ok(Vec::new());
        }
        // SAFETY: The primary has at least n+1 signed words. All earlier
        // users of order, including peers, have finished. The read below
        // completes before this scratch is reused. Persistent snapshots
        // from capture() keep their own allocation.
        unsafe {
            r.code.capture(
                &r.stream,
                grid(1, 32),
                r.addr(),
                q.address(),
                q.out,
                self.data.order.cu_deviceptr(),
            )?;
        }
        read_at(&r.stream, &self.data.order, 1, n)
    }
}

impl Builder<'_> {
    pub fn comparison(
        &mut self,
        p: Option<AtomProperty>,
        cmp: crate::spatial::Comparison,
        x: usize,
    ) -> Result<usize> {
        Ok(self.mask(Op {
            code: if p.is_some() { PROPERTY } else { ID },
            a: p.map(property).transpose()?.unwrap_or(0),
            b: cmp as usize,
            d: x + 1,
            ..Op::default()
        }))
    }
    pub fn within(&mut self, other: &Group, radius: usize) -> Result<usize> {
        let a = self.group(other)?;
        Ok(self.mask(Op {
            code: WITHIN,
            a,
            d: radius + 1,
            ..Op::default()
        }))
    }
}

impl Resident {
    pub fn validate_geometry(&self, x: &Formula) -> Result<()> {
        let mut b = Builder::new(self);
        let slot = x.lower(&mut b)?;
        let mut q = b.finish(slot)?;
        q.launch(self)?;
        q.check(self)
    }
    // Explicit Rust API request for the value of a live region. Only the
    // requested tree is materialized. Other device state stays resident.
    pub fn resolve(&self, x: &Formula) -> Result<crate::spatial::Region> {
        use crate::spatial::Region;
        let mut b = Builder::new(self);
        let slot = x.lower(&mut b)?;
        let specs = b.specs.clone();
        let mut q = b.finish(slot)?;
        q.launch(self)?;
        q.check(self)?;
        let s = &self.ranks[0].stream;
        let shapes = prefix(s, &q._shapes, specs.len())?;
        fn region(k: usize, ops: &[Spec], shapes: &[Shape]) -> Result<Region> {
            let sub = |i| region(i, ops, shapes);
            let op = ops[k];
            let r = shapes[k];
            let a = r.xyz(0);
            let b = r.xyz(3);
            Ok(match op.code {
                BLOCK => Region::block(a, b)?,
                CONE | CYLINDER => Region::cone(a, b, r.p[6], r.p[7])?,
                ELLIPSOID => Region::ellipsoid(a, b)?,
                PLANE => Region::plane(a, b)?,
                PRISM => Region::prism(a, r.edges())?,
                SPHERE => Region::sphere(a, b[0])?,
                UNION => sub(op.a)?.union(sub(op.b)?),
                INTERSECT => sub(op.a)?.intersect(sub(op.b)?),
                DIFFERENCE => sub(op.a)?.difference(sub(op.b)?),
                COMPLEMENT => sub(op.a)?.complement(),
                PERIODIC => sub(op.a)?.periodic()?,
                _ => unreachable!(),
            })
        }
        region(slot, &specs, &shapes)
    }
}
