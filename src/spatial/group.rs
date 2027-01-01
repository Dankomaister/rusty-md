use super::{Geometry, Resolve, Revision, SpatialState};
use crate::geometry::{add, dot, mul, sub};
use crate::simulation::{Cpu, Need};
use crate::{
    AtomId, Error, KB, MASS_VELOCITY_TO_EV, Result, System, Vec3, exact, invalid, positive,
};
use std::sync::{Arc, Mutex};

/// A scalar atom property in the engine's internal units.
#[derive(Clone, Copy, Debug)]
pub enum AtomProperty {
    /// Mass, amu.
    Mass,
    /// Unwrapped position in Å, Cartesian axis 0, 1 or 2.
    Position(usize),
    /// Velocity in Å/fs, Cartesian axis 0, 1 or 2.
    Velocity(usize),
    /// Force in eV/Å, Cartesian axis 0, 1 or 2.
    Force(usize),
    /// Speed in Å/fs.
    Speed,
    /// Force magnitude in eV/Å.
    ForceNorm,
    /// Kinetic energy in eV.
    Kinetic,
}

/// Numeric comparison with no implicit tolerance.
#[derive(Clone, Copy, Debug)]
pub enum Comparison {
    /// Less than.
    Lt,
    /// Less than or equal.
    Le,
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Greater than or equal.
    Ge,
    /// Greater than.
    Gt,
}

impl Comparison {
    fn fill(self, out: &mut [u8], threshold: f64, values: impl Iterator<Item = f64>) {
        for (y, value) in out.iter_mut().zip(values) {
            *y = u8::from(self.test(value, threshold));
        }
    }

    fn test<T: PartialOrd>(self, a: T, b: T) -> bool {
        match self {
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Ge => a >= b,
            Self::Gt => a > b,
        }
    }
}

/// A predicate over the current atom rows. For example, a distance selection
/// is relative to every *other* member of the referenced group, including
/// periodic images. Compose predicates using anonymous dynamic groups.
pub enum Selection {
    /// Every active atom.
    All,
    /// A case-sensitive element symbol.
    Element(String),
    /// Compare a stable signed ID, without passing it through a float.
    Id(Comparison, AtomId),
    /// Membership in a fixed list of IDs.
    Ids(Vec<AtomId>),
    /// A scalar property compared to a value in internal units.
    Property(AtomProperty, Comparison, f64),
    /// A named group, with its original membership policy.
    Group(Group),
    /// At most this many Å from another member.
    Within(f64, Group),
    /// Inside this fixed or live geometry.
    Inside(Geometry),
    /// Intersection.
    And(Group, Group),
    /// Union.
    Or(Group, Group),
    /// Negation.
    Not(Group),
}

/// Center and size in a common compact periodic image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassMoments {
    /// Total selected mass in amu.
    pub mass: f64,
    /// Mass-weighted center in Å, in the unwrapped image of the lowest ID.
    pub center: Vec3,
    /// Root mean square distance to the center, weighted by mass, in Å.
    pub radius: f64,
}

pub(crate) type Mask = Arc<Vec<u8>>;

#[derive(Default)]
struct Cache {
    revision: Option<Revision>,
    mask: Mask,
    rows: Option<Arc<Vec<usize>>>,
    count: usize,
    anchor: Option<(usize, f64)>,
    moments: Option<(Revision, MassMoments)>,
    kinetic: Option<(Revision, f64)>,
}

impl Cache {
    fn index(&mut self) {
        let rows = self.rows.get_or_insert_with(|| Arc::new(Vec::new()));
        let rows = Arc::make_mut(rows);
        rows.clear();
        // Keep capacity even if the group temporarily becomes empty.
        rows.reserve(self.mask.len());
        rows.extend(
            self.mask
                .iter()
                .enumerate()
                .filter_map(|(i, &keep)| (keep != 0).then_some(i)),
        );
    }
}

struct Membership {
    rule: Rule,
    population_only: bool,
    cache: Mutex<Cache>,
    #[cfg(feature = "cuda")]
    device: Mutex<Option<crate::cuda::Prepared>>,
}

enum Rule {
    #[cfg(feature = "cuda")]
    Device(crate::cuda::Formula),
    #[cfg(feature = "cuda")]
    Snapshot(Arc<crate::cuda::Snapshot>),
    Selection(Selection),
    Live(Box<Resolve<Selection>>),
}

/// A shareable selection, memoized across consumers at unchanged inputs.
/// Static groups are represented by captured IDs, never row indices.
#[derive(Clone)]
pub struct Group(Arc<Membership>, pub(crate) Need);

impl std::fmt::Debug for Group {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Group").finish_non_exhaustive()
    }
}

#[cfg(feature = "cuda")]
impl Group {
    pub(crate) fn device(program: crate::cuda::Formula) -> Self {
        Self(
            Arc::new(Membership {
                rule: Rule::Device(program),
                population_only: false,
                cache: Mutex::default(),
                device: Mutex::default(),
            }),
            Need::Forces,
        )
    }
    pub(crate) fn identity(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
    pub(crate) fn device_cache(&self) -> std::sync::MutexGuard<'_, Option<crate::cuda::Prepared>> {
        self.0.device.lock().unwrap()
    }
    pub(crate) fn compile(&self, b: &mut crate::cuda::Builder<'_>) -> Result<usize> {
        let _guard = super::Visit::enter(self.identity())?;
        match &self.0.rule {
            Rule::Selection(s) => b.selection(s),
            Rule::Snapshot(s) => b.snapshot(s),
            Rule::Device(x) => x.lower(b),
            Rule::Live(_) => {
                invalid("CUDA cannot execute a host group closure. Use a device expression")
            }
        }
    }
}

impl Group {
    /// Select on demand. Element, mass and ID tests need only be renewed
    /// after an edit. Coordinates and forces can change every step.
    pub fn dynamic(mut selection: Selection) -> Self {
        use Selection::*;
        let need = match &selection {
            Inside(g) => g.1,
            Group(g) | Not(g) | Within(_, g) => g.1,
            And(a, b) | Or(a, b) => a.1.max(b.1),
            _ => Need::Forces,
        };
        let population_only = match &mut selection {
            Ids(ids) => {
                ids.sort_unstable();
                ids.dedup();
                true
            }
            All | Element(_) | Id(..) | Property(AtomProperty::Mass, ..) => true,
            Group(g) | Not(g) => g.0.population_only,
            And(a, b) | Or(a, b) => a.0.population_only && b.0.population_only,
            _ => false,
        };
        Self(
            Arc::new(Membership {
                rule: Rule::Selection(selection),
                population_only,
                cache: Mutex::default(),
                #[cfg(feature = "cuda")]
                device: Mutex::default(),
            }),
            need,
        )
    }

    /// Evaluate a changing numeric threshold or ID at the point of use.
    pub fn live(f: impl Fn(SpatialState<'_>) -> Result<Selection> + Send + Sync + 'static) -> Self {
        Self(
            Arc::new(Membership {
                rule: Rule::Live(Box::new(f)),
                population_only: false,
                cache: Mutex::default(),
                #[cfg(feature = "cuda")]
                device: Mutex::default(),
            }),
            Need::Forces,
        )
    }

    /// Freeze matching IDs at this boundary. Subsequent insertions cannot
    /// join the group, even after a deletion or a change in atom order.
    pub fn capture(&self, state: SpatialState<'_>) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if let Some(g) = state.device() {
            return Ok(Self(
                Arc::new(Membership {
                    rule: Rule::Snapshot(g.capture(self)?),
                    population_only: true,
                    cache: Mutex::default(),
                    device: Mutex::default(),
                }),
                Need::Forces,
            ));
        }
        Ok(Self::dynamic(Selection::Ids(self.ids(state)?)))
    }

    /// Current selected IDs in resident atom order.
    pub fn ids(&self, state: SpatialState<'_>) -> Result<Vec<AtomId>> {
        #[cfg(feature = "cuda")]
        if let Some(g) = state.device() {
            return g.ids(self);
        }
        let mask = self.mask(state)?;
        Ok(state
            .system()
            .ids
            .iter()
            .zip(mask.iter())
            .filter_map(|(&id, &keep)| (keep != 0).then_some(id))
            .collect())
    }

    fn members(&self, state: SpatialState<'_>) -> Result<std::sync::MutexGuard<'_, Cache>> {
        let key = if self.0.population_only {
            state.revision.population()
        } else {
            state.revision
        };
        let _guard = super::Visit::enter(Arc::as_ptr(&self.0) as usize)?;
        let mut cache = self.0.cache.lock().unwrap();
        if cache.revision != Some(key) {
            // Invalidate before writing. A failed evaluation cannot leave
            // a partial mask visible under the previous revision.
            cache.revision = None;
            let mask = Arc::make_mut(&mut cache.mask);
            mask.resize(state.system().ids.len(), 0);
            match &self.0.rule {
                #[cfg(feature = "cuda")]
                Rule::Snapshot(_) | Rule::Device(_) => {
                    return invalid("group belongs to a CUDA device");
                }
                Rule::Selection(s) => s.select(state, mask)?,
                Rule::Live(f) => {
                    let mut rule = f(state)?;
                    if let Selection::Ids(ids) = &mut rule {
                        ids.sort_unstable();
                    }
                    rule.select(state, mask)?;
                }
            }
            cache.count = mask.iter().map(|&v| v as usize).sum();
            cache.anchor = None;
            if cache.rows.is_some() {
                cache.index();
            }
            cache.revision = Some(key);
        }
        Ok(cache)
    }

    pub(crate) fn mask(&self, state: SpatialState<'_>) -> Result<Mask> {
        #[cfg(feature = "cuda")]
        if let Some(g) = state.device() {
            return g.group_mask(self);
        }
        Ok(self.members(state)?.mask.clone())
    }

    /// Number of current members, zero for an empty selection.
    pub fn count(&self, state: SpatialState<'_>) -> Result<usize> {
        #[cfg(feature = "cuda")]
        if let Some(g) = state.device() {
            return Ok(g.summary(self, crate::cuda::GroupField::Count)?.n);
        }
        Ok(self.members(state)?.count)
    }

    /// Compact image anchored at the smallest ID. Each fractional span
    /// must be strictly less than half a cell, so no spanning cluster
    /// or half-cell tie is silently assigned a center.
    pub fn moments(&self, state: SpatialState<'_>) -> Result<MassMoments> {
        #[cfg(feature = "cuda")]
        if let Some(g) = state.device() {
            return {
                let s = g.summary(self, crate::cuda::GroupField::Moments)?;
                Ok(MassMoments {
                    mass: s.mass,
                    center: s.center,
                    radius: s.radius,
                })
            };
        }
        let mut cache = self.members(state)?;
        let mut key = state.revision;
        if self.0.population_only {
            key = key.population();
            key.step = state.step;
        }
        if let Some((rev, moments)) = cache.moments
            && rev == key
        {
            return Ok(moments);
        }
        let (first, error) = if let Some(i) = cache.anchor {
            i
        } else {
            let i = match state.cpu() {
                Cpu::Portable => anchor_index(&state.system().ids, &cache.mask, cache.count),
                #[cfg(target_arch = "x86_64")]
                Cpu::Wide(token) => {
                    // SAFETY: token certifies the selected ISA.
                    unsafe { super::wide::anchor_index(token, &state.system().ids, &cache.mask) }
                }
            }
            .ok_or_else(|| {
                Error("center of mass or gyration requested for an empty group".into())
            })?;
            let anchor = (i, 4. * state.system().cell.image_bounds([0.; 3]).1);
            cache.anchor = Some(anchor);
            anchor
        };
        let moments =
            accumulate::<false>(state, &cache.mask, state.system().positions[first], error)?;
        cache.moments = Some((key, moments));
        Ok(moments)
    }

    /// Translational kinetic energy in eV, including center-of-mass motion.
    pub fn kinetic(&self, state: SpatialState<'_>) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if let Some(g) = state.device() {
            return Ok(g.summary(self, crate::cuda::GroupField::Kinetic)?.kinetic);
        }
        let mut cache = self.members(state)?;
        if let Some((key, k)) = cache.kinetic
            && key == state.revision
        {
            return Ok(k);
        }
        let k = state.cpu().kinetic(state.system(), &cache.mask);
        cache.kinetic = Some((state.revision, k));
        Ok(k)
    }

    /// Kinetic temperature with three degrees of freedom per member.
    pub fn temperature(&self, state: SpatialState<'_>) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if let Some(g) = state.device() {
            return {
                let s = g.summary(self, crate::cuda::GroupField::Temperature)?;
                if s.n == 0 {
                    invalid("temperature requested for an empty group")
                } else {
                    Ok(s.temperature)
                }
            };
        }
        let n = self.count(state)?;
        if n == 0 {
            return invalid("temperature requested for an empty group");
        }
        Ok(self.kinetic(state)? / (1.5 * KB * n as f64))
    }
}

impl Selection {
    fn select(&self, state: SpatialState<'_>, out: &mut [u8]) -> Result<()> {
        use Selection::*;
        let s = state.system();
        match self {
            All => out.fill(1),
            Element(name) => {
                for (y, symbol) in out.iter_mut().zip(&s.species) {
                    *y = u8::from(symbol == name);
                }
            }
            Id(op, value) => {
                let start = match state.cpu() {
                    Cpu::Portable => 0,
                    #[cfg(target_arch = "x86_64")]
                    Cpu::Wide(token) => {
                        // SAFETY: token certifies the selected ISA.
                        unsafe { super::wide::ids(token, &s.ids, *op, *value, out) }
                    }
                };
                for (y, &id) in out[start..].iter_mut().zip(&s.ids[start..]) {
                    *y = u8::from(op.test(id, *value));
                }
            }
            Ids(ids) => {
                if s.ids.is_sorted() {
                    let mut cursor = 0;
                    for (y, &id) in out.iter_mut().zip(&s.ids) {
                        while cursor < ids.len() && ids[cursor] < id {
                            cursor += 1;
                        }
                        *y = u8::from(ids.get(cursor) == Some(&id));
                    }
                } else {
                    for (y, id) in out.iter_mut().zip(&s.ids) {
                        *y = u8::from(ids.binary_search(id).is_ok());
                    }
                }
            }
            Property(prop, op, threshold) => {
                use AtomProperty::*;
                if !threshold.is_finite()
                    || matches!(prop, Position(k) | Velocity(k) | Force(k) if *k > 2)
                {
                    return invalid("invalid property comparison or axis");
                }
                let start = match state.cpu() {
                    Cpu::Portable => 0,
                    #[cfg(target_arch = "x86_64")]
                    Cpu::Wide(token) => {
                        // SAFETY: token certifies the selected ISA.
                        unsafe {
                            super::wide::properties(token, state, *prop, *op, *threshold, out)
                        }
                    }
                };
                let out = &mut out[start..];
                let t = *threshold;
                let v = s.velocities[start..].iter();
                let f = state.forces()[start..].iter();
                let masses = s.masses[start..].iter().copied();
                let norm = |&x: &Vec3| dot(x, x).sqrt();
                match *prop {
                    Position(k) => op.fill(out, t, s.positions[start..].iter().map(|p| p[k])),
                    Velocity(k) => op.fill(out, t, v.map(|p| p[k])),
                    Force(k) => op.fill(out, t, f.map(|p| p[k])),
                    Mass => op.fill(out, t, masses),
                    Speed => op.fill(out, t, v.map(norm)),
                    ForceNorm => op.fill(out, t, f.copied().map(crate::geometry::force_norm)),
                    Kinetic => op.fill(
                        out,
                        t,
                        masses
                            .zip(v)
                            .map(|(m, &v)| 0.5 * MASS_VELOCITY_TO_EV * m * dot(v, v)),
                    ),
                }
            }
            Group(g) => out.copy_from_slice(&g.mask(state)?),
            Not(g) => {
                let mask = g.mask(state)?;
                for (y, &v) in out.iter_mut().zip(mask.iter()) {
                    *y = 1 - v;
                }
            }
            And(a, b) | Or(a, b) => {
                let (a, b) = (a.mask(state)?, b.mask(state)?);
                if matches!(self, And(..)) {
                    for i in 0..out.len() {
                        out[i] = a[i] & b[i];
                    }
                } else {
                    for i in 0..out.len() {
                        out[i] = a[i] | b[i];
                    }
                }
            }
            Inside(region) => {
                region.resolve(state)?.select(state, out)?;
            }
            Within(radius, g) => {
                if !positive(*radius) || !positive(radius * radius) {
                    return invalid("distance selection needs a positive finite radius");
                }
                let rows = {
                    let mut cache = g.members(state)?;
                    if cache.rows.is_none() {
                        cache.index();
                    }
                    cache.rows.clone().unwrap()
                };
                state.within(&rows, *radius, out)?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Sums {
    pub mass: [f64; 8],
    pub first: [[f64; 8]; 3],
    pub lo: Vec3,
    pub hi: Vec3,
    pub wrapped: bool,
    pub rows: usize,
}

#[inline]
fn offset(s: &System, anchor: &Anchor, p: Vec3) -> (Vec3, Vec3, bool) {
    let origin = anchor.origin;
    let d = sub(p, origin);
    let f = s.cell.fractional(d);
    if f.iter().all(|x| x.abs() < 0.5) {
        (d, f, false)
    } else {
        let local = reduced_point(anchor, s, p, f);
        (local, s.cell.fractional(local), true)
    }
}

// A large fractional coordinate can round to the wrong side of a
// half-integer. Project the exactly translated displacement, never
// the difference of two large fractional coordinates.
#[inline(never)]
fn reduced_point(anchor: &Anchor, s: &System, p: Vec3, f: Vec3) -> Vec3 {
    anchor.translated(s, p, f.map(|x| -x.round()))
}

// Share the lattice alignment across the two moment passes. Clusters
// already in one compact image never need to initialize it.
pub(super) struct Anchor {
    pub origin: Vec3,
    grid: std::cell::OnceCell<Option<exact::TranslationGrid>>,
}

impl Anchor {
    #[inline]
    pub(super) fn translated(&self, s: &System, p: Vec3, image: Vec3) -> Vec3 {
        let grid = self
            .grid
            .get_or_init(|| exact::TranslationGrid::for_offsets(&s.cell.vectors()));
        grid.as_ref()
            .and_then(|g| g.relative(self.origin, p, image))
            .unwrap_or_else(|| exact::displacement(self.origin, p, image, &s.cell.vectors()))
    }
}

#[cold]
fn precise_offset(s: &System, origin: Vec3, p: Vec3) -> (Vec3, Vec3, bool) {
    let h = s.cell.vectors();
    let mut image = s.cell.fractional(sub(p, origin)).map(|x| -x.round());
    let mut local = exact::regions::reduced(origin, p, &h, image);
    if local.iter().any(|x| x.abs() > 0.5) {
        image = sub(image, local.map(f64::round));
        local = exact::regions::reduced(origin, p, &h, image);
    }
    (exact::displacement(origin, p, image, &h), local, true)
}

fn anchor_index(ids: &[AtomId], mask: &[u8], count: usize) -> Option<usize> {
    if count <= ids.len() / 8 {
        // Skip empty blocks. Mask bytes are 0 or 1. In little-endian
        // order each set bit names exactly one participating atom.
        let (blocks, tail) = mask.as_chunks::<8>();
        let mut least = AtomId::MAX;
        let mut index = None;
        for (i, &chunk) in blocks.iter().enumerate() {
            let mut active = u64::from_le_bytes(chunk);
            while active != 0 {
                let j = 8 * i + active.trailing_zeros() as usize / 8;
                if ids[j] <= least {
                    index = Some(j);
                    least = ids[j];
                }
                active &= active - 1;
            }
        }
        let start = 8 * blocks.len();
        for (i, &keep) in tail.iter().enumerate() {
            if keep != 0 && ids[start + i] <= least {
                index = Some(start + i);
                least = ids[start + i];
            }
        }
        return index;
    }
    let first = mask.iter().position(|&keep| keep != 0)?;
    // Seed from the lower ID at either end of the selected span.
    // The remaining interval can have any order.
    let last = mask.iter().rposition(|&keep| keep != 0)?;
    let mut index = if ids[last] < ids[first] { last } else { first };
    let mut best = ids[index];
    for (i, &id) in ids[..last].iter().enumerate().skip(first + 1) {
        if id < best && mask[i] != 0 {
            best = id;
            index = i;
        }
    }
    Some(index)
}

fn accumulate<const PRECISE: bool>(
    state: SpatialState<'_>,
    mask: &[u8],
    origin: Vec3,
    error: f64,
) -> Result<MassMoments> {
    let s = state.system();
    let anchor = Anchor {
        origin,
        grid: Default::default(),
    };
    let displacement = |p: Vec3| {
        if PRECISE {
            precise_offset(s, origin, p)
        } else {
            offset(s, &anchor, p)
        }
    };
    let mut sums = match state.cpu() {
        _ if PRECISE => Sums::default(),
        Cpu::Portable => Sums::default(),
        #[cfg(target_arch = "x86_64")]
        Cpu::Wide(token) => {
            // SAFETY: token certifies the selected ISA.
            unsafe { super::wide::first_moment(token, s, mask, &anchor) }
        }
    };
    for (i, &keep) in mask.iter().enumerate().skip(sums.rows) {
        if keep == 0 {
            continue;
        }
        let (d, f, wrapped) = displacement(s.positions[i]);
        sums.wrapped |= wrapped;
        let m = s.masses[i];
        sums.mass[i % 8] += m;
        for a in 0..3 {
            sums.lo[a] = sums.lo[a].min(f[a]);
            sums.hi[a] = sums.hi[a].max(f[a]);
            sums.first[a][i % 8] += d[a] * m;
        }
    }
    let span = (0..3).map(|a| sums.hi[a] - sums.lo[a]).fold(0., f64::max);
    const LIMIT: f64 = 0.5 - 16. * f64::EPSILON;
    // The true offsets of an admissible cluster are bounded by half
    // a cell. Include inverse residual and rounding at both extrema.
    if !PRECISE && span >= LIMIT - error {
        return accumulate::<true>(state, mask, origin, 0.);
    }
    if span >= LIMIT {
        return invalid("ambiguous periodic group image: fractional span reaches half a cell");
    }
    let mass: f64 = sums.mass.into_iter().sum();
    let mean = mul(sums.first.map(|x| x.into_iter().sum()), mass.recip());
    let mut variance = match state.cpu() {
        _ if PRECISE => [0.; 8],
        Cpu::Portable => [0.; 8],
        #[cfg(target_arch = "x86_64")]
        Cpu::Wide(token) => {
            // SAFETY: token certifies the selected ISA.
            unsafe { super::wide::variance(token, s, mask, &anchor, mean, sums.wrapped) }
        }
    };
    for (i, &keep) in mask.iter().enumerate().skip(sums.rows) {
        if keep != 0 {
            let delta = if sums.wrapped {
                displacement(s.positions[i]).0
            } else {
                sub(s.positions[i], origin)
            };
            let d = sub(delta, mean);
            variance[i % 8] += s.masses[i] * dot(d, d);
        }
    }
    let radius = (variance.into_iter().sum::<f64>() / mass).sqrt();
    let center = add(origin, mean);
    if !positive(mass) || !radius.is_finite() || !center.iter().all(|v| v.is_finite()) {
        return invalid("unrepresentable group mass moments");
    }
    Ok(MassMoments {
        mass,
        center,
        radius,
    })
}
