use crate::geometry::{add, dot, mul};
use crate::{
    Cell, Error, KB, MASS_VELOCITY_TO_EV, Result, Vec3, invalid, positive, random::Stream,
};
use std::path::Path;

// Conventional atomic weights, or a representative isotope for elements
// without a standard atomic weight. Users may supply their own masses.
const ELEMENTS: &[(&str, f64)] = &[
    ("H", 1.008),
    ("He", 4.002602),
    ("Li", 6.94),
    ("Be", 9.0121831),
    ("B", 10.81),
    ("C", 12.011),
    ("N", 14.007),
    ("O", 15.999),
    ("F", 18.998403163),
    ("Ne", 20.1797),
    ("Na", 22.98976928),
    ("Mg", 24.305),
    ("Al", 26.9815384),
    ("Si", 28.085),
    ("P", 30.973761998),
    ("S", 32.06),
    ("Cl", 35.45),
    ("Ar", 39.948),
    ("K", 39.0983),
    ("Ca", 40.078),
    ("Sc", 44.955908),
    ("Ti", 47.867),
    ("V", 50.9415),
    ("Cr", 51.9961),
    ("Mn", 54.938044),
    ("Fe", 55.845),
    ("Co", 58.933194),
    ("Ni", 58.6934),
    ("Cu", 63.546),
    ("Zn", 65.38),
    ("Ga", 69.723),
    ("Ge", 72.630),
    ("As", 74.921595),
    ("Se", 78.971),
    ("Br", 79.904),
    ("Kr", 83.798),
    ("Rb", 85.4678),
    ("Sr", 87.62),
    ("Y", 88.90584),
    ("Zr", 91.224),
    ("Nb", 92.90637),
    ("Mo", 95.95),
    ("Tc", 98.),
    ("Ru", 101.07),
    ("Rh", 102.90549),
    ("Pd", 106.42),
    ("Ag", 107.8682),
    ("Cd", 112.414),
    ("In", 114.818),
    ("Sn", 118.710),
    ("Sb", 121.760),
    ("Te", 127.60),
    ("I", 126.90447),
    ("Xe", 131.293),
    ("Cs", 132.90545196),
    ("Ba", 137.327),
    ("La", 138.90547),
    ("Ce", 140.116),
    ("Pr", 140.90766),
    ("Nd", 144.242),
    ("Pm", 145.),
    ("Sm", 150.36),
    ("Eu", 151.964),
    ("Gd", 157.25),
    ("Tb", 158.925354),
    ("Dy", 162.500),
    ("Ho", 164.930328),
    ("Er", 167.259),
    ("Tm", 168.934218),
    ("Yb", 173.045),
    ("Lu", 174.9668),
    ("Hf", 178.49),
    ("Ta", 180.94788),
    ("W", 183.84),
    ("Re", 186.207),
    ("Os", 190.23),
    ("Ir", 192.217),
    ("Pt", 195.084),
    ("Au", 196.966570),
    ("Hg", 200.592),
    ("Tl", 204.38),
    ("Pb", 207.2),
    ("Bi", 208.98040),
    ("Po", 209.),
    ("At", 210.),
    ("Rn", 222.),
    ("Fr", 223.),
    ("Ra", 226.),
    ("Ac", 227.),
    ("Th", 232.0377),
    ("Pa", 231.03588),
    ("U", 238.02891),
    ("Np", 237.),
    ("Pu", 244.),
    ("Am", 243.),
    ("Cm", 247.),
    ("Bk", 247.),
    ("Cf", 251.),
    ("Es", 252.),
    ("Fm", 257.),
    ("Md", 258.),
    ("No", 259.),
    ("Lr", 266.),
    ("Rf", 267.),
    ("Db", 268.),
    ("Sg", 269.),
    ("Bh", 270.),
    ("Hs", 269.),
    ("Mt", 278.),
    ("Ds", 281.),
    ("Rg", 282.),
    ("Cn", 285.),
    ("Nh", 286.),
    ("Fl", 289.),
    ("Mc", 290.),
    ("Lv", 293.),
    ("Ts", 294.),
    ("Og", 294.),
];

/// Atomic number from a case-sensitive element symbol.
pub fn atomic_number(symbol: &str) -> Option<usize> {
    ELEMENTS
        .iter()
        .position(|&(s, _)| s == symbol)
        .map(|i| i + 1)
}
/// Default mass in amu. Override individual masses in [System] for isotopes.
pub fn atomic_mass(symbol: &str) -> Option<f64> {
    atomic_number(symbol).map(|i| ELEMENTS[i - 1].1)
}

/// Stable identity within one trajectory. Zero and negative input IDs are valid.
pub type AtomId = i64;

// Traverse the positive IDs once, starting just above the highest input ID.
// Retaining only the original set handles even an input containing i64::MAX
// without a growing log of deleted IDs during long insertion/deletion runs.
pub(crate) struct IdSource {
    original: Vec<AtomId>,
    visited: u64,
}

impl IdSource {
    pub fn new(ids: &[AtomId]) -> Self {
        let mut original = ids.to_vec();
        original.sort_unstable();
        Self {
            original,
            visited: 0,
        }
    }

    pub fn peek(&mut self) -> Result<AtomId> {
        let start = self.original.last().copied().unwrap_or(0).max(0) as u64;
        let count = AtomId::MAX as u64;
        while self.visited < count {
            let id = ((start + self.visited) % count + 1) as AtomId;
            if self.original.binary_search(&id).is_err() {
                return Ok(id);
            }
            self.visited += 1;
        }
        invalid("atom ID space exhausted")
    }

    pub fn consume(&mut self) {
        self.visited += 1;
    }
}

/// Initial conditions. All arrays use the same atom order, preserved by a run.
#[derive(Clone, Debug, PartialEq)]
pub struct System {
    /// Periodic lattice.
    pub cell: Cell,
    /// Unique atom IDs, independent of array indices.
    pub ids: Vec<AtomId>,
    /// Chemical symbols (case sensitive).
    pub species: Vec<String>,
    /// Atomic masses in amu.
    pub masses: Vec<f64>,
    /// Unwrapped Cartesian positions in Å.
    pub positions: Vec<Vec3>,
    /// Velocities in Å/fs.
    pub velocities: Vec<Vec3>,
}

impl System {
    pub(crate) fn retain_mask(&mut self, mask: &[u8], keep: u8) {
        fn select<T>(rows: &mut Vec<T>, mask: &[u8], keep: u8) {
            assert_eq!(rows.len(), mask.len());
            let mut flags = mask.iter();
            rows.retain(|_| *flags.next().unwrap() == keep);
        }
        select(&mut self.positions, mask, keep);
        select(&mut self.velocities, mask, keep);
        select(&mut self.masses, mask, keep);
        select(&mut self.ids, mask, keep);
        select(&mut self.species, mask, keep);
    }

    pub(crate) fn selected(&self, mask: &[u8], count: usize) -> Self {
        let mut s = Self {
            cell: self.cell,
            ids: Vec::with_capacity(count),
            species: Vec::with_capacity(count),
            masses: Vec::with_capacity(count),
            positions: Vec::with_capacity(count),
            velocities: Vec::with_capacity(count),
        };
        for (i, &keep) in mask.iter().enumerate() {
            if keep == 0 {
                continue;
            }
            s.ids.push(self.ids[i]);
            s.species.push(self.species[i].clone());
            s.masses.push(self.masses[i]);
            s.positions.push(self.positions[i]);
            s.velocities.push(self.velocities[i]);
        }
        s
    }

    /// Use default elemental masses and zero velocities.
    pub fn new(
        cell: Cell,
        species: impl IntoIterator<Item = impl Into<String>>,
        positions: Vec<Vec3>,
    ) -> Result<Self> {
        let species: Vec<String> = species.into_iter().map(Into::into).collect();
        let masses = species
            .iter()
            .map(|s| atomic_mass(s).ok_or_else(|| Error(format!("unknown element {s}"))))
            .collect::<Result<_>>()?;
        let system = Self {
            cell,
            ids: (1..=positions.len() as AtomId).collect(),
            species,
            masses,
            velocities: vec![[0.; 3]; positions.len()],
            positions,
        };
        system.validate()?;
        Ok(system)
    }

    /// Check all lengths, unique IDs, finite values, and positive masses.
    pub fn validate(&self) -> Result<()> {
        let n = self.positions.len();
        if n == 0
            || self.ids.len() != n
            || self.masses.len() != n
            || self.velocities.len() != n
            || self.species.len() != n
        {
            return invalid("expected equally sized, nonempty atom arrays");
        }
        if !self.ids.windows(2).all(|pair| pair[0] < pair[1]) {
            let mut ids = self.ids.clone();
            ids.sort_unstable();
            if let Some(pair) = ids.windows(2).find(|pair| pair[0] == pair[1]) {
                return invalid(format!("duplicate atom ID {}", pair[0]));
            }
        }
        if !self.masses.iter().copied().all(positive)
            || !self
                .positions
                .iter()
                .chain(&self.velocities)
                .flatten()
                .all(|x| x.is_finite())
        {
            return invalid("expected finite positions and velocities and finite positive masses");
        }
        Ok(())
    }

    /// Exchange two rows of the initial state, including all atom properties
    /// and IDs. As for slice swaps, both indices must be in bounds.
    pub fn swap_atoms(&mut self, i: usize, j: usize) {
        self.ids.swap(i, j);
        self.species.swap(i, j);
        self.positions.swap(i, j);
        self.velocities.swap(i, j);
        self.masses.swap(i, j);
    }

    /// Draw independent Maxwell velocities. No center-of-mass constraint or
    /// subsequent rescaling is applied. Each atom's ID chooses its draw,
    /// independently of its position in the input or worker assignment.
    pub fn thermalize(&mut self, temperature: f64, seed: u64) -> Result<()> {
        self.validate()?;
        self.check_variance(temperature)?;
        for ((v, &m), &id) in self.velocities.iter_mut().zip(&self.masses).zip(&self.ids) {
            let mut rng = Stream::initial(seed, id);
            let sigma = (KB * temperature / (MASS_VELOCITY_TO_EV * m)).sqrt();
            *v = std::array::from_fn(|_| sigma * rng.normal());
        }
        Ok(())
    }

    pub(crate) fn check_variance(&self, temperature: f64) -> Result<()> {
        if !positive(temperature) {
            return invalid("expected positive temperature in K");
        }
        if self
            .masses
            .iter()
            .any(|&m| !positive(KB * temperature / (MASS_VELOCITY_TO_EV * m)))
        {
            return invalid("thermal velocity variance is not representable");
        }
        Ok(())
    }
    /// Total kinetic energy in eV.
    pub fn kinetic_energy(&self) -> f64 {
        // Shorter, independent sums avoid the bias of adding thousands
        // of equal terms in a single accumulator.
        let mut partial = [0.; 8];
        for (i, (&v, &m)) in self.velocities.iter().zip(&self.masses).enumerate() {
            partial[i % 8] += m * dot(v, v);
        }
        0.5 * MASS_VELOCITY_TO_EV * partial.into_iter().sum::<f64>()
    }

    pub(crate) fn replication_shape(&self, repeats: [usize; 3]) -> Result<(Cell, usize)> {
        let count = repeats
            .iter()
            .try_fold(self.positions.len(), |n, k| n.checked_mul(*k))
            .filter(|&n| n > 0 && n <= i32::MAX as usize)
            .ok_or_else(|| Error("invalid replication factors".into()))?;
        let cell = Cell::new(std::array::from_fn(|a| {
            mul(self.cell.vectors()[a], repeats[a] as f64)
        }))?;
        Ok((cell, count))
    }

    /// Tile along the three lattice vectors, copying velocities and masses.
    /// The original cell keeps its IDs. All replicas get fresh IDs.
    pub fn replicate(&self, repeats: [usize; 3]) -> Result<Self> {
        self.validate()?;
        let (cell, count) = self.replication_shape(repeats)?;
        let mut result = Self {
            cell,
            ids: Vec::with_capacity(count),
            positions: Vec::with_capacity(count),
            velocities: Vec::with_capacity(count),
            species: Vec::with_capacity(count),
            masses: Vec::with_capacity(count),
        };
        result.ids.extend_from_slice(&self.ids);
        let mut source = IdSource::new(&self.ids);
        while result.ids.len() < count {
            result.ids.push(source.peek()?);
            source.consume();
        }
        for i in 0..repeats[0] {
            for j in 0..repeats[1] {
                for k in 0..repeats[2] {
                    let shift = self.cell.cartesian([i as f64, j as f64, k as f64]);
                    result
                        .positions
                        .extend(self.positions.iter().map(|&p| add(p, shift)));
                    result.species.extend_from_slice(&self.species);
                    result.masses.extend_from_slice(&self.masses);
                    result.velocities.extend_from_slice(&self.velocities);
                }
            }
        }
        Ok(result)
    }

    /// Write one extended XYZ frame in input atom order. Positions are
    /// unwrapped and velocities are in Å/fs. Use a buffered writer when
    /// streaming multiple frames. This does not save thermostat state.
    pub fn write_xyz(&self, out: impl std::io::Write) -> Result<()> {
        self.validate()?;
        self.write_frame(|| Ok(out), None, None).map(drop)
    }

    pub(crate) fn write_frame<W: std::io::Write>(
        &self,
        open: impl FnOnce() -> Result<W>,
        clock: Option<(u64, f64)>,
        mask: Option<&[u8]>,
    ) -> Result<W> {
        if self
            .species
            .iter()
            .any(|name| name.is_empty() || name.contains(char::is_whitespace))
        {
            return invalid("XYZ species must be nonempty words");
        }
        let n = mask.map_or(self.ids.len(), |m| m.iter().map(|&x| x as usize).sum());
        let mut out = open()?;
        writeln!(out, "{n}")?;
        let mut lattice = self.cell.vectors().into_iter().flatten();
        write!(out, "Lattice=\"{}", lattice.next().unwrap())?;
        for component in lattice {
            write!(out, " {component}")?;
        }
        write!(
            out,
            "\" Properties=species:S:1:pos:R:3:vel:R:3:mass:R:1:id:I:1 pbc=\"T T T\""
        )?;
        if let Some((step, time)) = clock {
            write!(out, " Step={step} Time={time}")?;
        }
        writeln!(out)?;
        for i in 0..self.positions.len() {
            if mask.is_some_and(|m| m[i] == 0) {
                continue;
            }
            let [x, y, z] = self.positions[i];
            let [vx, vy, vz] = self.velocities[i];
            writeln!(
                out,
                "{} {x} {y} {z} {vx} {vy} {vz} {} {}",
                self.species[i], self.masses[i], self.ids[i]
            )?;
        }
        Ok(out)
    }

    /// Read the first frame of an extended XYZ file.
    pub fn read_xyz(path: impl AsRef<Path>) -> Result<Self> {
        Self::parse_xyz(&std::fs::read_to_string(path)?)
    }

    /// Load the first periodic frame. Supports `species`, `pos`, and optional
    /// `vel` or `velocity` (Å/fs), `mass` and `id:I:1` columns in the Properties
    /// schema. Without an ID column, IDs start at one in file order.
    pub fn parse_xyz(text: &str) -> Result<Self> {
        let mut lines = text.lines();
        let n = lines
            .next()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0 && n <= text.len())
            .ok_or_else(|| Error("invalid XYZ atom count".into()))?;
        let header = lines
            .next()
            .ok_or_else(|| Error("missing XYZ header".into()))?;
        let [lattice, schema, periodicity] = attributes(header)?;
        if let Some(flags) = periodicity {
            let flags: Vec<_> = flags.split_whitespace().collect();
            if !matches!(flags.len(), 1 | 3)
                || flags
                    .iter()
                    .any(|v| !matches!(v.to_ascii_lowercase().as_str(), "1" | "t" | "true"))
            {
                return invalid("only fully periodic XYZ cells are supported");
            }
        }
        let lattice = lattice.ok_or_else(|| Error("missing XYZ Lattice".into()))?;
        let nums = lattice
            .split_whitespace()
            .map(number)
            .collect::<Result<Vec<_>>>()?;
        if nums.len() != 9 {
            return invalid("expected nine XYZ Lattice entries");
        }
        let cell = Cell::new(std::array::from_fn(|i| {
            std::array::from_fn(|j| nums[3 * i + j])
        }))?;
        let schema = schema.unwrap_or("species:S:1:pos:R:3");
        let fields: Vec<_> = schema.split(':').collect();
        let (mut symbol, mut pos, mut vel, mut mass, mut id) = (None, None, None, None, None);
        let mut width = 0usize;
        for item in fields.chunks(3) {
            let [name, kind, count] = item else {
                return invalid("malformed XYZ Properties");
            };
            let count = count
                .parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| Error("invalid XYZ field width".into()))?;
            let slot = match (*name, *kind, count) {
                ("species", "S", 1) => Some(&mut symbol),
                ("pos", "R" | "I", 3) => Some(&mut pos),
                ("vel" | "velocity" | "velocities", "R" | "I", 3) => Some(&mut vel),
                ("mass" | "masses", "R" | "I", 1) => Some(&mut mass),
                ("id", "I", 1) => Some(&mut id),
                (
                    "species" | "pos" | "vel" | "velocity" | "velocities" | "mass" | "masses"
                    | "id",
                    _,
                    _,
                ) => {
                    return invalid(format!("wrong type or count for XYZ column {name}"));
                }
                _ => None,
            };
            if slot.is_some_and(|s| s.replace(width).is_some()) {
                return invalid(format!("duplicate XYZ column {name}"));
            }
            width = width
                .checked_add(count)
                .ok_or_else(|| Error("XYZ row too wide".into()))?;
        }
        let (Some(symbol), Some(pos)) = (symbol, pos) else {
            return invalid("XYZ requires species and pos columns");
        };
        let mut system = Self {
            cell,
            ids: Vec::new(),
            species: Vec::new(),
            masses: Vec::new(),
            positions: Vec::new(),
            velocities: Vec::new(),
        };
        for i in 0..n {
            let row: Vec<_> = lines.next().unwrap_or("").split_whitespace().collect();
            if row.len() < width {
                return invalid(format!("missing XYZ fields for atom {i}"));
            }
            let triplet = |p: usize| -> Result<Vec3> {
                Ok([number(row[p])?, number(row[p + 1])?, number(row[p + 2])?])
            };
            let name = row[symbol];
            system.ids.push(match id {
                Some(index) => row[index].parse::<AtomId>().map_err(|_| {
                    Error(format!(
                        "invalid XYZ atom ID {:?} on line {}",
                        row[index],
                        i + 3
                    ))
                })?,
                None => (i + 1) as AtomId,
            });
            system.species.push(name.to_owned());
            system.positions.push(triplet(pos)?);
            system
                .velocities
                .push(vel.map(triplet).transpose()?.unwrap_or([0.; 3]));
            system.masses.push(match mass {
                Some(index) => number(row[index])?,
                None => {
                    atomic_mass(name).ok_or_else(|| Error(format!("unknown element {name}")))?
                }
            });
        }
        system.validate()?;
        Ok(system)
    }
}

fn number(s: &str) -> Result<f64> {
    s.parse()
        .map_err(|_| Error(format!("invalid XYZ number {s}")))
}
// Recognize whole attributes, skipping quoted metadata. A malformed
// periodicity or column declaration must never silently become a default.
fn attributes(mut text: &str) -> Result<[Option<&str>; 3]> {
    let mut result = [None; 3];
    while !text.trim_start().is_empty() {
        text = text.trim_start();
        let boundary = text
            .find(|c: char| c.is_whitespace() || c == '=')
            .unwrap_or(text.len());
        let name = &text[..boundary];
        if name.is_empty() {
            return invalid("empty XYZ header key");
        }
        let index = ["Lattice", "Properties", "pbc"]
            .iter()
            .position(|key| key.eq_ignore_ascii_case(name));
        text = text[boundary..].trim_start();
        let Some(tail) = text.strip_prefix('=') else {
            if index.is_some() {
                return invalid(format!("missing XYZ value for {name}"));
            }
            continue;
        };
        text = tail.trim_start();
        let value = if let Some(delimiter @ ('"' | '\'')) = text.chars().next() {
            let (value, rest) = text[1..]
                .split_once(delimiter)
                .ok_or_else(|| Error(format!("unterminated XYZ value for {name}")))?;
            if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
                return invalid(format!("trailing characters after XYZ value for {name}"));
            }
            text = rest;
            value
        } else {
            let end = text.find(char::is_whitespace).unwrap_or(text.len());
            let value = &text[..end];
            text = &text[end..];
            value
        };
        if index.is_some_and(|i| result[i].replace(value).is_some()) {
            return invalid(format!("duplicate XYZ attribute {name}"));
        }
    }
    Ok(result)
}
