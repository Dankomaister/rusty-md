//! GPUMD NEP4 text format. Dimensions are checked before reading weights.
use crate::{Error, Result, atomic_number, invalid, positive};
use std::{
    path::Path,
    str::{FromStr, Lines},
    sync::Arc,
};

pub(super) const MAX_CHANNELS: usize = 32;
pub(super) const MAX_BASIS: usize = 32;
pub(super) const MAX_L: usize = 8;
pub(super) const MAX_HIDDEN: usize = 1024;

/// Counts in a loaded NEP4 model. Radial and angular channel and basis
/// counts are one greater than the corresponding maximum order in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dimensions {
    /// Number of radial descriptor channels.
    pub radial: usize,
    /// Number of channels for each angular invariant.
    pub angular: usize,
    /// Number of functions in each radial expansion.
    pub radial_basis: usize,
    /// Number of functions in each angular expansion.
    pub angular_basis: usize,
    /// Highest spherical harmonic degree. Zero disables angular descriptors.
    pub l_max: usize,
    /// Optional terms in file order (222, 1111, 112, 123, 233, 134).
    pub extra: [bool; 6],
    /// Hidden neurons in the network for each element.
    pub hidden: usize,
}
impl Dimensions {
    /// Number of inputs to the neural network.
    pub fn descriptors(&self) -> usize {
        self.radial + self.angular * (self.l_max + self.extra.iter().filter(|&&b| b).count())
    }
    pub(super) fn components(&self) -> usize {
        self.l_max * (self.l_max + 2)
    }
}

/// A checked `nep4` or fixed-radius `nep4_zbl` fit. Cloning shares weights.
/// Parse once and reuse across simulations with different element subsets.
#[derive(Clone)]
pub struct Nep4(pub(super) Arc<Model>);

impl std::fmt::Debug for Nep4 {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.debug_struct("Nep4")
            .field("species", &self.species())
            .field("dimensions", &self.dimensions())
            .field("zbl", &self.zbl())
            .finish_non_exhaustive()
    }
}
impl Nep4 {
    #[cfg(feature = "cuda")]
    pub(crate) fn parameters(&self) -> &[f64] {
        &self.0.weights
    }

    /// Load a UTF-8 NEP file. Model neighbor counts are only hints.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        std::fs::read_to_string(path)?.parse()
    }
    /// Model elements in parameter order, including absent elements.
    pub fn species(&self) -> &[String] {
        &self.0.species
    }
    /// Descriptor, basis and network sizes stored by the fit.
    pub fn dimensions(&self) -> Dimensions {
        self.0.dim
    }
    /// [Radial, angular] radii per model element, in Å.
    pub fn cutoffs(&self) -> &[[f64; 2]] {
        &self.0.cutoffs
    }
    /// Optional [inner, outer] radii of the universal ZBL switch, in Å.
    pub fn zbl(&self) -> Option<[f64; 2]> {
        self.0.zbl
    }
}

pub(super) struct Model {
    pub species: Vec<String>,
    pub cutoffs: Vec<[f64; 2]>,
    pub dim: Dimensions,
    pub zbl: Option<[f64; 2]>,
    pub weights: Vec<f64>,
}

fn header<'a>(lines: &mut Lines<'a>, label: &str) -> Result<Vec<&'a str>> {
    let line = lines
        .find(|s| !s.trim().is_empty())
        .ok_or_else(|| Error(format!("missing NEP4 {label} line")))?;
    let mut fields = line.split_whitespace();
    if fields.next() != Some(label) {
        return invalid(format!("expected NEP4 {label} line, found {line:?}"));
    }
    Ok(fields.collect())
}
fn integer(s: &str, label: &str, limit: usize) -> Result<usize> {
    s.parse::<usize>()
        .ok()
        .filter(|&v| v <= limit)
        .ok_or_else(|| Error(format!("expected {label} in 0..={limit}, got {s:?}")))
}
fn orders(lines: &mut Lines<'_>, label: &str, limit: usize) -> Result<(usize, usize)> {
    let fields = header(lines, label)?;
    let [a, b] = fields.as_slice() else {
        return invalid(format!("expected two {label} orders"));
    };
    Ok((
        integer(a, label, limit - 1)? + 1,
        integer(b, label, limit - 1)? + 1,
    ))
}
fn real(s: &str) -> Result<f64> {
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| Error(format!("invalid NEP4 real {s:?}")))
}

impl FromStr for Nep4 {
    type Err = Error;
    fn from_str(text: &str) -> Result<Self> {
        let mut lines = text.trim().lines();
        let mut first = lines.next().unwrap_or("").split_whitespace();
        let zbl = match first.next() {
            Some("nep4") => false,
            Some("nep4_zbl") => true,
            _ => return invalid("expected a nep4 or nep4_zbl energy model"),
        };
        let nt = integer(first.next().unwrap_or(""), "species count", 118)?;
        let species: Vec<_> = first.map(str::to_owned).collect();
        if nt == 0 || species.len() != nt {
            return invalid("missing or excess NEP4 species");
        }
        for (i, s) in species.iter().enumerate() {
            if atomic_number(s).is_none() || species[..i].contains(s) {
                return invalid(format!("unknown or repeated NEP4 element {s:?}"));
            }
        }
        let zbl = if zbl {
            let z = header(&mut lines, "zbl")?;
            let [inner, outer] = z.as_slice() else {
                return invalid("only fixed universal ZBL switching radii are supported");
            };
            let (inner, outer) = (real(inner)?, real(outer)?);
            if inner < 0. || outer <= inner {
                return invalid(
                    "expected fixed ZBL radii 0 <= inner < outer; flexible ZBL is unsupported",
                );
            }
            if !positive(outer * outer) || !positive(std::f64::consts::PI / (outer - inner)) {
                return invalid("ZBL range or switch frequency is not representable");
            }
            Some([inner, outer])
        } else {
            None
        };
        let cut = header(&mut lines, "cutoff")?;
        if cut.len() != 4 && cut.len() != 2 * nt + 2 {
            return invalid(
                "expected global or per-species radial/angular cutoffs and two neighbor hints",
            );
        }
        for hint in &cut[cut.len() - 2..] {
            integer(hint, "neighbor count", usize::MAX)?;
        }
        let mut cutoffs = Vec::with_capacity(nt);
        for i in 0..nt {
            let k = if cut.len() == 4 { 0 } else { 2 * i };
            let radii = [real(cut[k])?, real(cut[k + 1])?];
            if !radii.into_iter().all(|r| positive(r) && positive(r * r)) {
                return invalid("expected positive finite NEP4 cutoffs");
            }
            cutoffs.push(radii);
        }
        let (radial, angular) = orders(&mut lines, "n_max", MAX_CHANNELS)?;
        let (radial_basis, angular_basis) = orders(&mut lines, "basis_size", MAX_BASIS)?;
        let l = header(&mut lines, "l_max")?;
        if !(3..=7).contains(&l.len()) {
            return invalid("expected l_max followed by degree and two to six switches");
        }
        let l_max = integer(l[0], "l_max", MAX_L)?;
        let mut extra = [false; 6];
        for (k, &s) in l[1..].iter().enumerate() {
            extra[k] = integer(s, "l_max switch", if k == 0 { 2 } else { 1 })? != 0;
            if extra[k] && l_max < [2, 1, 2, 3, 3, 4][k] {
                return invalid(format!(
                    "l_max={l_max} too small for optional invariant {}",
                    k + 1
                ));
            }
        }
        let ann = header(&mut lines, "ANN")?;
        let [width, "0"] = ann.as_slice() else {
            return invalid("only ANN <hidden width> 0 is supported");
        };
        let hidden = integer(width, "hidden width", MAX_HIDDEN)?;
        if hidden == 0 {
            return invalid("expected at least one hidden neuron");
        }
        let dim = Dimensions {
            radial,
            angular,
            radial_basis,
            angular_basis,
            l_max,
            extra,
            hidden,
        };
        let inputs = dim.descriptors();
        let expected = nt * hidden * (inputs + 2)
            + 1
            + nt * nt * (radial * radial_basis + angular * angular_basis)
            + inputs;
        let mut weights = Vec::with_capacity(expected.min(text.len() / 2));
        for s in lines.flat_map(str::split_whitespace) {
            if weights.len() == expected {
                return invalid("trailing data after NEP4 descriptor scales");
            }
            weights.push(real(s)?);
        }
        if weights.len() != expected {
            return invalid(format!(
                "truncated NEP4 data: expected {expected} values, found {}",
                weights.len()
            ));
        }
        Ok(Self(Arc::new(Model {
            species,
            cutoffs,
            dim,
            zbl,
            weights,
        })))
    }
}
