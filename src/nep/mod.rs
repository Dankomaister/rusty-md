// Worker wall times must be measurable without instrumenting each site.
// The full profile also counts occupied lanes and times the NEP phases.
macro_rules! start_site {
    ($name:ident) => {
        #[cfg(feature = "profile")]
        start_clock!($name);
    };
}
macro_rules! charge_site {
    ($counter:expr,$name:ident) => {
        #[cfg(feature = "profile")]
        charge!($counter, $name);
    };
}
pub(crate) mod angular;
mod model;
pub use model::{Dimensions, Nep4};
mod parameters;
mod portable;
pub(crate) use parameters::Prepared;
#[cfg(target_arch = "x86_64")]
mod network;
#[cfg(target_arch = "x86_64")]
mod wide;
#[cfg(target_arch = "x86_64")]
pub(crate) use wide::Wide;

// On steps with near-coincident atoms, even 1/r can overflow while
// the product with an angular derivative is finite. Multiply lengths
// by 2^64 before inversion. After forming the moments, undo that factor
// in the angular values used for tangents only (never in dg/dr).
const CONTACT_SCALE: f64 = 18_446_744_073_709_551_616.;

#[cold]
fn contact_geometry(delta: crate::Vec3) -> (f64, crate::Vec3, f64) {
    let (r, unit) = crate::geometry::direction(crate::geometry::mul(delta, CONTACT_SCALE));
    (r / CONTACT_SCALE, unit, r.recip())
}
