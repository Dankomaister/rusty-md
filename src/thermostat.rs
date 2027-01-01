use crate::{KB, Result, invalid, positive, random::Stream};

// Keep the device integrator beside the CUDA kernels while giving it
// access to the private chain representation and splitting coefficients.
#[cfg(feature = "cuda")]
#[path = "cuda/chain.rs"]
mod device;

/// Temperature control. Both NVT variants use all 3N degrees of freedom.
/// Temperature is in K and the coupling time `tau` is in fs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Ensemble {
    /// Microcanonical velocity Verlet.
    #[default]
    Nve,
    /// Four-element Nosé–Hoover chain, symmetrically split around Verlet.
    NoseHoover {
        /// Positive target temperature in K.
        temperature: f64,
        /// Positive coupling time in fs, used to set all four inertias.
        tau: f64,
    },
    /// Global stochastic velocity rescaling after the Verlet step.
    /// Requires positive kinetic energy initially and before each rescaling.
    Svr {
        /// Positive target temperature in K.
        temperature: f64,
        /// Positive kinetic energy relaxation time in fs.
        tau: f64,
        /// Stream key combined with the absolute step number.
        seed: u64,
    },
}

impl Ensemble {
    /// Prescribed target in K for a thermostat, or None for NVE.
    pub fn temperature(self) -> Option<f64> {
        match self {
            Self::NoseHoover { temperature, .. } | Self::Svr { temperature, .. } => {
                Some(temperature)
            }
            Self::Nve => None,
        }
    }

    pub(crate) fn tau(self) -> Option<f64> {
        match self {
            Self::NoseHoover { tau, .. } | Self::Svr { tau, .. } => Some(tau),
            Self::Nve => None,
        }
    }

    pub(crate) fn with_temperature(self, temperature: f64) -> Result<Self> {
        match self {
            Self::NoseHoover { tau, .. } => Ok(Self::NoseHoover { temperature, tau }),
            Self::Svr { tau, seed, .. } => Ok(Self::Svr {
                temperature,
                tau,
                seed,
            }),
            Self::Nve => invalid("temperature program requires NVT"),
        }
    }

    // Check what can be known ahead of a switch. Population and kinetic
    // energy may both change by the time the command is reached.
    pub(crate) fn validate_parameters(self, dt: f64) -> Result<()> {
        let (temperature, tau) = match self {
            Self::Nve => return Ok(()),
            Self::NoseHoover { temperature, tau }
            | Self::Svr {
                temperature, tau, ..
            } => (temperature, tau),
        };
        if !positive(temperature * KB) || !positive(tau) || !positive(dt / tau) {
            return invalid("thermostat temperature and coupling time must be positive and finite");
        }
        if matches!(self, Self::Svr { .. })
            && !positive(-0.5 * temperature * KB * (-dt / tau).exp_m1())
        {
            return invalid("SVR noise variance is not representable");
        }
        if matches!(self, Self::NoseHoover { .. }) {
            if !positive(temperature * KB * tau * tau) {
                return invalid("thermostat chain inertia is not representable");
            }
            if 10. * (dt / tau) > u16::MAX as f64 {
                return invalid("thermostat coupling requires too many chain substeps");
            }
        }
        Ok(())
    }

    pub(crate) fn validate(self, dt: f64, kinetic: f64, df: usize) -> Result<()> {
        self.validate_parameters(dt)?;
        match self {
            Self::NoseHoover { temperature, tau } => {
                if !positive(df as f64 * (temperature * KB) * tau * tau) {
                    return invalid("thermostat chain inertia is not representable");
                }
                if cycles(dt / tau, df, kinetic, temperature * KB) > u16::MAX as usize {
                    return invalid("thermostat coupling requires too many chain substeps");
                }
            }
            Self::Svr { .. } if kinetic <= 0. => {
                return invalid(
                    "SVR needs nonzero initial velocities; call System::thermalize first",
                );
            }
            _ => (),
        }
        Ok(())
    }
}

// A single evaluator owns the list and worker team for its entire life.
// Match the current controller at segment entry, never on a timestep.
#[derive(Clone, Copy)]
pub(crate) enum Controller {
    Nve(Nve),
    Chain(Chain),
    Svr(Svr),
}

impl Controller {
    pub fn new(ensemble: Ensemble, dt: f64, df: usize, kinetic: f64) -> Self {
        match ensemble {
            Ensemble::Nve => Self::Nve(Nve),
            Ensemble::NoseHoover { temperature, tau } => {
                Self::Chain(Chain::new(temperature, tau, dt, df, kinetic))
            }
            Ensemble::Svr {
                temperature,
                tau,
                seed,
            } => Self::Svr(Svr::new(temperature, tau, seed, dt, df)),
        }
    }

    pub fn resize(&mut self, df: usize, kinetic: f64, dt: f64, ensemble: Ensemble) {
        match self {
            Self::Nve(_) => (),
            Self::Svr(svr) => svr.df = df,
            Self::Chain(chain) => {
                let Ensemble::NoseHoover { temperature, tau } = ensemble else {
                    unreachable!()
                };
                chain.update(temperature, tau, dt, df, kinetic);
            }
        }
    }

    pub fn bath_energy(&self) -> Option<f64> {
        match self {
            Self::Chain(chain) => chain.bath_energy(),
            _ => None,
        }
    }
}

/// Hooks return a global scale so the integrator can fuse it with a kick.
pub(crate) trait Control: Copy + Send + 'static {
    #[cfg(test)]
    fn reverse_chain(&mut self) -> [[f64; 4]; 2] {
        unreachable!("the reversal test requires a Nosé–Hoover chain")
    }

    const NEEDS_KINETIC: bool;
    const BEFORE: bool;
    fn before(&mut self, _kinetic: f64) -> f64 {
        1.
    }
    fn after(&mut self, _kinetic: f64, _step: u64) -> f64 {
        1.
    }
    fn bath_energy(&self) -> Option<f64> {
        None
    }
}

// A driven segment updates only the target-dependent coefficients.
// All validation precedes the first physical or thermostat operation.
pub(crate) trait Thermostat: Control {
    fn retarget(&mut self, temperature: f64, tau: f64, dt: f64, kinetic: f64) -> Result<Ensemble>;
}

#[derive(Clone, Copy)]
pub(crate) struct Nve;
impl Control for Nve {
    const NEEDS_KINETIC: bool = false;
    const BEFORE: bool = false;
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "cuda", repr(C), derive(cuda_core::DeviceCopy))]
pub(crate) struct Svr {
    seed: u64,
    decay_sqrt: f64,
    noise: f64,
    one_minus_decay: f64,
    df: usize,
}
impl Svr {
    pub fn new(temperature: f64, tau: f64, seed: u64, dt: f64, df: usize) -> Self {
        let one_minus_decay = -(-dt / tau).exp_m1();
        Self {
            seed,
            one_minus_decay,
            decay_sqrt: (-0.5 * dt / tau).exp(),
            noise: (0.5 * temperature * KB * one_minus_decay).sqrt(),
            df,
        }
    }
}
impl Thermostat for Svr {
    fn retarget(&mut self, temperature: f64, tau: f64, _: f64, _: f64) -> Result<Ensemble> {
        let variance = 0.5 * temperature * KB * self.one_minus_decay;
        if !positive(variance) {
            return invalid("SVR target temperature must give a positive finite noise variance");
        }
        self.noise = variance.sqrt();
        Ok(Ensemble::Svr {
            temperature,
            tau,
            seed: self.seed,
        })
    }
}
impl Control for Svr {
    const NEEDS_KINETIC: bool = true;
    const BEFORE: bool = false;
    fn after(&mut self, kinetic: f64, step: u64) -> f64 {
        // Exact transition for the global kinetic energy. The squared
        // longitudinal component is noncentral, the other df-1 are central.
        let mut rng = Stream::new(self.seed, step);
        let parallel = self.decay_sqrt * kinetic.sqrt() + self.noise * rng.normal();
        let other = self.noise * self.noise * rng.chi_squared(self.df - 1);
        ((parallel * parallel + other) / kinetic)
            .sqrt()
            .copysign(parallel)
    }
}

// Dimensionless time is measured in coupling times. A large quench
// can transfer O(g) thermal units to a single link, so its scaled
// friction can grow as sqrt(g). Limit the scaled step and, at smaller
// dt, decrease it as sqrt(dt/tau) to retain at least second-order
// convergence of the overall splitting. Fix the count for the whole
// fixed-membership interval so time reversal and output cannot change it.
pub(crate) fn cycles(h: f64, df: usize, kinetic: f64, kt: f64) -> usize {
    // Scale up for hot starts. Use the larger of twice the initial and
    // target kinetic energies in units of kT. This is a resolution
    // heuristic. Extreme later energy transfers can still require smaller dt.
    let units = (df as f64).max(2. * (kinetic / kt));
    // The sqrt term budgets for both the auxiliary links (small gases
    // can be stiff too) and the system-size-dependent quench. The last
    // two terms limit h and h sqrt(units) per cycle at stronger coupling.
    ((25. + units / 128.) * h)
        .sqrt()
        .max(units.sqrt() * h / 3.)
        .max(10. * h)
        .ceil()
        .max(1.) as usize
}

// Interpolate the common small arguments. With h = 1/32 the
// interpolation bound is 2 exp(h) (h/2)^8 / 8! < 2e-19.
#[inline(always)]
fn damping_exp<const FUSED: bool>(x: f64) -> f64 {
    const H: f64 = 1. / 32.;
    const C: [f64; 8] = crate::math::coefficients(H, [1.; 4]);
    if x.abs() > H {
        return x.exp();
    }
    let y = x * x;
    let mad = crate::math::multiply_add::<FUSED>;
    let a = mad(x, C[2], C[1]);
    let b = mad(x, C[4], C[3]);
    let c = mad(y, C[7], mad(x, C[6], C[5]));
    mad(x, mad(y * y, c, mad(y, b, a)), C[0])
}

// Palindromic composition A B A B ... A. Each pair is an even-link
// flow followed by an odd-link flow. A final A with the first weight
// completes the symmetry. Minimize the Euclidean norm of the
// fifth-degree series residual subject to the fourth-order conditions.
// See the series test below and docs/ARCHITECTURE.md for the derivation.
const SPLIT: [(f64, f64); 5] = {
    let a = 0.095_369_047_050_677_14;
    let b = 0.459_977_856_607_780_95;
    let c = 0.5 - (a + b);
    let d = 0.257_585_032_409_698_04;
    let e = -0.165_428_557_427_279_33;
    let f = 1. - 2. * (d + e);
    [(a, d), (b, e), (c, f), (c, e), (b, d)]
};

#[derive(Clone, Copy)]
#[cfg_attr(feature = "cuda", repr(C), derive(cuda_core::DeviceCopy))]
pub(crate) struct Chain {
    // Dimensionless time is t / tau and z is tau times the
    // friction rate. Only the first link carries a factor of g.
    eta: [f64; 4],
    z: [f64; 4],
    kt: f64,
    g: f64,
    half_dt: f64,
    cycles: usize,
}
impl Chain {
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn diagnostic(&self) -> ([f64; 4], [f64; 4], usize, f64) {
        (self.eta, self.z, self.cycles, self.half_dt)
    }

    pub fn new(temperature: f64, tau: f64, dt: f64, df: usize, kinetic: f64) -> Self {
        let kt = temperature * KB;
        let cycles = cycles(dt / tau, df, kinetic, kt);
        Self {
            eta: [0.; 4],
            z: [0.; 4],
            kt,
            g: df as f64,
            half_dt: 0.5 * (dt / tau) / cycles as f64,
            cycles,
        }
    }

    // phi(x) = expm1(x)/x with phi(0) = 1. The degree-eight Taylor
    // remainder is below exp(1/16) (1/16)^9 / 10! < 4.3e-18.
    #[inline(always)]
    fn phi<const FUSED: bool>(x: f64) -> f64 {
        if x.abs() > 1. / 16. {
            return x.exp_m1() / x;
        }
        let y = x * x;
        let z = y * y;
        let mad = crate::math::multiply_add::<FUSED>;
        let p = mad(y, mad(x, 1. / 120., 1. / 24.), mad(x, 1. / 6., 0.5));
        let q = mad(
            y,
            mad(x, 1. / 362880., 1. / 40320.),
            mad(x, 1. / 5040., 1. / 720.),
        );
        mad(x, mad(z, q, p), 1.)
    }
    // Exact update for du/dt = force - friction*u with both neighbors
    // frozen. This form stays well conditioned as friction crosses zero.
    #[inline(always)]
    fn propagate<const FUSED: bool>(u: f64, force: f64, friction: f64, h: f64) -> f64 {
        let x = -h * friction;
        let mad = crate::math::multiply_add::<FUSED>;
        mad(h * mad(-friction, u, force), Self::phi::<FUSED>(x), u)
    }
    // Count links from one. Holding the odd rates fixed lets the even
    // rates, odd coordinates and physical velocities advance together.
    #[inline(always)]
    fn even<const FUSED: bool>(&mut self, ratio: &mut f64, scale: &mut f64, h: f64) {
        let [a, b, c, d] = self.z;
        let mad = crate::math::multiply_add::<FUSED>;
        self.z[1] = Self::propagate::<FUSED>(b, mad(self.g * a, a, -1.), c, h);
        self.z[3] = mad(h, mad(c, c, -1.), d);
        let s = damping_exp::<FUSED>(-h * a);
        *scale *= s;
        *ratio *= s * s;
        self.eta[0] = mad(h, a, self.eta[0]);
        self.eta[2] = mad(h, c, self.eta[2]);
    }
    // With kinetic energy and the even rates fixed the two remaining
    // friction updates are independent.
    #[inline(always)]
    fn odd<const FUSED: bool>(&mut self, ratio: f64, h: f64) {
        let [a, b, c, d] = self.z;
        let mad = crate::math::multiply_add::<FUSED>;
        self.z[0] = Self::propagate::<FUSED>(a, ratio - 1., b, h);
        self.z[2] = Self::propagate::<FUSED>(c, mad(b, b, -1.), d, h);
        self.eta[1] = mad(h, b, self.eta[1]);
        self.eta[3] = mad(h, d, self.eta[3]);
    }
    pub(crate) fn half_step<const FUSED: bool>(&mut self, kinetic: f64) -> f64 {
        let mut ratio = 2. * kinetic / (self.g * self.kt);
        let h = self.half_dt;
        let mut scale = 1.;
        // Merge the trailing even interval of each interior cycle with
        // the first interval of the next. Apply the product of velocity
        // scales only once to the atoms at the end of the half step.
        let mut carry = 0.;
        for _ in 0..self.cycles {
            for (a, b) in SPLIT {
                self.even::<FUSED>(&mut ratio, &mut scale, (carry + a) * h);
                self.odd::<FUSED>(ratio, b * h);
                carry = 0.;
            }
            carry = SPLIT[0].0;
        }
        self.even::<FUSED>(&mut ratio, &mut scale, carry * h);
        scale
    }

    // Keep coordinates and rates when the target or membership changes.
    pub fn update(&mut self, temperature: f64, tau: f64, dt: f64, df: usize, kinetic: f64) {
        self.kt = temperature * KB;
        self.g = df as f64;
        self.cycles = cycles(dt / tau, df, kinetic, self.kt);
        self.half_dt = 0.5 * (dt / tau) / self.cycles as f64;
    }
}
impl Thermostat for Chain {
    fn retarget(&mut self, temperature: f64, tau: f64, dt: f64, kinetic: f64) -> Result<Ensemble> {
        let ensemble = Ensemble::NoseHoover { temperature, tau };
        let df = self.g as usize;
        ensemble.validate(dt, kinetic, df)?;
        self.update(temperature, tau, dt, df, kinetic);
        Ok(ensemble)
    }
}
impl Control for Chain {
    #[cfg(test)]
    fn reverse_chain(&mut self) -> [[f64; 4]; 2] {
        self.z = self.z.map(|v| -v);
        [self.z, self.eta]
    }

    const NEEDS_KINETIC: bool = true;
    const BEFORE: bool = true;
    fn before(&mut self, kinetic: f64) -> f64 {
        self.half_step::<false>(kinetic)
    }
    fn after(&mut self, kinetic: f64, _step: u64) -> f64 {
        self.half_step::<false>(kinetic)
    }
    fn bath_energy(&self) -> Option<f64> {
        let energy = |i: usize| self.eta[i] + 0.5 * self.z[i].powi(2);
        Some(self.kt * (self.g * energy(0) + energy(1) + energy(2) + energy(3)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chain_series_matches_every_word_through_degree_four() {
        // Expand the two exact flows as noncommuting series. A binary
        // word starts with a sentinel 1. Appending a generator adds a bit.
        let mut sum = [0.; 64];
        sum[1] = 1.;
        let factors = SPLIT
            .into_iter()
            .flat_map(|(a, b)| [a, b])
            .chain([SPLIT[0].0]);
        for (i, h) in factors.enumerate() {
            for k in (1..32).rev() {
                let mut node = k;
                let mut term = sum[k];
                let mut order = 0;
                while node < 32 {
                    order += 1;
                    node = 2 * node + (i & 1);
                    term *= h / f64::from(order);
                    sum[node] += term;
                }
            }
        }
        let mut expected = 1.;
        for degree in 1..=4 {
            expected /= f64::from(degree);
            for &value in &sum[1 << degree..2 << degree] {
                assert!((value - expected).abs() < 4e-16);
            }
        }
        let residual: f64 = sum[32..].iter().map(|v| (v - 1. / 120.).powi(2)).sum();
        assert!(residual.sqrt() < 0.001);
    }

    #[test]
    fn damping_integral_at_and_around_zero() {
        assert_eq!(Chain::phi::<false>(0.), 1.);
        assert_eq!(Chain::phi::<false>(f64::from_bits(1)), 1.);
        let mut ulps = 0;
        for i in -500_000..=500_000 {
            if i == 0 {
                continue;
            }
            let x = f64::from(i) / (16. * 500_000.);
            for v in [x, x.next_up(), x.next_down()] {
                for value in [Chain::phi::<false>(v), Chain::phi::<true>(v)] {
                    ulps = ulps.max(value.to_bits().abs_diff((v.exp_m1() / v).to_bits()));
                }
            }
        }
        eprintln!("chain damping integral error at most {ulps} ULP on grid");
        assert!(ulps <= 2);
    }

    #[test]
    fn small_chain_exponentials() {
        let mut ulps = 0;
        for i in -500_000..=500_000 {
            let x = f64::from(i) / (32. * 500_000.);
            for t in [x, x.next_up(), x.next_down()] {
                for value in [damping_exp::<false>(t), damping_exp::<true>(t)] {
                    ulps = ulps.max(value.to_bits().abs_diff(t.exp().to_bits()));
                }
            }
        }
        eprintln!("chain damping error at most {ulps} ULP on grid");
        assert!(ulps <= 1);
    }

    #[test]
    fn reverse_each_subcycled_quench_step() {
        for (atoms, tau) in [(64, 10.), (1000, 25.), (3000, 10.), (3000, 100.)] {
            let g = 3 * atoms;
            let mut bath = Chain::new(300., tau, 1., g, 0.5 * g as f64 * KB * 75.);
            let mut k = 0.5 * g as f64 * KB * 75.;
            let mut max_error = 0f64;
            // Undo each step separately, including the stiff end of
            // the transient. Reversal negates all friction rates.
            for _ in 0..100 {
                let (eta, z, k0) = (bath.eta, bath.z, k);
                k *= bath.half_step::<false>(k).powi(2);
                k *= bath.half_step::<false>(k).powi(2);
                let mut reverse = Chain::new(300., tau, 1., g, 0.5 * g as f64 * KB * 75.);
                reverse.eta = bath.eta;
                reverse.z = bath.z.map(|x| -x);
                let mut back = k;
                back *= reverse.half_step::<false>(back).powi(2);
                back *= reverse.half_step::<false>(back).powi(2);
                max_error = max_error.max((back / k0 - 1.).abs());
                for i in 0..4 {
                    max_error = max_error
                        .max((reverse.eta[i] - eta[i]).abs())
                        .max((reverse.z[i] + z[i]).abs());
                }
            }
            eprintln!(
                "chain reverse {atoms} atoms, tau={tau}, maximum dimensionless error {max_error:.3e}"
            );
            assert!(max_error < 1e-10);
        }
    }

    #[test]
    fn reverse_the_first_coupling_time_of_the_quench() {
        // Over one tau the continuous reverse map can magnify a
        // perturbation by 1.4e6 (tools/check_reversal.py). Exercise
        // the complete interval without resetting intermediate states.
        let k0 = 0.5 * 9000. * KB * 75.;
        for tau in [10., 100.] {
            for dt in [1., 0.5, 0.25] {
                let mut bath = Chain::new(300., tau, dt, 9000, k0);
                let mut k = k0;
                let steps = (tau / dt) as usize;
                for _ in 0..2 {
                    for step in 1..=steps {
                        k *= bath.before(k).powi(2);
                        k *= bath.after(k, step as u64).powi(2);
                    }
                    bath.reverse_chain();
                }
                assert!(k.is_finite() && bath.z.iter().chain(&bath.eta).all(|x| x.is_finite()));
                let err = bath
                    .z
                    .into_iter()
                    .chain(bath.eta)
                    .map(f64::abs)
                    .fold((k / k0 - 1.).abs(), f64::max);
                eprintln!("chain round trip tau={tau}, dt={dt}, maximum error {err:.3e}");
                assert!(err < 2e-7);
            }
        }
    }

    #[test]
    fn quench_at_fixed_internal_resolution_is_fourth_order() {
        // Hold the subcycle count fixed as dt decreases, so the order
        // test is independent of the integer setup heuristic.
        let mut last_error = [f64::INFINITY; 2];
        for refine in [1, 2, 4] {
            let mut bath = Chain::new(300., 10., 1. / refine as f64, 9000, 0.5 * 9000. * KB * 75.);
            let internal = 10;
            bath.cycles = internal;
            bath.half_dt = 0.5 / (10. * f64::from(refine) * internal as f64);
            let initial = 0.5 * 9000. * KB * 75.;
            let mut k = initial;
            let mut peak = 0f64;
            for _ in 0..100 * refine {
                k *= bath.half_step::<false>(k).powi(2);
                k *= bath.half_step::<false>(k).powi(2);
                peak = peak.max((k + bath.bath_energy().unwrap() - initial).abs() / (KB * 300.));
            }
            let errors = [(k * 2. / (9000. * KB) - 212.553780657228).abs(), peak];
            eprintln!(
                "chain fixed cycles {internal} dt={} errors {errors:?}",
                1. / f64::from(refine)
            );
            for (prev, err) in last_error.into_iter().zip(errors) {
                assert!(err < prev * 0.08 && (!prev.is_finite() || err > prev * 0.05));
            }
            last_error = errors;
        }
    }

    #[test]
    fn reversible_chain_and_extended_energy() {
        let mut t = Chain::new(300., 40., 1., 45, 0.4);
        let start = 0.4;
        let mut k = start;
        for _ in 0..2000 {
            k *= t.half_step::<false>(k).powi(2);
            assert!((k + t.bath_energy().unwrap() - start).abs() < 2e-7);
        }
        t.half_dt *= -1.;
        for _ in 0..2000 {
            k *= t.half_step::<false>(k).powi(2);
        }
        assert!((k - start).abs() < 1e-8, "{k}");
        assert!(t.z.iter().all(|v| v.abs() < 1e-8));
    }
    #[test]
    fn svr_conditional_mean_variance_and_signed_scales() {
        for df in [3, 12, 1500] {
            let mut bath = Svr::new(174., 5., 491, 2., df);
            let k = 0.018;
            let c = (-2f64 / 5.).exp();
            let sigma2 = 0.5 * KB * 174. * (1. - c);
            let expected = c * k + df as f64 * sigma2;
            let variance = 2. * sigma2 * (df as f64 * sigma2 + 2. * c * k);
            let (mut sum, mut var, mut negatives) = (0., 0., 0);
            let n = 100_000;
            for s in 1..=n {
                let scale = bath.after(k, s);
                let next = k * scale * scale;
                assert_eq!(scale, bath.after(k, s));
                sum += next;
                var += (next - expected).powi(2);
                negatives += usize::from(scale < 0.);
            }
            assert!((sum / n as f64 - expected).abs() < 5. * (variance / n as f64).sqrt());
            assert!((var / n as f64 / variance - 1.).abs() < 0.025);
            assert!(negatives > 10);
        }
    }
}
