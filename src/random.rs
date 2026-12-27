//! A local SplitMix64 stream. Each SVR update starts a new stream keyed
//! by (seed, absolute step), so rejection sampling cannot shift later draws.
pub(crate) struct Stream(u64);

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
impl Stream {
    pub fn new(seed: u64, step: u64) -> Self {
        Self(mix(seed ^ mix(step)))
    }
    pub(crate) fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        // Midpoints of 2^52 equal intervals in (0, 1).
        ((mix(self.0) >> 12) as f64 + 0.5) * (1.0 / (1u64 << 52) as f64)
    }
    pub fn normal(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

impl Stream {
    /// Marsaglia and Tsang's rejection sampler for Gamma(df/2, 2).
    /// Here df = 3N-1 >= 2, so the shape is always at least one.
    pub fn chi_squared(&mut self, df: usize) -> f64 {
        let d = 0.5 * df as f64 - 1. / 3.;
        let c = (9. * d).sqrt().recip();
        loop {
            let z = self.normal();
            let x = 1. + c * z;
            if x <= 0. {
                continue;
            }
            let v = x * x * x;
            let u = self.uniform();
            if u < 1. - 0.0331 * z.powi(4) || u.ln() < 0.5 * z * z + d * (1. - v + v.ln()) {
                return 2. * d * v;
            }
        }
    }
}
