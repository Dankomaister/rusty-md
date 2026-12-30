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
    /// One Maxwell event per stable identity. Automatically assigned
    /// IDs are 1..=N, with N bounded by the packed simulation index.
    /// Seek six draws per ID to preserve the original sequential stream.
    /// Outside that range, use a distinct nonzero event per signed ID,
    /// avoiding aliases from multiplying a full-width ID by six.
    pub(crate) fn initial(seed: u64, id: i64) -> Self {
        let key = (id as u64).wrapping_sub(1);
        if key >= i32::MAX as u64 {
            return Self::new(seed, key);
        }
        let start = Self::new(seed, 0).0;
        Self(start.wrapping_add(key.wrapping_mul(6_u64.wrapping_mul(0x9e37_79b9_7f4a_7c15))))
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

#[test]
fn default_maxwell_stream_preserves_each_draw() {
    for seed in [0, 4815, u64::MAX] {
        let mut serial = Stream::new(seed, 0);
        for id in 1..=2049 {
            let mut selected = Stream::initial(seed, id);
            for _ in 0..6 {
                assert_eq!(serial.uniform(), selected.uniform());
            }
        }
    }
}
