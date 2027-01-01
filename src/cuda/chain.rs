//! The same palindromic split as Chain::half_step. Lane 0 owns links 1
//! and 2, lane 1 owns links 3 and 4. Each even flow needs link 3 in lane
//! 0 and each odd flow needs link 2 in lane 1.
use super::{Chain, SPLIT};
use cuda_device::warp;

const BOTH: u32 = 3;

// Keep the large-argument paths out of the five copies of the split.
#[inline(never)]
fn wide(x: f64, exp: bool) -> f64 {
    if exp { x.exp() } else { x.exp_m1() / x }
}

// Both lanes evaluate the same polynomial tree. Lane zero needs
// damping_exp during even flows. All other updates use phi.
#[inline(always)]
fn factor(x: f64, exp: bool) -> f64 {
    const H: f64 = 1. / 32.;
    const EXP: [f64; 8] = crate::math::coefficients(H, [1.; 4]);
    let [c0, c1, c2, c3, c4, c5, c6, c7, c8] = if exp {
        let [a, b, c, d, e, f, g, h] = EXP;
        [a, b, c, d, e, f, g, h, 0.]
    } else {
        [
            1.,
            0.5,
            1. / 6.,
            1. / 24.,
            1. / 120.,
            1. / 720.,
            1. / 5040.,
            1. / 40320.,
            1. / 362880.,
        ]
    };
    let bound = if exp { H } else { 1. / 16. };
    // Magnitudes are ordered by their bits. Keep this comparison off
    // the FP64 pipeline on the serial path through every chain stage.
    if x.abs().to_bits() > bound.to_bits() {
        return wide(x, exp);
    }
    let y = x * x;
    let p = y.mul_add(x.mul_add(c4, c3), x.mul_add(c2, c1));
    let q = y.mul_add(x.mul_add(c8, c7), x.mul_add(c6, c5));
    x.mul_add((y * y).mul_add(q, p), c0)
}

impl Chain {
    /// Called by exactly lanes 0 and 1. Only lane 0 publishes the chain
    /// and the product of velocity scales. All operations are FP64.
    /// The second result is this lane's final even-flow factor. Only a
    /// directly adjacent half-step can reuse it as its first factor.
    #[inline(always)]
    pub(crate) fn paired_step(&mut self, kinetic: f64, previous: Option<f64>) -> (f64, f64) {
        let head = warp::lane_id() == 0;
        let h = self.half_dt;
        let mut scale = 1.;
        let mut ratio = 2. * kinetic / (self.g * self.kt);
        let mut odd = if head { self.z[0] } else { self.z[2] };
        let mut even = if head { self.z[1] } else { self.z[3] };
        let mut xo = if head { self.eta[0] } else { self.eta[2] };
        let mut xe = if head { self.eta[1] } else { self.eta[3] };
        let tail = |x| warp::shuffle_f64_sync(BOTH, x, 1);

        let propagate_even = |even: f64, odd: f64, dt: f64, prior: Option<f64>| {
            let z3 = tail(odd);
            let value = prior.unwrap_or_else(|| factor(-dt * odd, head));
            let force = if head {
                (self.g * odd).mul_add(odd, -1.)
            } else {
                odd.mul_add(odd, -1.)
            };
            let phi = tail(value);
            let rate = if head {
                (dt * (-z3).mul_add(even, force)).mul_add(phi, even)
            } else {
                dt.mul_add(force, even)
            };
            (rate, value)
        };

        // A dynamic array iterator puts the split coefficients in
        // thread-local memory. Keep the cycle count and the combined
        // even interval between consecutive cycles unchanged.
        macro_rules! stage {
            ($pair:expr, $carry:expr, $prior:expr) => {{
                let (a, b) = $pair;
                let dt = (a + $carry) * h;
                let (rate, s) = propagate_even(even, odd, dt, $prior);
                even = rate;
                xo = dt.mul_add(odd, xo);
                scale *= s;
                ratio *= s * s;
                let z2 = warp::shuffle_f64_sync(BOTH, even, 0);
                let force = if head {
                    ratio - 1.
                } else {
                    z2.mul_add(z2, -1.)
                };
                let dt = b * h;
                let phi = factor(-dt * even, false);
                odd = (dt * (-even).mul_add(odd, force)).mul_add(phi, odd);
                xe = dt.mul_add(even, xe);
            }};
        }
        let [first, second, third, fourth, fifth] = SPLIT;
        // The last and first even intervals both have length first.0 * h.
        // Neither changes the odd rates. The even rates, coordinates and
        // velocity scale still advance separately in the original order.
        stage!(first, 0., previous);
        let mut cycle = 1;
        loop {
            stage!(second, 0., None);
            stage!(third, 0., None);
            stage!(fourth, 0., None);
            stage!(fifth, 0., None);
            if cycle >= self.cycles {
                break;
            }
            stage!(first, first.0, None);
            cycle += 1;
        }
        let dt = first.0 * h;
        let (rate, s) = propagate_even(even, odd, dt, None);
        xo = dt.mul_add(odd, xo);
        self.z = [odd, rate, tail(odd), tail(rate)];
        self.eta = [xo, xe, tail(xo), tail(xe)];
        (scale * s, s)
    }
}

#[test]
fn paired_factors_match_the_scalar_flows() {
    for bound in [-1. / 16., -1. / 32., 0_f64, 1. / 32., 1. / 16.] {
        for x in [bound.next_down(), bound, bound.next_up()] {
            assert_eq!(factor(x, false), Chain::phi::<true>(x));
            assert_eq!(factor(x, true), super::damping_exp::<true>(x));
        }
    }
}
