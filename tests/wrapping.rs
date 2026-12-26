//! Public wrapping has the same cancellation risk as the internal list.
use rusty_md::{Cell, Vec3};

#[test]
fn coincident_inputs_have_the_same_local_position() {
    let a = 10.1;
    let cell = Cell::orthorhombic([a, 20., 20.]).unwrap();
    let local = 10.8 - a;
    for x in [31., 10.8] {
        assert_eq!(cell.wrap([x, 0., 0.]), [local, 0., 0.]);
        for adjacent in [x.next_down(), x.next_up()] {
            assert_eq!(cell.wrap([adjacent, 0., 0.])[0], local + (adjacent - x));
        }
    }
}

#[test]
fn axis_aligned_wrapping_follows_the_signed_basis() {
    let cell = Cell::new([[-10.1, 0., 0.], [0., 20., 0.], [0., 0., 20.]]).unwrap();
    let local = 10.1 - 10.8;
    for x in [-31., -10.8] {
        assert_eq!(cell.wrap([x, 20., -20.]), [local, 0., 0.]);
    }
    // The representable neighbor on either side belongs to the
    // opposite end of the half-open interval.
    let step = (-10.1_f64).next_up() + 10.1;
    for x in [-10.1, 0., 10.1] {
        assert_eq!(cell.wrap([x - step, 0., 0.])[0], -step);
        assert_eq!(cell.wrap([x, 0., 0.])[0], 0.);
        assert_eq!(cell.wrap([x + step, 0., 0.])[0], -10.1 + step);
    }
}

fn det([x, y, z]: [i128; 3], [a, b, c]: [i128; 3], [u, v, w]: [i128; 3]) -> i128 {
    x * (b * w - c * v) + y * (c * u - a * w) + z * (a * v - b * u)
}

// Integral cell entries and one point on a 2^-56 grid. Cramer's rule
// with Euclidean integer division fixes the half-open fractional cell.
fn reference(h: [[i128; 3]; 3], xyz: Vec3) -> Vec3 {
    const SCALE: i128 = 1i128 << 56;
    let p = xyz.map(|x| {
        let v = (x * SCALE as f64) as i128;
        assert_eq!(v as f64 / SCALE as f64, x);
        v
    });
    let d = det(h[0], h[1], h[2]);
    let images: [i128; 3] = std::array::from_fn(|i| {
        let n = det(p, h[(i + 1) % 3], h[(i + 2) % 3]);
        (n * d.signum()).div_euclid(d.abs() * SCALE)
    });
    std::array::from_fn(|j| {
        let t: i128 = (0..3).map(|i| images[i] * h[i][j]).sum();
        (p[j] - SCALE * t) as f64 / SCALE as f64
    })
}

#[test]
fn tilted_faces_and_adjacent_inputs_in_both_handednesses() {
    both_handednesses([[7, 1, -2], [-1, 8, 2], [2, -5, 9]], 1.);
    if std::env::var_os("RMD_WRAP_SWEEP").is_some() {
        for i in 0..32 {
            let a = 11 + 2 * i;
            let h = [[a, 2, 4], [4, a + 2, 2], [2, 4, a + 4]];
            for exponent in [-300, -56, 0, 56, 300] {
                both_handednesses(h, 2_f64.powi(exponent));
            }
        }
    }
}

fn both_handednesses(mut h: [[i128; 3]; 3], scale: f64) {
    for _ in 0..2 {
        let unit = Cell::new(h.map(|v| v.map(|c| c as f64))).unwrap();
        let cell = Cell::new(h.map(|v| v.map(|c| c as f64 * scale))).unwrap();
        for n in [0_i64, 1, -1, 1 << 33, -(1 << 41)] {
            for axis in 0..3 {
                let mut q = [n as f64, 0.25, 0.75];
                q.rotate_right(axis);
                let p = unit.cartesian(q);
                for k in 0..3 {
                    for t in [p[k].next_down(), p[k], p[k].next_up()] {
                        let mut x = p;
                        x[k] = t;
                        let got = cell.wrap(x.map(|v| v * scale));
                        let want = reference(h, x).map(|v| v * scale);
                        assert_eq!(got, want, "x={x:?}, h={h:?}, scale={scale}");
                    }
                }
            }
        }
        h.swap(0, 1);
    }
}

#[test]
fn even_an_underflowing_volume_contribution_selects_the_face() {
    let tiny = f64::from_bits(1);
    // Fractional a = x - y + tiny*z. The last term rounds to zero.
    let cell = Cell::new([[1., 0., 0.], [1., 1., 0.], [0., tiny, 1.]]).unwrap();
    assert_eq!(cell.wrap([0.25, 0.25, 0.25]), [0.25, 0.25, 0.25]);
    assert_eq!(cell.wrap([0.25, 0.25, -0.25]), [1.25, 0.25, 0.75]);
}
