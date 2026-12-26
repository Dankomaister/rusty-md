//! Exhaustive image oracle using an equivalent orthogonal basis. A short
//! displacement can require a large integer index in the input basis.
use super::*;
use std::collections::BTreeSet;

type Index = [i64; 3];
type Images = BTreeSet<(usize, usize, Index)>;

const SCALE: f64 = (1_u64 << 54) as f64;
const S: f64 = 333_333_339. / (1_u64 << 30) as f64;
const K: f64 = 3. * S;
const B: [[i64; 3]; 3] = [[3, -6, 6], [8, -4, -8], [10, 10, 5]];

fn fixed(x: f64) -> i128 {
    let v = (SCALE * x) as i128;
    assert_eq!(v as f64 / SCALE, x);
    v
}

fn shift(index: Index, axis: usize) -> i128 {
    (0..3)
        .map(|a| fixed(S) * i128::from(index[a] * B[a][axis]))
        .sum()
}

struct Shell<const HALF: bool> {
    variable: bool,
    wide: bool,
}

impl<const H: bool> Range for Shell<H> {
    const HALF: bool = H;
    fn maximum(&self) -> f64 {
        debug_assert!(!(H && self.wide));
        5. * K - 0.5
    }
    fn cutoff(&self, i: usize, j: usize) -> f64 {
        let smaller = self.variable && (i + j) % 3 == 1;
        self.maximum() - f64::from(smaller) * K
    }
    #[cfg(target_arch = "x86_64")]
    fn uniform_avx(&self) -> Option<crate::avx512::Avx512> {
        if self.wide {
            crate::avx512::Avx512::detect()
        } else {
            None
        }
    }
    #[cfg(target_arch = "x86_64")]
    fn grouping_cutoff(&self) -> Option<f64> {
        Some(3. * K)
    }
}

fn enumerate(
    near: &[[i128; 3]],
    offsets: &[Index],
    shear: Index,
    skin: f64,
    variable: bool,
) -> Images {
    let [q, r, sign] = shear;
    let mut images = Images::new();
    for (i, a) in near.iter().enumerate() {
        for (j, b) in near.iter().enumerate() {
            let outer = if variable && (i + j) % 3 == 1 { 4. } else { 5. };
            let limit = fixed(outer * K) - fixed(0.5) + fixed(skin);
            // The orthogonal periods are 3K, 4K and 5K. Beyond ±2
            // on even the shortest axis the separation exceeds 5K.
            for x in -2..=2 {
                for y in -2..=2 {
                    for z in -2..=2 {
                        let n = [x, y, z];
                        if i == j && n == [0; 3] {
                            continue;
                        }
                        let d2: i128 = (0..3).map(|k| (b[k] - a[k] + shift(n, k)).pow(2)).sum();
                        if d2 <= limit * limit {
                            let [u, v, w]: Index =
                                std::array::from_fn(|k| n[k] + offsets[i][k] - offsets[j][k]);
                            // Inverse integer shear, including handedness.
                            let v = v - q * u;
                            assert!(images.insert((i, j, [u, v, sign * (w - r * v)])));
                        }
                    }
                }
            }
        }
    }
    images
}

fn check(list: &Neighbors, expected: &Images, half: bool) {
    let mut found = Images::new();
    for i in 0..list.reference.len() {
        for &edge in &list.edges[list.offsets[i]..list.offsets[i + 1]] {
            let j = (edge & ID_MASK) as usize;
            let owner = list.owners[j];
            let n = sub(list.images[j], list.images[i]).map(|x| x as i64);
            assert!(found.insert((i, owner, n)));
            if half {
                assert!(found.insert((owner, i, n.map(|x| -x))));
            }
        }
    }
    assert_eq!(&found, expected);
}

#[test]
fn exact_image_sets_under_integer_shear() {
    let extended = std::env::var_os("RMD_IMAGE_SWEEP").is_some();
    let mut rng = 43_u64;
    let mut draw = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        (rng >> 16) as i64
    };
    let mut builder = Builder::default();
    let mut team = Team::new(3).unwrap();
    let mut list = Neighbors::default();
    for t in 0..if extended { 120 } else { 3 } {
        let shear = [
            2 + draw() % 5,
            -1 - draw() % 4,
            if t % 2 == 0 { 1 } else { -1 },
        ];
        let [q, r, d] = shear;
        let h = [[1, q, 0], [0, 1, r], [0, 0, d]]
            .map(|row| std::array::from_fn(|k| shift(row, k) as f64 / SCALE));
        let cell = Cell::new(h).unwrap();
        let mut offsets = Vec::new();
        let mut points = Vec::new();
        let mut near = Vec::new();
        for i in 0..9 + t % 9 {
            let span = [2, 1 << 18, 1 << 36][t % 3];
            let n = std::array::from_fn(|_| {
                if i % 4 == 0 {
                    0
                } else {
                    draw() % (2 * span + 1) - span
                }
            });
            let f = std::array::from_fn(|_| 1 + draw() % 127);
            let p = std::array::from_fn(|k| (shift(n, k) + shift(f, k) / 128) as f64 / SCALE);
            // Use stored inputs. Undo the translation in fixed-point
            // and check the remaining position is still inside the box.
            let local: [i128; 3] = std::array::from_fn(|k| fixed(p[k]) - shift(n, k));
            for b in B {
                let v = b.map(|x| fixed(S) * i128::from(x));
                let dot: i128 = (0..3).map(|k| local[k] * v[k]).sum();
                assert!((0..v.map(|x| x * x).into_iter().sum::<i128>()).contains(&dot));
            }
            offsets.push(n);
            points.push(p);
            near.push(local);
        }
        let skin = [0.5_f64.next_down(), 0.5, 0.5_f64.next_up()][(t + t / 3) % 3];
        for (half, variable, wide) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let expected = enumerate(&near, &offsets, shear, skin, variable);
            if half {
                list.rebuild(
                    &mut builder,
                    &mut team,
                    &cell,
                    &points,
                    &Shell::<true> { variable, wide },
                    skin,
                )
                .unwrap();
            } else {
                list.rebuild(
                    &mut builder,
                    &mut team,
                    &cell,
                    &points,
                    &Shell::<false> { variable, wide },
                    skin,
                )
                .unwrap();
            }
            check(&list, &expected, half);
            list.compact(&mut builder);
            check(&list, &expected, half);
        }
    }
}
