//! Binary protocol for the optional arbitrary-precision reference check.
//! This target is built directly by check_exact.py, outside Cargo.
use std::io::{self, Read};

use rusty_md::{Cell, Tensor, Vec3};

// Include the private predicates with their usual submodule paths. The
// standalone oracle exercises only part of the production arithmetic.
#[path = "../src"]
mod predicates {
    #[allow(dead_code)]
    pub(super) mod exact;
}
use predicates::exact;

fn main() -> io::Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--nearest") {
        return nearest();
    }
    let mut input = io::stdin().lock();
    let mut count = [0; 8];
    input.read_exact(&mut count)?;
    let mut hits = 0;
    for trial in 0..u64::from_le_bytes(count) {
        let mut bytes = [0; 32 * 8];
        input.read_exact(&mut bytes)?;
        let words = bytes.as_chunks::<8>().0;
        let x: [f64; 32] = std::array::from_fn(|i| f64::from_le_bytes(words[i]));
        let vectors = x.as_chunks::<3>().0;
        let [a, b, images, u, v, w, ..] = *vectors else {
            unreachable!()
        };
        let (cmp, delta) = exact::distance(a, b, images, &[u, v, w], x[18], x[19]);
        assert_eq!(cmp, x[20].total_cmp(&0.), "sphere {trial} {x:?}");
        assert_eq!(delta, vectors[7], "displacement {trial} {x:?}");
        assert_eq!(
            exact::displacement(a, b, images, &[u, v, w]).map(f64::to_bits),
            vectors[7].map(f64::to_bits),
            "displacement without squared norm {trial} {x:?}"
        );
        assert_eq!(
            exact::exceeds(a, b, x[19]),
            x[24] == 1.,
            "drift {trial} {x:?}"
        );
        let sum = exact::sum(x[..18].iter().copied());
        assert_eq!(sum, x[25], "rounded sum {trial} {x:?}");
        let translated = exact::translated(b, images, &[u, v, w]);
        assert_eq!(translated, x[26..29], "translation {trial} {x:?}");
        if let Some(q) =
            exact::TranslationGrid::new(&[u, v, w]).and_then(|g| g.translate(b, images))
        {
            assert_eq!(q, translated, "batched translation {trial} {x:?}");
            hits += 1;
        }
        for axis in 0..3 {
            let side = exact::face(b, &[u, v, w], axis, -(images[axis] as i64));
            assert_eq!(
                side,
                x[29 + axis].total_cmp(&0.),
                "face {axis} {trial} {x:?}"
            );
        }
    }
    assert_eq!(input.read(&mut count)?, 0);
    println!("{hits} lattice grid translations.");
    Ok(())
}

// Each line of the optional public API check has three basis vectors and
// two Cartesian points. Print one round-trippable displacement per line.
fn nearest() -> io::Result<()> {
    for line in io::stdin().lines() {
        let line = line?;
        let mut words = line.split_whitespace().map(|x| x.parse::<f64>().unwrap());
        let [u, v, w, a, b] =
            std::array::from_fn(|_| std::array::from_fn(|_| words.next().unwrap()));
        assert!(words.next().is_none());
        let cell = Cell::new([u, v, w]).unwrap();
        let [x, y, z] = cell.nearest_displacement(a, b).unwrap();
        println!("{x} {y} {z}");
    }
    Ok(())
}
