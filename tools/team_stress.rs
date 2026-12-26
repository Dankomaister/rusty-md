//! Exercise the actual synchronous worker team without libtest's channels.
//! Can be compiled directly with rustc and a thread sanitizer.
#[path = "../src/team.rs"]
mod team;
type Result<T> = std::io::Result<T>;
use std::panic::{AssertUnwindSafe, catch_unwind};

fn main() -> Result<()> {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if info.payload().downcast_ref::<&str>() != Some(&"deliberate worker failure") {
            previous(info);
        }
    }));
    for size in [2, 5, 11] {
        let mut team = team::Team::new(size)?;
        assert_eq!(team.len(), size);
        // Exercise the same weighted row partition used by the search
        // and force phases, with uneven costs and changing participation.
        for count in 1..=size {
            let mut rows = vec![0..0; count];
            team::partition(
                &mut rows,
                257,
                |i| (i * i) as u64,
                |slot, range| *slot = range,
            );
            let mut blocks: Vec<_> = rows.into_iter().map(|r| (r, 0u64)).collect();
            team.run(&mut blocks, |_, (r, v)| {
                *v = r.clone().map(|i| (2 * i + 1) as u64).sum()
            });
            assert_eq!(blocks.iter().map(|(_, v)| v).sum::<u64>(), 257 * 257);
        }
        let mut data = vec![vec![0u64; 257]; size];
        let mut expected = vec![0u64; size];
        for step in 0..10_000 {
            let count = 1 + (step * 37 + 5) % size;
            if step % 1500 == 0 {
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
            let failure = (step % 431 == 0).then_some((step / 431) % count);
            let block = step % 257;
            let result = catch_unwind(AssertUnwindSafe(|| {
                team.run(&mut data[..count], |index, buf| {
                    buf[block] += step as u64 + index as u64;
                    if failure == Some(index) {
                        panic!("deliberate worker failure");
                    }
                });
            }));
            assert_eq!(result.is_err(), failure.is_some());
            for (i, total) in expected.iter_mut().take(count).enumerate() {
                *total += (step + i) as u64;
            }
            if step % 200 == 0 {
                for (v, &sum) in data.iter().zip(&expected) {
                    assert_eq!(v.iter().sum::<u64>(), sum);
                }
            }
        }
        println!("{size} workers passed");
    }
    Ok(())
}
