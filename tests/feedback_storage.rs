//! Run alone in this binary to include all allocations without test noise.
mod common;
use rusty_md::{Backend, Protocol};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[global_allocator]
static ALLOCATOR: Bytes = Bytes;
struct Bytes;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: bookkeeping uses only atomics. Forward the original arguments to
// the system allocator and count only successful allocations.
unsafe impl GlobalAlloc for Bytes {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller provided a valid allocation layout.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            PEAK.fetch_max(
                LIVE.fetch_add(layout.size(), Relaxed) + layout.size(),
                Relaxed,
            );
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        // SAFETY: same pointer, allocator and layout as on allocation.
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn peak(cpu: Backend, bins: usize, iterations: usize, event: &str) -> usize {
    let source = format!(
        "system xyz argon-fcc.xyz temperature 35 K seed 4815
         potential lj epsilon 0.01032 eV sigma 3.405 A cutoff 8.5 A
         timestep 1 fs
         for i in 0..{iterations} {{
             compute rdf bins {bins} cutoff 7 A as g
             {event}
             ensemble nvt nhc temperature (35 + g[0]) K tau 100 fs
             run 1 step
         }}
         run 1 step"
    );
    let protocol = Protocol::compile(&source, "examples/feedback.rmd").unwrap();
    let base = LIVE.load(Relaxed);
    PEAK.store(base, Relaxed);
    let mut run = protocol.execute(cpu, 1, std::io::sink()).unwrap();
    // The final target may still read its captured result after the engine exits.
    run.simulation.advance(2).unwrap();
    assert_eq!(run.simulation.target_temperature(), Some(35.));
    PEAK.load(Relaxed) - base
}

#[test]
fn feedback_retains_only_live_results() {
    for cpu in common::backends() {
        // Resolve the shared embedded module before measuring trajectory-owned storage.
        if matches!(cpu, Backend::Cuda(_)) {
            peak(cpu, 128, 1, "");
        }
        for (bins, short, long) in [(128, 24, 2000), (65_536, 4, 36)] {
            let a = peak(cpu, bins, short, "");
            let b = peak(cpu, bins, long, "");
            eprintln!("{cpu:?} bins={bins} peak bytes {a} -> {b}");
            assert!(
                b < a + 64 * 1024,
                "unbounded result storage for {bins} bins"
            );
        }
        // A schedule registered in the same scope as a large computation
        // does not capture it unless that action actually uses its result.
        let unrelated = "output print i every 1000 steps";
        assert!(peak(cpu, 65_536, 36, unrelated) < peak(cpu, 65_536, 4, unrelated) + 128 * 1024);
        let source = "system xyz argon-fcc.xyz temperature 35 K seed 4815
            potential lj epsilon 0.01032 eV sigma 3.405 A cutoff 8.5 A
            timestep 1 fs
            for i in 1..=4 {
                compute rdf bins 128 cutoff 7 A as g
                compute value (i + g[0]) as tag
                if i == 2 {
                    output print tag g.samples g[tag] every 2 steps
                    compute value (100 * tag + step) as saved every 2 steps
                    output print saved every 2 steps
                }
                ensemble nvt nhc temperature (35 + tag + g[0]) K tau 100 fs
                run 1 step
            }
            run 1 step";
        let protocol = Protocol::compile(source, "examples/feedback.rmd").unwrap();
        let mut out = vec![];
        let run = protocol.execute(cpu, 1, &mut out).unwrap();
        assert_eq!(out, b"2 1 0\n203\n2 1 0\n205\n");
        assert_eq!(run.simulation.target_temperature(), Some(39.));
    }
}
