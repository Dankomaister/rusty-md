//! Kept in its own test binary so unrelated tests cannot pollute the count.
//! Include allocations in worker threads and the synchronous caller.
mod common;
use rusty_md::{Backend, Cell, Nep4, Potential, Sampling, Settings, Simulation, System};
use std::alloc::{GlobalAlloc, Layout, System as Allocator};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

struct Counting;
#[global_allocator]
static ALLOCATOR: Counting = Counting;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every allocation, reallocation and free is forwarded to the same
// system allocator with unmodified arguments. Counting uses no allocation.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, SeqCst);
        // SAFETY: the caller provided a valid non-zero allocation layout.
        unsafe { Allocator.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the pointer and layout match the allocation above.
        unsafe { Allocator.dealloc(ptr, layout) }
    }
}

#[test]
fn no_allocations_between_rebuilds() {
    compile_replicas();
    spatial_feedback();
    post_edit_steps();
    idle_helpers();
    let [lj, morse] = common::laws();
    let nep = Potential::from(Nep4::read(common::model("FeC_set_4")).unwrap());
    let mut metal = System::read_xyz(common::xyz("FeC_set_4")).unwrap();
    metal.thermalize(80., 11).unwrap();
    let zbl = Potential::from(Nep4::read(common::model("YC")).unwrap());
    let mut crystal = System::read_xyz(common::xyz("YC")).unwrap();
    crystal.thermalize(80., 11).unwrap();
    for (s, law) in [
        (common::argon(), lj),
        (common::argon(), morse),
        (metal, nep),
        (crystal, zbl),
    ] {
        for backend in common::backends() {
            for &workers in common::worker_counts(backend, &[1, 3]) {
                for ensemble in common::ensembles() {
                    for (sampling, energy, virial) in [
                        (Sampling::None, 0, 0),
                        (Sampling::Kinetic(3), 0, 0),
                        (Sampling::Energy(3), 3, 0),
                        (Sampling::Full(3), 3, 3),
                    ] {
                        let settings = Settings {
                            workers,
                            ensemble,
                            backend,
                            sampling,
                            dt: 0.1,
                            ..Settings::default()
                        };
                        let mut sim = Simulation::new(s.clone(), law.clone(), settings).unwrap();
                        let before = ALLOCATIONS.load(SeqCst);
                        sim.advance(7).unwrap();
                        for bath in common::ensembles() {
                            sim.set_ensemble(bath).unwrap();
                        }
                        let after = ALLOCATIONS.load(SeqCst);
                        assert_eq!(after, before, "{law:?}, {settings:?}");
                        let stats = sim.statistics();
                        assert_eq!(stats.neighbor_builds, 1);
                        assert_eq!(stats.force_evaluations, 8);
                        assert_eq!(stats.energy_evaluations, energy);
                        assert_eq!(stats.virial_evaluations, virial);
                        let before = ALLOCATIONS.load(SeqCst);
                        sim.set_temperature_ramp(65., 0.16).unwrap();
                        sim.advance(3).unwrap();
                        assert_eq!(ALLOCATIONS.load(SeqCst), before);
                        if matches!(backend, Backend::Cuda(_)) {
                            sim.set_temperature_expression("50 + sin(time)", &[])
                                .unwrap();
                        } else {
                            sim.set_temperature_function(rusty_md::TargetInputs::Kinetic, |f| {
                                50. + f.sample.time.sin()
                            })
                            .unwrap();
                        }
                        let before = ALLOCATIONS.load(SeqCst);
                        sim.advance(3).unwrap();
                        assert_eq!(ALLOCATIONS.load(SeqCst), before);
                    }
                }
            }
        }
    }

    // Large private arrays take the second dispatch. Cover full and
    // half lists, including several disjoint slices with an odd tail.
    let ar = System::read_xyz(common::data("models/triclinic/Ar_500.xyz")).unwrap();
    let (ar, cutoff, pair_workers) = if std::env::var_os("RMD_MANY_WORKERS").is_some() {
        // Make even the portable half list dense enough to use 33 workers.
        (ar.replicate([2, 2, 1]).unwrap(), 17., 33)
    } else {
        (ar, 8.5, 6)
    };
    let lj = Potential::LennardJones {
        epsilon: 0.01032,
        sigma: 3.405,
        cutoff,
    };
    let cluster = System::read_xyz(common::xyz("FeCH")).unwrap();
    let model = Nep4::read(common::model("FeCH")).unwrap();
    for (system, potential, workers) in [(ar, lj, pair_workers), (cluster, model.into(), 6)] {
        for backend in common::backends() {
            let settings = Settings {
                workers: common::workers_for(backend, workers),
                backend,
                dt: 0.1,
                ..Settings::default()
            };
            let mut sim = Simulation::new(system.clone(), potential.clone(), settings).unwrap();
            assert_eq!(sim.statistics().active_workers, active(backend, workers));
            let before = ALLOCATIONS.load(SeqCst);
            sim.advance(3).unwrap();
            assert_eq!(ALLOCATIONS.load(SeqCst), before);
            assert_eq!(sim.statistics().neighbor_builds, 1);
        }
    }
    new_contacts();
    sparse_images();
}

// Short, sparse systems can leave every helper idle throughout both
// setup and integration. Include the first step, with no warmup.
fn idle_helpers() {
    let system = System::new(
        Cell::orthorhombic([40.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[0.; 3], [16., 0., 0.]],
    )
    .unwrap();
    for backend in common::backends() {
        let settings = Settings {
            backend,
            workers: common::workers_for(backend, 5),
            ..Settings::default()
        };
        for _ in 0..4 {
            let mut sim =
                Simulation::new(system.clone(), common::laws()[0].clone(), settings).unwrap();
            assert_eq!(sim.statistics().active_workers, active(backend, 1));
            let before = ALLOCATIONS.load(SeqCst);
            sim.advance(64).unwrap();
            assert_eq!(ALLOCATIONS.load(SeqCst), before, "{settings:?}");
            assert_eq!(sim.statistics().neighbor_builds, 1);
        }
    }
}

// Keep a single test in this executable so no unrelated thread can
// allocate during the measurement. At setup no exact displacements
// are needed. Moving by exactly half the skin brings every dimer into
// the recovery path on a reuse step, even with remote periodic owners.
fn new_contacts() {
    const PAIRS: usize = 16;
    let cell = Cell::new([[24., 0., 0.], [1.5, 256., 0.], [2., 4., 24.]]).unwrap();
    let remote = 24. * (1_u64 << 34) as f64;
    let start = 0.125_f64.next_up();
    let positions = (0..PAIRS)
        .flat_map(|i| {
            let y = (i * 16) as f64;
            [[remote, y, 0.], [start, y, 0.]]
        })
        .collect();
    let mut system = System::new(cell, ["C"; 2 * PAIRS], positions).unwrap();
    // Suppress drift from the initial force, while still evaluating it.
    system.masses.fill(1e80);
    for v in system.velocities.iter_mut().skip(1).step_by(2) {
        v[0] = -0.125;
    }
    for potential in [
        Potential::LennardJones {
            epsilon: 1.,
            sigma: 1e-17,
            cutoff: 4.,
        },
        common::laws()[1].clone(),
        Nep4::read(common::model("C")).unwrap().into(),
        Nep4::read(common::model("YC")).unwrap().into(),
    ] {
        for backend in common::backends() {
            let settings = Settings {
                backend,
                workers: common::workers_for(backend, 3),
                dt: 1.,
                skin: 0.25,
                ..Settings::default()
            };
            let mut sim = Simulation::new(system.clone(), potential.clone(), settings).unwrap();
            let before = ALLOCATIONS.load(SeqCst);
            sim.advance(1).unwrap();
            assert_eq!(ALLOCATIONS.load(SeqCst), before);
            assert_eq!(sim.statistics().neighbor_builds, 1);
            for p in sim.system().positions.iter().skip(1).step_by(2) {
                assert_eq!(p[0], start - 0.125);
            }
            assert!(sim.forces().iter().all(|f| f[0].is_finite() && f[0] != 0.));
        }
    }
}

// Sparse packed positions and species batches must remain reusable,
// including assignments with no work and dimers spanning periodic faces.
fn sparse_images() {
    const N: usize = 160;
    let cell = Cell::new([[32., 0., 0.], [4., 160., 0.], [-3., 2., 256.]]).unwrap();
    let [lj, morse] = common::laws();
    let models = [
        lj,
        morse,
        Nep4::read(common::model("C")).unwrap().into(),
        Nep4::read(common::model("YC")).unwrap().into(),
    ];
    // Also cover many equal short environments with an incomplete
    // final batch and image owners spanning worker assignments.
    for dimers in [0, 4, 23] {
        let mut p: Vec<_> = (0..N)
            .map(|i| [16., 8. + 16. * (i % 10) as f64, 8. + 16. * (i / 10) as f64])
            .collect();
        for k in 0..dimers {
            let i = 4 + 3 * k;
            let [_, y, z] = p[i];
            p[i] = [0.5, y, z];
            p[N - 1 - k] = [29.25, y, z];
        }
        let mut system = System::new(cell, ["C"; N], p).unwrap();
        system.masses.fill(1e8);
        system.velocities[N - 1][0] = 0.003;
        for law in &models {
            for backend in common::backends() {
                for &workers in common::worker_counts(backend, &[1, 4]) {
                    let settings = Settings {
                        backend,
                        workers,
                        ..Settings::default()
                    };
                    let mut sim = Simulation::new(system.clone(), law.clone(), settings).unwrap();
                    let before = ALLOCATIONS.load(SeqCst);
                    sim.advance(64).unwrap();
                    assert_eq!(ALLOCATIONS.load(SeqCst), before);
                    let stats = sim.statistics();
                    assert_eq!(stats.neighbor_builds, 1);
                    assert_eq!(stats.force_evaluations, 65);
                    assert!([dimers, 2 * dimers].contains(&stats.buffered_entries));
                }
            }
        }
    }
}

fn post_edit_steps() {
    use rusty_md::Atom;
    for backend in common::backends() {
        for law in [
            common::laws()[0].clone(),
            Nep4::read(common::model("FeCH")).unwrap().into(),
        ] {
            let system =
                System::new(Cell::orthorhombic([32.; 3]).unwrap(), ["C"], vec![[0.; 3]]).unwrap();
            let mut md = Simulation::new(
                system,
                law,
                Settings {
                    workers: common::workers_for(backend, 4),
                    backend,
                    dt: 0.001,
                    ..Settings::default()
                },
            )
            .unwrap();
            for i in 1..=16 {
                let p = [i % 3, i / 3 % 3, i / 9].map(|k| 3.5 * k as f64);
                md.insert(Atom::new(if i % 2 == 0 { "Fe" } else { "C" }, p).unwrap())
                    .unwrap();
            }
            for delete in [None, Some(11), Some(6)] {
                if let Some(id) = delete {
                    md.delete(id).unwrap();
                }
                let builds = md.statistics().neighbor_builds;
                let before = ALLOCATIONS.load(SeqCst);
                md.advance(5).unwrap();
                assert_eq!(ALLOCATIONS.load(SeqCst), before);
                assert_eq!(md.statistics().neighbor_builds, builds);
            }
        }
    }
}

fn spatial_feedback() {
    let source = "
    system argon-fcc.xyz repeat 4 4 4 temperature 35 K seed 4815
    potential lj epsilon 0.01032 eV sigma 3.405 A cutoff 8.5 A
    timestep 0.1 fs
    region a sphere center (0.01 * step) 0 0 A radius 2 A
    region b block lo -3 -3 -3 A hi 3 3 3 A
    region exterior complement a
    region left intersect b exterior
    region right difference b exterior
    region first union left right
    region middle complement first
    region left2 intersect b middle
    region right2 difference b middle
    region second union left2 right2
    region outer complement second
    region left3 intersect b outer
    region right3 difference b outer
    region shell union left3 right3 periodic
    region x0 plane point 0 0 0 A normal 1 0 0
    region y0 plane point 0 0 0 A normal 0 1 0
    region z0 plane point 0 0 0 A normal 0 0 1
    region end plane point (1 + 0.1 * step) 0 0 A normal -1 -1 -1
    region xy intersect x0 y0
    region xyz intersect xy z0
    region simplex intersect xyz end periodic
    group dynamic g (inside shell and element Ar) or speed > 1 A/fs or inside simplex
    group dynamic adjacent within 1.5 A of element Ar
    ensemble nhc temperature (35 + g.count / 100 + adjacent.count / 200) K tau 100 fs
    run 1 step";
    let p = rusty_md::Protocol::compile(source, "examples/feedback.rmd").unwrap();
    for backend in common::backends() {
        let mut md = p
            .execute(backend, common::workers_for(backend, 2), std::io::sink())
            .unwrap()
            .simulation;
        let before = ALLOCATIONS.load(SeqCst);
        md.advance(9).unwrap();
        assert_eq!(ALLOCATIONS.load(SeqCst), before);
        assert_eq!(md.statistics().neighbor_builds, 1);
    }
}

fn active(backend: Backend, workers: usize) -> usize {
    match backend {
        Backend::Cuda(devices) => devices.ordinals().count(),
        _ => workers,
    }
}

fn compile_replicas() {
    // Both source strings have identical lengths. Preflight should
    // reason about ID assignment without allocating one entry per replica.
    let count = |k| {
        let script = format!(
            "system argon-fcc.xyz repeat {k} {k} {k}\n\
             potential lj epsilon 0 eV sigma 1 A cutoff 1 A\n\
             timestep 1 fs\nensemble nve\noutput print mass(25) id(31)\n"
        );
        let before = ALLOCATIONS.load(SeqCst);
        let _protocol = rusty_md::Protocol::compile(&script, "examples/repeat.rmd").unwrap();
        ALLOCATIONS.load(SeqCst) - before
    };
    count(2);
    assert_eq!(count(2), count(8));
}
