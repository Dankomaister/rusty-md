//! Time boundary operations and resident group feedback in a skew cell.
//! Select observes a new step each time. Draw and insert keep the original
//! positions fixed. Insert includes the matching deletion and both force
//! evaluations. Each proposal uses an independent event key.
mod bench_backend;
use rusty_md::{
    Cell, Ensemble, Initialization, Potential, Sampling, SimulationSpec, System,
    spatial::{Geometry, Group, Insertion, Region, Selection},
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

fn main() -> rusty_md::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [hardware, workers, shape, count, action, reps] = &args[..] else {
        panic!(
            "portable|avx512|cuda[:ID,...] WORKERS SHAPE ATOMS feedback|select|draw|insert SAMPLES"
        );
    };
    let backend = bench_backend::parse(hardware);
    let workers = workers.parse().unwrap();
    let n: usize = count.parse().unwrap();
    let m: usize = reps.parse().unwrap();
    assert!(m > 0 && n >= 2);
    let size = (n as f64).cbrt().ceil() as usize;
    let a = size as f64 * 2.5;
    let origin = [0.35 * a, 0.42 * a, 0.58 * a];
    let lattice = Cell::new([[a, 0., 0.], [0.2 * a, a, 0.], [-0.1 * a, 0.05 * a, a]])?;
    let points = (0..n)
        .map(|i| {
            lattice.cartesian(
                [i % size, (i / size) % size, i / size / size]
                    .map(|x| (x as f64 + 0.125) / size as f64),
            )
        })
        .collect();
    let system = System::new(lattice, (0..n).map(|_| "Ar"), points)?;
    let mut spec = SimulationSpec::new(
        system,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 0.2,
        },
    );
    spec.skin = 0.3;
    spec.dt = 0.5;
    spec.ensemble = Ensemble::NoseHoover {
        temperature: 35.,
        tau: 50.,
    };
    let mut md = spec.start_with(
        backend,
        workers,
        Sampling::None,
        Initialization {
            thermal: Some((35., 152)),
            repeats: None,
        },
    )?;
    let sphere = Region::sphere(origin, 0.35 * a)?;
    let slab = Region::block([a * 0.25; 3], [a * 0.81; 3])?;
    let r = match shape.as_str() {
        "sphere" => sphere,
        "periodic" => Region::sphere([1.25 * a, -2.61 * a, 0.1 * a], 0.32 * a)?.periodic()?,
        "block" => slab,
        "combined" => slab
            .union(sphere)
            .difference(Region::sphere(origin, 0.1 * a)?)
            .periodic()?,
        "clipped" => sphere.intersect(Region::plane(origin, [1., 0.2, -0.4])?),
        "cylinder" => Region::cylinder(origin, [0.71 * a, 0.62 * a, 0.38 * a], 0.15 * a)?,
        "cone" => Region::cone(origin, [0.60 * a, 0.67 * a, 0.73 * a], 0.18 * a, 0.03 * a)?,
        "ellipsoid" => Region::ellipsoid(origin, [0.25 * a, 0.48 * a, 0.15 * a])?.periodic()?,
        "prism" => Region::prism(
            [0.2 * a; 3],
            [
                [0.6 * a, 0., 0.],
                [0., 0.4 * a, -0.02 * a],
                [0.1 * a, 0., 0.7 * a],
            ],
        )?,
        _ => panic!("shape"),
    };
    let g: Geometry = r.clone().into();
    let group = Group::dynamic(Selection::Inside(g.clone()));
    let mut insert = Insertion::new("Ne", r, 715)?;
    insert.avoid = vec![(Group::dynamic(Selection::Element("Ar".into())), 1.28)];
    insert.temperature = Some(34.);
    let mut time = Duration::ZERO;
    let mut sum = 0.;
    let mut attempts = 0;
    let mut feed = 0.;
    let warmup = if action == "feedback" { 100 } else { 12 };
    if action == "feedback" {
        md.set_temperature_expression("35 + 0.001 * near.count", &[("near", group)])?;
        md.advance(warmup as u64)?;
        let start = Instant::now();
        md.advance(m as u64)?;
        time = start.elapsed();
        sum = md.kinetic_energy()?;
        feed = md.settings().ensemble.temperature().unwrap();
    } else {
        for event in 0..m + warmup {
            if action == "select" {
                md.advance(1)?;
            }
            let start = Instant::now();
            let x = match action.as_str() {
                "draw" => {
                    let p = md.sample_region(&g, 141, event as u64, 1000)?;
                    p[0] + p[1] - p[2]
                }
                "select" => group.count(md.spatial()?)? as f64,
                "insert" => {
                    let out = md.insert_in(&insert, event as u64)?;
                    md.delete(out.id)?;
                    attempts += out.attempts;
                    out.closest[0].unwrap()
                }
                _ => panic!("action"),
            };
            let dt = start.elapsed();
            if event >= warmup {
                time += dt;
                sum += black_box(x);
            }
        }
    }
    let per = time.as_secs_f64() * 1e6 / m as f64;
    let stats = md.statistics();
    if action == "insert" {
        assert_eq!(stats.particle_edits, 2 * (m + warmup) as u64);
    }
    let active = stats.active_workers;
    println!(
        "backend,workers,active,shape,atoms,operation,samples,warmup,us_call,checksum,attempts_including_warmup,target_k"
    );
    println!(
        "\"{backend:?}\",{workers},{active},{shape},{n},{action},{m},{warmup},{per:.9},{sum:.15e},{attempts},{feed:.15e}"
    );
    Ok(())
}
