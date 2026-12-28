//! Boundary costs. A fresh completed state before each observation prevents
//! cache hits. Measure the same physical trajectory and candidate stream.
use rusty_md::spatial::{AtomProperty, Comparison, Group, Insertion, Region, Selection};
use rusty_md::{Backend, Cell, Potential, Settings, Simulation, System};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn main() -> rusty_md::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [backend, workers, n, samples, shape] = &args[..] else {
        panic!("portable|avx512 WORKERS ATOMS SAMPLES (compact|tilted)[-images]")
    };
    let backend = match backend.as_str() {
        "portable" => Backend::Portable,
        "avx512" => Backend::Avx512,
        _ => panic!("expected portable or avx512"),
    };
    let n: usize = n.parse().unwrap();
    let samples: usize = samples.parse().unwrap();
    let side = (n as f64).cbrt().ceil() as usize;
    let length = side as f64 * 12.;
    let images = shape.strip_suffix("-images");
    let cell = match images.unwrap_or(shape) {
        "compact" => Cell::orthorhombic([length; 3])?,
        "tilted" => Cell::new([
            [length, 0., 0.],
            [0.2 * length, length, 0.],
            [-0.1 * length, 0.15 * length, -length],
        ])?,
        _ => panic!("expected compact or tilted"),
    };
    let points = (0..n)
        .map(|i| {
            let point = [i % side, (i / side) % side, i / (side * side)]
                .map(|x| (x as f64 - 0.5 * side as f64) * 2.5);
            if images.is_some() {
                let image = cell.vectors()[i % 3];
                std::array::from_fn(|k| point[k] + image[k] * ((i % 5) as f64 - 2.))
            } else {
                point
            }
        })
        .collect();
    let mut system = System::new(
        cell,
        (0..n).map(|i| if i % 7 == 0 { "Ne" } else { "Ar" }),
        points,
    )?;
    system.thermalize(25., 57)?;
    let mut md = Simulation::new(
        system,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 0.1,
        },
        Settings {
            backend,
            workers: workers.parse().unwrap(),
            dt: 0.1,
            ..Settings::default()
        },
    )?;
    let ar = Group::dynamic(Selection::Element("Ar".into()));
    let ne = Group::dynamic(Selection::Element("Ne".into()));
    let inside = |r: Region| Group::dynamic(Selection::Inside(r.into()));
    let r = side as f64;
    let sphere = Region::sphere([0.; 3], r)?;
    let cap = sphere
        .clone()
        .intersect(Region::plane([0.; 3], [1., 1., 0.])?);
    let channels = [
        ("sphere", inside(sphere.clone())),
        ("periodic", inside(cap.clone().periodic()?)),
        ("boolean", inside(cap)),
        (
            "properties",
            Group::dynamic(Selection::And(
                Group::dynamic(Selection::Property(
                    AtomProperty::Speed,
                    Comparison::Gt,
                    0.001,
                )),
                Group::dynamic(Selection::Property(
                    AtomProperty::Position(0),
                    Comparison::Lt,
                    0.5,
                )),
            )),
        ),
        (
            "within",
            Group::dynamic(Selection::Within(2.55, ne.clone())),
        ),
    ];
    let mut insert = Insertion::new("Ne", sphere, 130)?;
    insert.avoid = vec![(ar.clone(), 0.9), (ne, 1.1)];
    insert.temperature = Some(25.);
    let prism = inside(Region::prism(
        [-r; 3],
        [
            [2. * r, 0.2 * r, -0.1 * r],
            [-0.3 * r, 1.7 * r, 0.2 * r],
            [0.2 * r, -0.1 * r, 2. * r],
        ],
    )?);
    let mut timings = [Duration::ZERO; 10];
    let mut checksum = [0.; 10];
    let names = [
        "timer",
        "sphere",
        "periodic",
        "boolean",
        "properties",
        "within",
        "moments",
        "kinetic",
        "edit_pair",
        "prism",
    ];
    let mut tries = 0;
    for i in 0..samples + 3 {
        md.advance(1)?;
        let mut observe = |slot: usize, start: Instant, v: f64| {
            let time = start.elapsed();
            if i >= 3 {
                timings[slot] += time;
                checksum[slot] += v;
            }
        };
        let state = md.spatial()?;
        observe(0, Instant::now(), black_box(0.));
        for (index, (_, group)) in channels.iter().enumerate() {
            observe(
                index + 1,
                Instant::now(),
                black_box(group.count(state)?) as f64,
            );
        }
        observe(6, Instant::now(), black_box(ar.moments(state)?).radius);
        observe(7, Instant::now(), black_box(ar.kinetic(state)?));
        observe(9, Instant::now(), black_box(prism.count(state)?) as f64);
        let start = Instant::now();
        let event = md.insert_in(&insert, i as u64)?;
        md.delete(event.id)?;
        observe(8, start, black_box(event.closest[0].unwrap()));
        tries += event.attempts;
    }
    for (i, name) in names.into_iter().enumerate() {
        println!(
            "{name} {:.8} {:.15e} {tries}",
            timings[i].as_secs_f64() * 1e6 / samples as f64,
            checksum[i]
        );
    }
    Ok(())
}
