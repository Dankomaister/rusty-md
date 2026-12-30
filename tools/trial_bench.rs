//! Evaluate full rejected candidates with a resident condition or an
//! explicit host frame. The candidate adds a species absent at setup.
mod bench_backend;
use rusty_md::{Atom, Cell, Edit, Potential, Sampling, Settings, Simulation, System};
use std::time::Instant;

fn main() -> rusty_md::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [backend, workers, n, samples, policy] = &args[..] else {
        panic!("portable|avx512|cuda[:ID,...] WORKERS ATOMS SAMPLES callback|predicate")
    };
    let backend = bench_backend::parse(backend);
    let workers = workers.parse().unwrap();
    let n: usize = n.parse().unwrap();
    let samples: usize = samples.parse().unwrap();
    assert!(n > 0 && samples > 0);
    let size = (n as f64).cbrt().ceil() as usize;
    let length = 4.25 * (size.max(5) as f64);
    let cell = Cell::orthorhombic([length; 3])?;
    let points = (0..n)
        .map(|i| [i % size, i / size % size, i / size / size].map(|x| 4.25 * x as f64))
        .collect();
    let system = System::new(cell, (0..n).map(|_| "Ar"), points)?;
    let potential = Potential::LennardJones {
        epsilon: 0.01032,
        sigma: 3.405,
        cutoff: 8.5,
    };
    let mut md = Simulation::new(
        system,
        potential,
        Settings {
            backend,
            workers,
            sampling: Sampling::None,
            ..Settings::default()
        },
    )?;
    let group = md.group_expression("element Kr", &[], &[])?;
    let groups = [("guest", group)];
    let test = "guest.count == 1 and has_virial and potential > 0";
    let mut rule = if policy == "predicate" {
        Some(md.trial_expression(test, &groups)?)
    } else {
        None
    };
    let warmup = 10;
    let before = md.statistics();
    let mut start = Instant::now();
    for i in 0..samples + warmup {
        if i == warmup {
            start = Instant::now();
        }
        let edit = Edit::Insert(Atom::new(
            "Kr",
            [2.125 + 0.001 * (i % 13) as f64, 2.125, 2.125],
        )?);
        let id = match policy.as_str() {
            "callback" => md.trial(edit, |f| {
                let count = f
                    .system
                    .species
                    .iter()
                    .filter(|s| s.as_str() == "Kr")
                    .count();
                count == 1 && f.sample.virial.is_some() && f.sample.potential.unwrap() > 0.
            })?,
            "predicate" => md.trial_if(edit, rule.as_mut().unwrap())?,
            _ => panic!("expected callback or predicate"),
        };
        assert_eq!(id, None);
    }
    let elapsed = start.elapsed().as_secs_f64() * 1e6 / samples as f64;
    assert_eq!(before, md.statistics());
    let name = format!("{backend:?}");
    println!("backend,workers,active,atoms,policy,warmup,samples,us_trial");
    println!(
        "\"{name}\",{workers},{},{n},{policy},{warmup},{samples},{elapsed:.6}",
        before.active_workers
    );
    Ok(())
}
