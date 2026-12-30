//! Reverse all momenta without rebuilding a Simulation. Running the real
//! integration loop twice also exercises cached forces and list history.
use super::*;

fn system(case: &str) -> (System, Potential, f64) {
    match case {
        "lj" => (
            System::read_xyz(crate::corpus::data("models/orthorhombic/Ar_108.xyz")).unwrap(),
            Potential::LennardJones {
                epsilon: 0.01032,
                sigma: 3.405,
                cutoff: 8.5,
            },
            35.,
        ),
        "morse" => (
            System::read_xyz(crate::corpus::data("models/triclinic/Ar_108.xyz")).unwrap(),
            Potential::Morse {
                depth: 0.0108,
                alpha: 1.55,
                equilibrium: 3.8,
                cutoff: 8.5,
            },
            35.,
        ),
        _ => (
            System::read_xyz(crate::corpus::xyz(case)).unwrap(),
            crate::Nep4::read(crate::corpus::model(case))
                .unwrap()
                .into(),
            if case == "FeC_set_5" { 1300. } else { 300. },
        ),
    }
}

fn reverse(md: &mut Simulation) -> [[f64; 4]; 2] {
    #[cfg(feature = "cuda")]
    if let Some(g) = md.gpu_mut() {
        return g.reverse_momenta().unwrap();
    }
    for v in &mut md.host_mut().state.system.velocities {
        *v = v.map(|x| -x);
    }
    md.host_mut().program.get_mut().reverse_chain()
}

fn round_trip(md: &mut Simulation, steps: u64) -> [f64; 6] {
    let mut history = Vec::new();
    for _ in 0..steps {
        history.push((
            md.system().positions.clone(),
            md.system().velocities.clone(),
            md.forces().to_vec(),
            md.sample().unwrap(),
        ));
        md.advance(1).unwrap();
    }
    reverse(md);
    let mut peak = [0.0_f64; 6];
    let mut check = |i: usize, delta: f64| {
        assert!(delta.is_finite());
        peak[i] = peak[i].max(delta.abs());
    };
    for (p, v, f, frame) in history.iter().rev() {
        md.advance(1).unwrap();
        for i in 0..p.len() {
            for a in 0..3 {
                check(0, md.system().positions[i][a] - p[i][a]);
                check(1, md.system().velocities[i][a] + v[i][a]);
                check(2, md.forces()[i][a] - f[i][a]);
            }
        }
        let current = md.sample().unwrap();
        check(
            3,
            current.total_energy().unwrap() - frame.total_energy().unwrap(),
        );
        check(4, current.bath_energy.unwrap() - frame.bath_energy.unwrap());
    }
    // Both the chain coordinates and their scaled rates started at zero.
    for x in reverse(md).into_iter().flatten() {
        check(5, x);
    }
    assert_eq!(md.statistics().force_evaluations, 2 * steps + 1);
    peak
}

#[test]
fn reverse_interacting_chain() {
    let sweep = std::env::var_os("RMD_REVERSAL_SWEEP").is_some();
    let mut rebuilt = 0;
    for case in ["morse", "FeC_set_5", "lj", "C", "YC"] {
        let (system, potential, temperature) = system(case);
        for backend in crate::test_hardware::backends() {
            for &workers in crate::test_hardware::worker_counts(backend, &[1, 8]) {
                for tau in [10., 100.] {
                    for refine in [1, 2, 4] {
                        if !sweep && (tau != 10. || refine != 1) {
                            continue;
                        }
                        let dt = 1. / refine as f64;
                        let spec = SimulationSpec {
                            system: system.clone(),
                            potential: potential.clone(),
                            dt,
                            skin: 0.1,
                            ensemble: Ensemble::NoseHoover { temperature, tau },
                        };
                        let mut md = spec
                            .start_with(
                                backend,
                                workers,
                                Sampling::Full(1),
                                Initialization {
                                    repeats: None,
                                    thermal: Some((temperature * 0.25, 4815)),
                                },
                            )
                            .unwrap();
                        let peak = round_trip(&mut md, 20 * refine);
                        let builds = md.statistics().neighbor_builds;
                        rebuilt += usize::from(builds > 1);
                        eprintln!(
                            "reverse {case} {tau} {dt} {backend:?} {workers} {builds} {peak:?}"
                        );
                        for (v, limit) in peak.into_iter().zip([1e-8, 1e-9, 1e-7, 1e-7, 1e-8, 1e-8])
                        {
                            assert!(
                                v < limit,
                                "{case} {backend:?} {workers} {dt} {tau} {v} ≥ {limit}"
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(rebuilt > 0);
}
