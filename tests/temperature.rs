mod common;
use common::{argon, backends, close, ensembles, laws};
use rusty_md::{Backend, Cell, Ensemble, KB, Sampling, Settings, Simulation, System, TargetInputs};

fn start(backend: Backend, ensemble: Ensemble, sampling: Sampling) -> Simulation {
    Simulation::new(
        argon(),
        laws()[1].clone(),
        Settings {
            backend,
            workers: common::workers_for(backend, 3),
            dt: 0.3,
            ensemble,
            sampling,
            ..Settings::default()
        },
    )
    .unwrap()
}

// Keep the independent Rust callback on CPUs. CUDA must reject host
// callbacks, then run the equivalent device program within the segment.
fn prescribe(
    md: &mut Simulation,
    inputs: TargetInputs,
    expression: &str,
    function: impl Fn(rusty_md::Frame<'_>) -> f64 + Send + 'static,
) {
    if matches!(md.settings().backend, Backend::Cuda(_)) {
        let error = md.set_temperature_function(inputs, function).unwrap_err();
        assert!(error.to_string().contains("host temperature closure"));
        md.set_temperature_expression(expression, &[]).unwrap();
    } else {
        md.set_temperature_function(inputs, function).unwrap();
    }
}

#[test]
fn constant_temperature_functions_and_ramps_are_transparent() {
    for backend in backends() {
        for &bath in &ensembles()[1..] {
            let build = || start(backend, bath, Sampling::Energy(5));
            let mut plain = build();
            let mut callback = build();
            let mut ramp = build();
            prescribe(&mut callback, TargetInputs::Kinetic, "44", |_| 44.);
            ramp.set_temperature_ramp(44., 15.).unwrap();
            plain.advance(125).unwrap();
            for n in [7, 42, 0, 5, 71] {
                callback.advance(n).unwrap();
                ramp.advance(n).unwrap();
            }
            for result in [ramp, callback] {
                assert_eq!(result.system(), plain.system());
                assert_eq!(result.sample(), plain.sample());
                common::same_work(result.statistics(), plain.statistics());
            }
        }
    }
}

#[test]
fn decimal_ramp_origin_endpoints_and_noninteger_cooling_duration() {
    for backend in backends() {
        for &bath in &ensembles()[1..] {
            let mut md = start(backend, bath, Sampling::Full(1));
            md.advance(23).unwrap();
            md.set_temperature_ramp(344., 0.9).unwrap();
            let mut targets = Vec::new();
            for n in [1, 2, 0, 3] {
                md.run(n, |f| targets.push(f.sample.target_temperature.unwrap()))
                    .unwrap();
            }
            for (actual, expected) in targets.into_iter().zip([44., 144., 244., 344., 344., 344.]) {
                close(actual, expected, 1e-12, 0.);
            }
            assert_eq!(md.target_temperature(), Some(344.));
            md.set_temperature_ramp(44., 0.75).unwrap();
            let mut expected = [344., 224., 104., 44., 44.].into_iter();
            md.run(5, |f| {
                close(
                    f.sample.target_temperature.unwrap(),
                    expected.next().unwrap(),
                    1e-12,
                    0.,
                )
            })
            .unwrap();
            assert_eq!(md.target_temperature(), Some(44.));
            assert_ne!(md.sample().unwrap().temperature, 44.);
            md.set_temperature_ramp(640., 1.).unwrap();
            md.set_ensemble(bath).unwrap();
            md.advance(10).unwrap();
            assert_eq!(md.target_temperature(), Some(44.));
            md.set_ensemble(Ensemble::Nve).unwrap();
            assert_eq!(md.target_temperature(), None);
            assert!(md.set_temperature_ramp(300., 1.).is_err());
        }
    }
}

#[test]
fn current_state_feedback_sees_edits_and_needs_no_duplicate_force_evaluations() {
    use rusty_md::Atom;
    for backend in backends() {
        for &bath in &ensembles()[1..] {
            let mut md = start(backend, bath, Sampling::Full(5));
            let mut reference = start(backend, bath, Sampling::Full(1));
            let function = |f: rusty_md::Frame<'_>| {
                let s = f.sample;
                70. + 0.2 * s.temperature
                    + s.virial.unwrap()[0][0]
                    + s.potential.unwrap()
                    + f.system.ids.len() as f64
                    + f.forces[0][1]
            };
            prescribe(
                &mut md,
                TargetInputs::Full,
                "70 + 0.2 * temperature + virial_xx + potential + atoms + fy(id(0))",
                function,
            );
            for i in 0..50 {
                if i == 7 {
                    for sim in [&mut md, &mut reference] {
                        sim.delete(1).unwrap();
                    }
                }
                if i == 13 {
                    for sim in [&mut md, &mut reference] {
                        sim.insert(Atom::new("Ar", argon().positions[0]).unwrap())
                            .unwrap();
                    }
                }
                let temperature = function(rusty_md::Frame {
                    sample: reference.sample().unwrap(),
                    system: reference.system(),
                    forces: reference.forces(),
                });
                reference
                    .set_ensemble(match bath {
                        Ensemble::NoseHoover { tau, .. } => {
                            Ensemble::NoseHoover { temperature, tau }
                        }
                        Ensemble::Svr { tau, seed, .. } => Ensemble::Svr {
                            temperature,
                            tau,
                            seed,
                        },
                        _ => unreachable!(),
                    })
                    .unwrap();
                reference.advance(1).unwrap();
                md.advance(1).unwrap();
                assert_eq!(md.target_temperature(), Some(temperature));
                assert_eq!(md.system(), reference.system());
                assert_eq!(md.sample().is_some(), (i + 1) % 5 == 0);
                if let Some(sample) = md.sample() {
                    assert_eq!(Some(sample), reference.sample());
                }
            }
            assert_eq!(md.statistics().force_evaluations, 53);
            assert_eq!(md.statistics().virial_evaluations, 53);
        }
    }
}

// Continuous ideal-gas equations in scaled time, evolved with RK4 at
// 16x resolution for each externally prescribed, piecewise constant target.
// The thermostat coordinates and scaled rates persist through every change.
fn integrate_chain(y: &mut [f64; 9], g: f64, target: f64, interval: f64) {
    let h = interval / 16.;
    let derivative = |[t, a, b, c, d, _, _, _, _]: [f64; 9]| {
        [
            -2. * a * t,
            t / target - 1. - a * b,
            g * a * a - 1. - b * c,
            b * b - 1. - c * d,
            c * c - 1.,
            a,
            b,
            c,
            d,
        ]
    };
    for _ in 0..16 {
        let shift = |v: [f64; 9], dt| std::array::from_fn(|i| y[i] + v[i] * dt);
        let a = derivative(*y);
        let b = derivative(shift(a, h / 2.));
        let c = derivative(shift(b, h / 2.));
        let d = derivative(shift(c, h));
        *y = shift(
            std::array::from_fn(|i| a[i] + 2. * b[i] + 2. * c[i] + d[i]),
            h / 6.,
        );
    }
}

#[test]
fn driven_chain_follows_independent_rate_and_coordinate_integration() {
    let mut system = System::new(
        Cell::orthorhombic([60.; 3]).unwrap(),
        ["Ar"; 4],
        vec![[0.; 3], [10.; 3], [20.; 3], [30.; 3]],
    )
    .unwrap();
    system.thermalize(300., 55).unwrap();
    let (dt, tau) = (0.125, 50.);
    let target = |time: f64| 800. - 500. * (time * 0.08).cos();
    for backend in backends() {
        let mut md = Simulation::new(
            system.clone(),
            laws()[0].clone(),
            Settings {
                backend,
                dt,
                ensemble: Ensemble::NoseHoover {
                    temperature: 300.,
                    tau,
                },
                ..Settings::default()
            },
        )
        .unwrap();
        let mut y = [0.; 9];
        y[0] = md.sample().unwrap().temperature;
        prescribe(
            &mut md,
            TargetInputs::Kinetic,
            "800 - 500 * cos(time * 0.08)",
            move |f| target(f.sample.time),
        );
        for n in [1, 257, 99, 443] {
            md.run(n, |f| {
                let s = f.sample;
                let t = target((s.step - 1) as f64 * dt);
                assert_eq!(s.target_temperature, Some(t));
                integrate_chain(&mut y, 12., t, dt / tau);
                let energy = (0..4)
                    .map(|k| (y[k + 5] + 0.5 * y[k + 1] * y[k + 1]) * if k == 0 { 12. } else { 1. })
                    .sum::<f64>()
                    * KB
                    * t;
                close(s.temperature, y[0], 1e-7, 1e-10);
                close(s.bath_energy.unwrap(), energy, 1e-10, 1e-10);
            })
            .unwrap();
        }
    }
}

#[test]
fn invalid_targets_stop_before_mutating_the_invalid_step() {
    for backend in backends() {
        for &bath in &ensembles()[1..] {
            for invalid in [0., -1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
                let mut a = start(backend, bath, Sampling::None);
                assert!(
                    a.set_temperature_function(TargetInputs::Full, |_| 345.)
                        .is_err()
                );
                assert!(a.set_temperature_ramp(invalid, 5.).is_err());
                assert!(a.set_temperature_ramp(50., invalid.min(0.)).is_err());
                assert!(
                    a.set_temperature_expression("345 + virial_xx", &[])
                        .is_err()
                );
                let bad = if invalid.is_nan() {
                    "sqrt(2 - step)".to_owned()
                } else if invalid.is_infinite() {
                    "exp(800 * (step >= 3))".to_owned()
                } else {
                    format!("{invalid:e}")
                };
                prescribe(
                    &mut a,
                    TargetInputs::Kinetic,
                    &format!("44 * (step < 3) + (step >= 3) * ({bad})"),
                    move |f| {
                        if f.sample.step < 3 { 44. } else { invalid }
                    },
                );
                let mut b = start(backend, bath, Sampling::None);
                b.advance(3).unwrap();
                let error = a.advance(8).unwrap_err().to_string();
                assert!(error.contains("step 3"), "{error}");
                assert_eq!(a.step(), 3);
                assert_eq!(a.system(), b.system());
                assert_eq!(a.forces(), b.forces());
                common::same_work(a.statistics(), b.statistics());
            }
        }
    }
}

#[test]
fn cuda_temperature_program_preserves_operands_and_guards_across_warp_loads() -> rusty_md::Result<()>
{
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    // The sums on either side of the guard each exceed a warp. A failed
    // instruction in the middle must stop the step before the next kick.
    let part = ["step"; 37].join(" + ");
    let long = format!("43 + ({part}) + (step < 3 || sqrt(2 - step)) + ({part})");
    for bath in &ensembles()[1..] {
        let mut actual = start(backend, *bath, Sampling::Full(1));
        let mut expected = start(backend, *bath, Sampling::Full(1));
        actual.set_temperature_expression(&long, &[])?;
        expected.set_temperature_expression("44 + 74 * step", &[])?;
        actual.advance(2)?;
        expected.advance(2)?;
        assert_eq!(actual.try_sample()?, expected.try_sample()?);
        expected.advance(1)?;
        let error = actual.advance(8).unwrap_err().to_string();
        assert!(error.contains("step 3"), "{error}");
        assert_eq!(actual.step(), 3);
        assert_eq!(actual.try_system()?, expected.try_system()?);
        assert!(actual.try_sample()?.is_none());
        assert_eq!(actual.forces(), expected.forces());
    }
    Ok(())
}

fn protocol_gas() -> rusty_md::SimulationSpec {
    let mut system = System::new(
        Cell::orthorhombic([60.; 3]).unwrap(),
        ["Ar"; 4],
        vec![[0.; 3], [10.; 3], [20.; 3], [30.; 3]],
    )
    .unwrap();
    system.thermalize(300., 529).unwrap();
    // Isolate thermostat phase and step-indexed noise from pair contacts.
    let mut law = laws()[1].clone();
    if let rusty_md::Potential::Morse { depth, .. } = &mut law {
        *depth = 0.;
    }
    rusty_md::SimulationSpec::new(system, law)
}

fn methods() -> [(&'static str, Ensemble); 2] {
    [
        (
            "nhc",
            Ensemble::NoseHoover {
                temperature: 1300.,
                tau: 100.,
            },
        ),
        (
            "svr seed 717",
            Ensemble::Svr {
                temperature: 1300.,
                tau: 100.,
                seed: 717,
            },
        ),
    ]
}

#[test]
fn absolute_sinusoid_phase_in_both_baths_and_splits_with_different_outputs() {
    use rusty_md::Protocol;
    for (name, ensemble) in methods() {
        let source = format!(
            r#"
let dynamic target = 1300 + 100 * sin(2 * pi * time / 10000)
ensemble nvt {name} temperature target K tau 100 fs
run 1 step
output print step target_temperature
output print step target_temperature every 2500 steps
run 2500 steps
run 27 steps
run 0 steps
run 7473 steps
"#
        );
        let spec = protocol_gas();
        let plain = Protocol::from_spec(spec.clone(), &source, "wave.rmd").unwrap();
        let extra = Protocol::from_spec(
            spec.clone(),
            &format!("output print pressure temperature every 41 steps\n{source}"),
            "extra.rmd",
        )
        .unwrap();
        for backend in backends() {
            let mut out = Vec::new();
            let a = plain
                .execute(backend, common::workers_for(backend, 2), &mut out)
                .unwrap()
                .simulation;
            let b = extra
                .execute(backend, common::workers_for(backend, 2), std::io::sink())
                .unwrap()
                .simulation;
            let mut reference = spec
                .clone()
                .start(backend, common::workers_for(backend, 2), Sampling::None)
                .unwrap();
            reference.set_ensemble(ensemble).unwrap();
            prescribe(
                &mut reference,
                TargetInputs::Kinetic,
                "1300 + 100 * sin(2 * pi * time / 10000)",
                |f| 1300. + 100. * (2. * std::f64::consts::PI * f.sample.time / 10000.).sin(),
            );
            reference.advance(10001).unwrap();
            assert_eq!(a.system(), b.system());
            assert_eq!(a.system(), reference.system());
            assert_eq!(a.statistics().energy_evaluations, 0);
            assert_eq!(b.statistics().virial_evaluations, 10001 / 41);
            let text = String::from_utf8(out).unwrap();
            assert_eq!(text.lines().count(), 5);
            for (i, (line, t)) in text
                .lines()
                .zip([1300., 1400., 1300., 1200., 1300.])
                .enumerate()
            {
                let (step, v) = line.split_once(' ').unwrap();
                assert_eq!(step.parse::<usize>().unwrap(), 1 + 2500 * i);
                close(v.parse().unwrap(), t, 1e-10, 0.);
            }
        }
    }
}

#[test]
fn script_ramp_hold_and_reverse_match_rust_program() {
    use rusty_md::Protocol;
    for (name, hot) in methods() {
        let mut spec = protocol_gas();
        spec.dt = 0.25;
        let script = format!(
            r#"
run 7 steps
ensemble {name} temperature 300 K to 1300 K over 0.01 ps tau 100 fs
output print step target_temperature every 1 step
run 20 steps
run 24 steps
ensemble {name} tau 100 fs temperature 1300 K to 300 K over 5 fs
run 6 fs
"#
        );
        let protocol = Protocol::from_spec(spec.clone(), &script, "ramp.rmd").unwrap();
        for backend in backends() {
            let mut out = Vec::new();
            let run = protocol
                .execute(backend, common::workers_for(backend, 2), &mut out)
                .unwrap();
            let mut md = spec
                .clone()
                .start(backend, common::workers_for(backend, 2), Sampling::Full(1))
                .unwrap();
            md.advance(7).unwrap();
            let cold = match hot {
                Ensemble::NoseHoover { tau, .. } => Ensemble::NoseHoover {
                    temperature: 300.,
                    tau,
                },
                Ensemble::Svr { tau, seed, .. } => Ensemble::Svr {
                    temperature: 300.,
                    tau,
                    seed,
                },
                _ => unreachable!(),
            };
            md.set_ensemble(cold).unwrap();
            md.set_temperature_ramp(1300., 10.).unwrap();
            md.advance(44).unwrap();
            md.set_temperature_ramp(300., 5.).unwrap();
            md.advance(24).unwrap();
            assert_eq!(run.simulation.system(), md.system());
            let text = String::from_utf8(out).unwrap();
            for entry in [
                "8 300", "28 800", "48 1300", "51 1300", "52 1300", "62 800", "72 300", "75 300",
            ] {
                assert!(
                    text.lines().any(|s| s == entry),
                    "{entry} missing in {text}"
                );
            }
        }
    }
}

#[test]
fn live_feedback_uses_post_event_state_and_named_results_at_their_own_cadence() {
    use rusty_md::{Atom, Protocol};
    let spec = protocol_gas();
    for (name, _) in methods() {
        let source = format!(
            r#"
run 3 steps
compute value temperature as last
compute sample last every 4 steps
let base = 125
let dynamic live = base + 0.1 * (temperature + last) + pressure + total + x(id(0)) + atoms
ensemble {name} temperature live K tau 100 fs
let base = 5000
modify insert Ar at (10 + step / 2) 12 12 A every 7 steps
run 7 steps
run 9 steps
run 4 steps
output print target_temperature
"#
        );
        let more =
            format!("output print pressure kinetic target_temperature every 1 step\n{source}");
        for backend in backends() {
            let execute = |text: &str| {
                Protocol::from_spec(spec.clone(), text, "feedback.rmd")
                    .unwrap()
                    .execute(backend, common::workers_for(backend, 3), std::io::sink())
                    .unwrap()
            };
            let mut run = execute(&source);
            let verbose = execute(&more);
            assert_eq!(run.simulation.system(), verbose.simulation.system());
            assert_eq!(run.simulation.statistics().force_evaluations, 26);
            assert_eq!(run.simulation.statistics().virial_evaluations, 23);
            let mut md = spec
                .clone()
                .start(backend, common::workers_for(backend, 3), Sampling::Full(1))
                .unwrap();
            md.advance(3).unwrap();
            let mut last = md.sample().unwrap().temperature;
            for i in 0..21 {
                if i > 0 && i % 4 == 0 {
                    last = md.sample().unwrap().temperature;
                }
                if i > 0 && i % 7 == 0 {
                    md.insert(Atom::new("Ar", [10. + md.step() as f64 / 2., 12., 12.]).unwrap())
                        .unwrap();
                }
                let s = md.sample().unwrap();
                let w = s.virial.unwrap();
                let pressure = (2. * s.kinetic + w[0][0] + w[1][1] + w[2][2])
                    / (3. * md.system().cell.volume());
                let temperature = 125.
                    + 0.1 * (s.temperature + last)
                    + pressure
                    + s.total_energy().unwrap()
                    + md.system().positions[0][0]
                    + md.system().ids.len() as f64;
                let ensemble = if name == "nhc" {
                    Ensemble::NoseHoover {
                        temperature,
                        tau: 100.,
                    }
                } else {
                    Ensemble::Svr {
                        temperature,
                        tau: 100.,
                        seed: 717,
                    }
                };
                md.set_ensemble(ensemble).unwrap();
                md.advance(1).unwrap();
                if i == 19 {
                    assert_eq!(run.simulation.system(), md.system());
                }
            }
            // Direct continuation keeps the program with its last saved reading.
            run.simulation.advance(1).unwrap();
            assert_eq!(run.simulation.system(), md.system());
            assert_eq!(run.simulation.target_temperature(), md.target_temperature());
        }
    }
}

#[test]
fn invalid_static_ramps_and_deferred_errors_point_at_the_ensemble() {
    use rusty_md::Protocol;
    for bad in [
        "0 K to 100 K over 1 ps",
        "3 K to -1 K over 1 ps",
        "1 K to 3 K over 0 fs",
        "10 K to 20 K over 1 A",
        "10 K to 30 fs over 1 ps",
        "sqrt(-1) K",
        "1e999 K",
        "1 K to 2 K",
    ] {
        let source = format!("run 4 steps\n  ensemble nhc temperature {bad} tau 50 fs");
        let err = Protocol::from_spec(protocol_gas(), &source, "test.rmd")
            .err()
            .unwrap()
            .to_string();
        assert!(err.starts_with("test.rmd:2:3:"), "{bad} => {err}");
    }
    for (name, _) in methods() {
        for (expr, step) in [
            ("4 - step", 4),
            ("1 / (4 - step)", 4),
            ("exp(800 * (step >= 4))", 4),
            ("sqrt(step - 5)", 0),
        ] {
            let source = format!(
                "let dynamic t = {expr}\n  ensemble {name} temperature t K tau 100 fs\nrun 8 steps"
            );
            let err = Protocol::from_spec(protocol_gas(), &source, "dynamic.rmd")
                .unwrap()
                .execute(
                    common::required_cuda().unwrap_or(Backend::Portable),
                    1,
                    std::io::sink(),
                )
                .err()
                .unwrap()
                .to_string();
            assert!(
                err.starts_with("dynamic.rmd:2:3:") && err.contains(&format!("step {step}")),
                "{expr} => {err}"
            );
        }
    }
}

#[test]
fn check_evaluates_leading_temperature_on_the_initial_state() {
    let protocol = rusty_md::Protocol::from_spec(protocol_gas(),
        "let k = kinetic\nlet dynamic bad = k - kinetic\nensemble nhc temperature bad K tau 5 fs\nrun 1 step",
        "initial.rmd").unwrap();
    let e = protocol
        .check(common::required_cuda().unwrap_or(Backend::Portable), 1)
        .unwrap_err()
        .to_string();
    assert!(
        e.starts_with("initial.rmd:3:1:") && e.contains("step 0"),
        "{e}"
    );
}

#[test]
fn rdf_feedback_follows_sample_order_through_switches_and_edits() {
    use rusty_md::{Analysis, Atom, Measurement, Nep4, Protocol, SimulationSpec};
    // At step 33 the histogram sees the old atoms. The next thermostat
    // update must combine that sample with the new kinetic temperature.
    let script = r#"
compute rdf cutoff 6 A bins 12 as g every 3 steps
compute sample g
let dynamic drive = 200 + g[7] / 10 + temperature / 4
modify delete id id(0) every 11 steps
modify insert C at (4 * step / 11) 16 16 A every 11 steps
ensemble nhc temperature drive K tau 50 fs
run 11 steps
ensemble nve
run 11 steps
ensemble svr temperature drive K tau 50 fs seed 1234
run 13 steps
"#;
    let [lj, morse] = laws();
    let mut system = System::new(
        Cell::orthorhombic([24.; 3]).unwrap(),
        ["C"; 8],
        (0..8)
            .map(|i| [i % 2, i / 2 % 2, i / 4].map(|j| 3.8 * j as f64))
            .collect(),
    )
    .unwrap();
    system.thermalize(80., 733).unwrap();
    for potential in [
        lj,
        morse,
        Nep4::read(common::model("C")).unwrap().into(),
        Nep4::read(common::model("YC")).unwrap().into(),
    ] {
        let mut spec = SimulationSpec::new(system.clone(), potential);
        spec.dt = 0.1;
        for backend in backends() {
            let execute = |prefix| {
                Protocol::from_spec(spec.clone(), &format!("{prefix}{script}"), "rdf.rmd")
                    .unwrap()
                    .execute(backend, common::workers_for(backend, 3), std::io::sink())
                    .unwrap()
            };
            let quiet = execute("");
            let noisy = execute("output print target_temperature pressure every 1 step\n");
            let mut md = spec
                .clone()
                .start(backend, common::workers_for(backend, 3), Sampling::Full(1))
                .unwrap();
            let mut g = Measurement::new(
                Analysis::Rdf {
                    bins: 12,
                    cutoff: 6.,
                },
                &md,
            )
            .unwrap();
            for i in 0..35 {
                if i % 3 == 0 {
                    g.sample(&md).unwrap();
                }
                if i != 0 && i % 11 == 0 {
                    md.delete(md.system().ids[0]).unwrap();
                    md.insert(Atom::new("C", [4. * i as f64 / 11., 16., 16.]).unwrap())
                        .unwrap();
                }
                let temperature = 200.
                    + g.reading().unwrap().values[7] / 10.
                    + md.sample().unwrap().temperature / 4.;
                md.set_ensemble(match i {
                    0..11 => Ensemble::NoseHoover {
                        temperature,
                        tau: 50.,
                    },
                    11..22 => Ensemble::Nve,
                    _ => Ensemble::Svr {
                        temperature,
                        tau: 50.,
                        seed: 1234,
                    },
                })
                .unwrap();
                md.advance(1).unwrap();
            }
            assert!(g.reading().unwrap().values[7] > 0.);
            for run in [quiet, noisy] {
                assert_eq!(run.readings.get("g"), g.reading());
                let sim = run.simulation;
                assert_eq!(sim.target_temperature(), md.target_temperature());
                assert_eq!(sim.system(), md.system());
                assert_eq!(sim.forces(), md.forces());
                assert_eq!(sim.statistics().force_evaluations, 42);
            }
        }
    }
}

#[test]
fn ramped_svr_kinetic_response_follows_the_ideal_gas_distribution() {
    // For Maxwell initial velocities and zero force, the SVR energy law
    // is the squared norm of an isotropic Gaussian. Its component variance
    // relaxes exponentially toward the prescribed variance each step.
    // The kinetic temperature therefore has law mean * chi²(3N)/(3N).
    // No random draws or measured temperatures enter this reference.
    const SAMPLES: usize = 2048;
    const STEPS: [usize; 4] = [20, 41, 61, 121];
    let gas = System::new(
        Cell::orthorhombic([40.; 3]).unwrap(),
        ["Ar"; 8],
        (0..8)
            .map(|i| [i % 2, i / 2 % 2, i / 4].map(|j| 15. * j as f64))
            .collect(),
    )
    .unwrap();
    let df = 3. * gas.ids.len() as f64;
    let tau = 20_f64;
    let decay = (-1. / tau).exp();
    let expected = STEPS.map(|end| {
        (0..end).fold(300., |mean, start| {
            let target = 300. + 25. * start.min(40) as f64;
            decay * mean + (1. - decay) * target
        })
    });
    for backend in backends() {
        let mut sum = [0.; STEPS.len()];
        let mut squared = [0.; STEPS.len()];
        for seed in 0..SAMPLES as u64 {
            let mut s = gas.clone();
            s.thermalize(300., 10000 + seed).unwrap();
            let mut md = Simulation::new(
                s,
                rusty_md::Potential::LennardJones {
                    epsilon: 0.,
                    sigma: 1.,
                    cutoff: 2.,
                },
                Settings {
                    backend,
                    dt: 1.,
                    ensemble: Ensemble::Svr {
                        temperature: 300.,
                        tau,
                        seed,
                    },
                    sampling: Sampling::Kinetic(1),
                    ..Settings::default()
                },
            )
            .unwrap();
            md.set_temperature_ramp(1300., 40.).unwrap();
            for (j, end) in STEPS.into_iter().enumerate() {
                md.advance(end as u64 - md.step()).unwrap();
                let t = md.sample().unwrap().temperature;
                sum[j] += t;
                squared[j] += (t - expected[j]).powi(2);
            }
        }
        let n = SAMPLES as f64;
        for (j, end) in STEPS.into_iter().enumerate() {
            let mean = sum[j] / n;
            let variance = squared[j] / n;
            let reference = 2. * expected[j].powi(2) / df;
            eprintln!(
                "{backend:?} step {end}: mean {mean} vs {}, variance {variance} vs {reference}",
                expected[j]
            );
            // Six standard errors, using the fourth central moment of chi².
            close(mean, expected[j], 6. * (reference / n).sqrt(), 0.);
            close(
                variance,
                reference,
                6. * reference * ((2. + 12. / df) / n).sqrt(),
                0.,
            );
            if end == 41 {
                assert!(mean + 6. * (reference / n).sqrt() < 1300.);
            }
        }
    }
}

#[test]
fn ramp_origin_survives_population_changes_and_unsampled_splits() {
    for backend in backends() {
        for &bath in &ensembles()[1..] {
            let mut md = start(backend, bath, Sampling::None);
            let mut reference = start(backend, bath, Sampling::Full(1));
            md.advance(9).unwrap();
            reference.advance(9).unwrap();
            // The interval is an exact power of two in steps. Compare against
            // an independent sequence of boundary changes with no ramp object.
            md.set_temperature_ramp(76., 9.6).unwrap();
            for (base, count) in [(0, 7), (7, 9), (16, 16), (32, 1), (33, 25)] {
                for sim in [&mut md, &mut reference] {
                    match base {
                        7 => sim.delete(1).unwrap(),
                        16 => {
                            sim.insert(rusty_md::Atom::new("Ar", argon().positions[0]).unwrap())
                                .unwrap();
                        }
                        _ => (),
                    }
                }
                md.advance(count).unwrap();
                for index in base..base + count {
                    let temperature = 44. + index.min(32) as f64;
                    reference
                        .set_ensemble(match bath {
                            Ensemble::NoseHoover { tau, .. } => {
                                Ensemble::NoseHoover { temperature, tau }
                            }
                            Ensemble::Svr { tau, seed, .. } => Ensemble::Svr {
                                temperature,
                                tau,
                                seed,
                            },
                            _ => unreachable!(),
                        })
                        .unwrap();
                    reference.advance(1).unwrap();
                }
                assert_eq!(md.target_temperature(), reference.target_temperature());
                assert_eq!(md.system(), reference.system());
                assert_eq!(
                    md.statistics().neighbor_builds,
                    reference.statistics().neighbor_builds
                );
            }
        }
    }
}

#[test]
fn constant_redeclaration_cancels_both_drives_even_at_the_same_target() {
    for backend in backends() {
        for &bath in &ensembles()[1..] {
            for ramp in [false, true] {
                for elapsed in [1, 3] {
                    let mut md = start(backend, bath, Sampling::Full(1));
                    if ramp {
                        md.set_temperature_ramp(344., 3.).unwrap();
                    } else {
                        md.set_temperature_expression("44 + 30 * step", &[])
                            .unwrap();
                    }
                    md.advance(elapsed).unwrap();
                    let t = md.target_temperature().unwrap();
                    assert_eq!(t == 44., elapsed == 1);
                    md.set_ensemble(bath).unwrap();
                    md.run_samples(9, |s| assert_eq!(s.target_temperature, Some(44.)))
                        .unwrap();
                }
            }
        }
    }
}
