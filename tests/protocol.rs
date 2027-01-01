mod common;
use common::{backends, close, ensembles, laws};
use rusty_md::{
    Atom, Backend, Cell, Ensemble, Initialization, Nep4, Protocol, Sampling, SimulationSpec, System,
};

fn primary() -> Backend {
    common::required_cuda().unwrap_or(Backend::Portable)
}

fn spec() -> SimulationSpec {
    let mut system = System::new(
        Cell::orthorhombic([40.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[0.; 3], [4., 0., 0.]],
    )
    .unwrap();
    system.ids = vec![-3, 9007199254740993];
    system.thermalize(30., 232).unwrap();
    SimulationSpec::new(system, laws()[0].clone())
}

fn script(source: &str) -> (rusty_md::protocol::Run, String) {
    let mut text = Vec::new();
    let result = Protocol::from_spec(spec(), source, "test.rmd")
        .unwrap()
        .execute(primary(), common::workers_for(primary(), 2), &mut text)
        .unwrap();
    (result, String::from_utf8(text).unwrap())
}

#[test]
fn arithmetic_and_structured_flow_with_live_and_frozen_variables() {
    let (run, out) = script(
        r#"
# Five iterations, including a continue and an early exit.
let initial = step
let dynamic live = step + atoms
let n = 0
while n < 20 {
    let n = n + 1
    if n == 3 { continue }
    if n > 5 {
        break
    } else if (n % 2 == 0) and !false {
        run 2 steps
    } else {
        run 1 fs
    }
}
output print "a # b" initial live step n # quoted comment and spaces
for i in 3..=1 by -1 {
    for j in 0..3 {
        if j == 0 {continue}
        if j == 2 {break}
        output print i j (i + live)
    }
}
let math = -2^2 + 2**3**2 + sqrt(16) + abs(-3) + pow(3, 2)
let check = 1 < 2 && 2 <= 2 && 4 != 5 && 3 >= 1 && not false
output print math check (false || true) (step || x(999)) (0 && x(999))
output print (sin(pi / 2) + cos(0) + ln(exp(0))) (max(2, 4) + min(1, 3))
output print id(1) mass(-3) (fx(-3) == -fx(id(1)))
modify delete id 9007199254740993
output print atoms id(0) live
"#,
    );
    assert_eq!(
        out,
        "a # b 0 8 6 6\n3 1 11\n2 1 10\n1 1 9\n524 1 1 1 0\n2 5\n9007199254740993 39.948 1\n1 -3 7\n"
    );
    assert_eq!(run.simulation.step(), 6);
    assert_eq!(run.simulation.statistics().energy_evaluations, 0);
}

#[test]
fn physical_deadlines_keep_their_phase_and_registration_order() {
    let commands = r#"
run 1 steps
output print "A" step every 1.5 fs
output print "B" step every 3 steps
output print "C" step every 0.0005 ps
"#;
    let (split, a) = script(&format!(
        "{commands}run 2 fs\nrun 0 steps\nrun 1 step\nrun 2.25 fs"
    ));
    let (one, b) = script(&format!("{commands}run 6 steps"));
    assert_eq!(a, b);
    assert_eq!(
        a,
        "C 2\nC 2\nA 3\nC 3\nC 3\nC 4\nA 4\nB 4\nC 4\nC 5\nC 5\nA 6\nC 6\nC 6\nC 7\nA 7\nB 7\nC 7\n"
    );
    assert_eq!(split.simulation.system(), one.simulation.system());
    assert_eq!(split.simulation.statistics().force_evaluations, 8);
}

#[test]
fn observation_planning_reduces_only_requested_quantities() {
    let (run, out) = script(
        r#"
let dynamic unused = pressure
let dynamic u = potential
let initial = total
compute value u as v every 4 steps
output print step temperature every 3 steps
run 7 steps
let now = u
run 0 steps
output print "read" step v.samples v.time now u v initial
run 1 steps
output print "read" step v.samples v.time now u v initial
"#,
    );
    let work = run.simulation.statistics();
    assert_eq!(work.force_evaluations, 9);
    assert_eq!(work.virial_evaluations, 0);
    assert_eq!(work.energy_evaluations, 4); // 0, 4, 7, 8
    let mut reference = spec()
        .start(
            primary(),
            common::workers_for(primary(), 2),
            Sampling::Full(1),
        )
        .unwrap();
    let initial = reference.sample().unwrap().total_energy().unwrap();
    let mut u = vec![];
    reference
        .run(8, |f| u.push(f.sample.potential.unwrap()))
        .unwrap();
    let reads: Vec<_> = out
        .lines()
        .filter(|s| s.starts_with("read"))
        .map(|line| {
            line.split_whitespace()
                .skip(1)
                .map(|w| w.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(reads[0], [7., 1., 4., u[6], u[6], u[3], initial]);
    assert_eq!(reads[1], [8., 2., 8., u[6], u[7], u[7], initial]);
}

#[test]
fn simultaneous_edits_read_the_correct_side_of_each_force_evaluation() {
    let body = r#"
let dynamic where_x = 5 + step * 1.5
let dynamic u = potential
let reference = u
compute value u as before every 1 fs
modify insert Kr at where_x 1 0 A velocity 0.5 0 0 A/ps mass 80 amu every 2 steps
compute value u as after every 2 steps
output print step atoms before after (u - reference) temperature last_id every 2 steps
modify delete id last_id every 0.002 ps
compute msd as d every 2 steps
run 1 steps
run 3 steps
run 0 steps
run 2 steps
run 2 fs
"#;
    for backend in backends() {
        for ensemble in ensembles() {
            let mut initial = spec();
            initial.ensemble = ensemble;
            initial.dt = 0.5;
            let mut reference = initial
                .clone()
                .start(backend, common::workers_for(backend, 3), Sampling::Full(1))
                .unwrap();
            let protocol = Protocol::from_spec(initial.clone(), body, "simultaneous.rmd").unwrap();
            let mut log = vec![];
            let actual = protocol
                .execute(backend, common::workers_for(backend, 3), &mut log)
                .unwrap();
            let mut expected = String::new();
            let base = reference.sample().unwrap().potential.unwrap();
            for step in (2..=10).step_by(2) {
                reference.advance(2).unwrap();
                let before = reference.sample().unwrap().potential.unwrap();
                let mut atom = Atom::new("Kr", [5. + step as f64 * 1.5, 1., 0.]).unwrap();
                atom.mass = 80.;
                atom.velocity[0] = 0.0005;
                let id = reference.insert(atom).unwrap();
                let s = reference.sample().unwrap();
                let after = s.potential.unwrap();
                expected.push_str(&format!(
                    "{step} {} {before} {after} {} {} {id}\n",
                    reference.system().ids.len(),
                    after - base,
                    s.temperature
                ));
                if step % 4 == 0 {
                    reference.delete(id).unwrap();
                }
            }
            assert_eq!(String::from_utf8(log).unwrap(), expected);
            assert_eq!(actual.simulation.system(), reference.system());
            assert_eq!(actual.simulation.forces(), reference.forces());
            assert_eq!(actual.simulation.statistics().force_evaluations, 18);
            assert_eq!(actual.simulation.statistics().particle_edits, 7);
            assert_eq!(actual.readings["d"].samples, 5);
            let extra = format!("output print pressure every 1 step\n{body}");
            let other = Protocol::from_spec(initial, &extra, "more-output.rmd")
                .unwrap()
                .execute(backend, common::workers_for(backend, 3), std::io::sink())
                .unwrap();
            assert_eq!(actual.simulation.system(), other.simulation.system());
            assert_eq!(actual.simulation.forces(), other.simulation.forces());
            assert_eq!(actual.readings, other.readings);
            assert_eq!(actual.simulation.statistics().virial_evaluations, 0);
        }
    }
}

#[test]
fn named_measurements_remain_independent_of_writes_and_runs() {
    let (run, out) = script(
        r#"
compute msd as disp every 2 steps
compute diffusion as D every 2 fs
compute rdf bins 5 cutoff 5 A as g every 2 fs
compute viscosity temperature 30 K as eta every 2 steps
compute value (disp / (6 * disp.lag)) as by_hand every 2 steps
output print step disp.samples disp.time disp D by_hand eta g[3] every 3 steps
run 3 steps
run 1 steps
run 5 steps
compute sample disp
output result disp
output result g
"#,
    );
    let rows: Vec<_> = out.lines().collect();
    assert_eq!(rows.len(), 9);
    for (line, (step, count, time)) in rows[..3].iter().zip([(3, 1, 2), (6, 3, 6), (9, 4, 8)]) {
        let v: Vec<f64> = line
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(v[..3], [step as f64, count as f64, time as f64]);
        close(v[3] / (6. * time as f64), v[4], 1e-14, 0.);
        close(v[4], v[5], 1e-14, 0.);
    }
    assert!(rows[3].starts_with("9 9 disp 5 9 9 2 "));
    assert!(rows[4].starts_with("9 9 g 4 8 8 2 0 0.5 "));
    assert_eq!(run.readings["eta"].samples, 4);
    assert_eq!(run.readings["D"].values, run.readings["by_hand"].values);
    assert_eq!(run.simulation.statistics().virial_evaluations, 5);
}

#[test]
fn every_family_ensemble_and_backend_use_the_same_rust_specification() {
    let [lj, morse] = laws();
    let ar = common::data("models/orthorhombic/Ar_48.xyz");
    let cluster = common::xyz("FeC_set_5");
    let fit = common::model("FeC_set_5");
    let nep = format!("nep4 {fit}");
    for (system, potential, syntax) in [
        (
            ar.as_str(),
            lj,
            "lj cutoff 8.5 A epsilon 0.01032 eV sigma 3.405 Å",
        ),
        (
            ar.as_str(),
            morse,
            "morse equilibrium 3.8 A cutoff 8.5 A alpha 1.55 1/A depth 0.0108 eV",
        ),
        (
            cluster.as_str(),
            Nep4::read(fit).unwrap().into(),
            nep.as_str(),
        ),
        (
            "tests/fixtures/angular/model.xyz",
            Nep4::read("tests/fixtures/angular/nep.txt").unwrap().into(),
            "nep4_zbl tests/fixtures/angular/nep.txt",
        ),
    ] {
        for ensemble in ensembles() {
            let thermostat = match ensemble {
                Ensemble::Nve => "nve",
                Ensemble::NoseHoover { .. } => "nvt nhc tau 0.05 ps temperature 44 K",
                Ensemble::Svr { .. } => "nvt svr temperature 44 K seed 177 tau 50 fs",
            };
            let script = format!(
                "let t = 11 * 4\nsystem xyz {system} temperature t K seed 751 skin 0.6 A\npotential {syntax}\ntimestep 0.1 fs\nensemble {thermostat}\noutput thermo every 3 steps\nrun 0.3 fs\nrun 4 steps\noutput print total"
            );
            let protocol = Protocol::compile(&script, "cross.rmd").unwrap();
            for backend in backends() {
                let mut reference = SimulationSpec {
                    system: System::read_xyz(system).unwrap(),
                    potential: potential.clone(),
                    dt: 0.1,
                    skin: 0.6,
                    ensemble,
                }
                .start_with(
                    backend,
                    common::workers_for(backend, 3),
                    Sampling::Full(1),
                    Initialization {
                        repeats: None,
                        thermal: Some((44., 751)),
                    },
                )
                .unwrap();
                reference.advance(7).unwrap();
                let mut text = Vec::new();
                let result = protocol
                    .execute(backend, common::workers_for(backend, 3), &mut text)
                    .unwrap()
                    .simulation;
                assert_eq!(
                    result.system(),
                    reference.system(),
                    "{syntax}, {thermostat}, {backend:?}"
                );
                assert_eq!(result.forces(), reference.forces());
                assert_eq!(
                    result.sample().unwrap().total_energy(),
                    reference.sample().unwrap().total_energy()
                );
                assert_eq!(result.statistics().force_evaluations, 8);
                assert_eq!(result.statistics().energy_evaluations, 3);
                assert_eq!(result.statistics().virial_evaluations, 0);
            }
        }
    }
}

#[test]
fn rejects_static_errors_with_locations_even_after_a_run_or_in_dead_code() {
    for (bad, fragment) in [
        ("compute rdf bins 0 cutoff 4 A", "bins"),
        ("modify insert Ar at 2 3 4 fs", "expected A"),
        ("modify insert Ar at 2 3 4 A mass -1 amu", "mass"),
        ("output thermo every 0 fs", "positive"),
        ("output print 1 every 1.5 steps", "integer"),
        ("compute msd as d\ncompute diffusion as d", "duplicate name"),
        ("output result absent", "unknown computation"),
        ("break", "outside a loop"),
        ("continue", "outside a loop"),
        ("while step < 3", "open block"),
        ("if 1 { run 2 steps", "unclosed block"),
        ("if 0 { output print nonsense }", "unknown name"),
        ("let dynamic t = t + 1", "unknown name"),
        ("let t = sin(2, 3)", "arguments"),
        ("let t = 4/0", "division by zero"),
        ("let t = sqrt(-1)", "non-finite"),
        ("let t = (1 + 3", "expected"),
        ("let step = 9", "reserved"),
        ("let t = time andbad", "unexpected"),
        ("run -1 steps", "integer"),
        ("run 2", "unit"),
        ("run 1 lightyears", "fs"),
        ("for j in 1..4 by 0 {run 1 fs}", "stride"),
        ("output print \"broken", "unterminated"),
        ("output print g[8]", "out of bounds"),
    ] {
        let source = format!("compute rdf bins 8 cutoff 4 A as g\nrun 500 steps\n  {bad}");
        let e = Protocol::from_spec(spec(), &source, "bad.rmd")
            .err()
            .unwrap()
            .to_string();
        assert!(
            e.starts_with("bad.rmd:3:") || e.starts_with("bad.rmd:4:"),
            "{bad} => {e}"
        );
        assert!(e.contains(fragment), "{bad} => {e}");
    }
}

#[test]
fn errors_in_delayed_actions_point_to_their_definition() {
    let source = "run 1 step\n   modify delete id (step + 100) every 2 steps\nrun 8 steps";
    let compiled = Protocol::from_spec(spec(), source, "trial.rmd").unwrap();
    let e = compiled
        .execute(primary(), 1, std::io::sink())
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("trial.rmd:2:4: no atom with ID 103"), "{e}");
}

#[test]
fn scoped_loops_and_short_circuiting_require_no_stale_reads() {
    let (run, out) = script(
        r#"
let sum = 0
for k in 0..3 {
    let sum = sum + k
    output print k sum step every 3 steps
}
let dynamic never = step / step
output print (true || sqrt(-1)) (false && (1/0)) (false && never)
let n = 0
while n < 3 {
    let n = n + 1
    run 1 step
    if n < 3 {continue}
    if total < 100 {break}
}
run (step - 3) steps
output print step total pressure
"#,
    );
    assert!(out.starts_with("1 0 0\n0 0 3\n1 1 3\n2 3 3\n3 "), "{out}");
    assert_eq!(run.simulation.step(), 3);
    assert_eq!(run.simulation.statistics().force_evaluations, 4);
    assert!(run.simulation.sample().unwrap().virial.is_some());
}

#[test]
fn integer_computations_keep_large_atom_ids_exact() {
    let (run, text) = script(
        r#"
compute value max(id(1),-10.5) as chosen every 2 steps
run 2 steps
output result chosen
output print (chosen > 9007199254740992.0) (9007199254740992.0 == chosen) (chosen < 9007199254740994)
output print (0 > -0.5) (0 < 0.5) (-2.0 == -2) (1.0e60 > chosen)
modify delete id min(ceil(abs(-chosen)),last_id)
output print atoms id(0)
"#,
    );
    assert_eq!(
        text,
        "2 2 chosen 1 2 0 2 9007199254740993\n1 0 1\n1 1 1 1\n1 -3\n"
    );
    assert_eq!(run.readings["chosen"].integer, Some(9007199254740993));
    assert_eq!(run.simulation.system().ids, [-3]);
}

#[test]
fn preflight_tracks_known_membership_and_first_deadlines_without_running_md() {
    for (bad, message, line) in [
        (
            "run 100000000 steps\nmodify delete id 98",
            "no atom with ID 98",
            2,
        ),
        (
            "modify delete id -3\nmodify delete id last_id",
            "last atom",
            2,
        ),
        (
            "modify delete id -3\ncompute rdf bins 4 cutoff 1 A",
            "at least two",
            2,
        ),
        (
            "modify delete id -3\noutput print x(-3)",
            "no atom with ID -3",
            2,
        ),
        ("let held = id(2)", "index 2 out of bounds", 1),
        (
            "compute value 5 as f every 3 steps\noutput result f",
            "no sample yet",
            2,
        ),
        (
            "compute msd as d every 5 fs\nrun 2 steps\nrun 2 steps\nlet t = d.lag",
            "no sample yet",
            4,
        ),
        (
            "compute msd as d every 1 fs\noutput print d every 0.9 fs\nrun 1 step",
            "no sample yet",
            2,
        ),
        (
            "run 18446744073709551614 steps\nrun 1 step",
            "step counter overflow",
            2,
        ),
    ] {
        let diagnostic = Protocol::from_spec(spec(), bad, "check.rmd")
            .err()
            .unwrap()
            .to_string();
        assert!(
            diagnostic.starts_with(&format!("check.rmd:{line}:")),
            "{bad} => {diagnostic}"
        );
        assert!(diagnostic.contains(message), "{bad} => {diagnostic}");
    }
    let (_, out) = script(
        r#"
compute value 3 as f every 1.5 fs
output print f.samples (f.samples && f)
output result f every 2 steps
run 1 step
run 1 step
modify insert Ar at 9 0 0 A
output print x(9007199254740994)
modify delete id 9007199254740994
"#,
    );
    assert_eq!(out, "0 0\n2 2 f 1 2 0 2 3\n9\n");
}

#[test]
fn setup_uses_the_current_constant_even_if_the_variable_is_reassigned() {
    let source = r#"
let target = 20
let initial = target
let dynamic live = target + step
let target = target + 15
system xyz tests/fixtures/synthetic/models/orthorhombic/Ar_48.xyz temperature target K seed 151
potential lj epsilon 10.32 meV sigma 0.3405 nm cutoff 8.5 A
ensemble nvt nhc temperature initial K tau 80 fs
output print target initial live
run 1 step
let target = target + 100
output print target initial live
"#;
    let protocol = Protocol::compile(source, "rebind.rmd").unwrap();
    let mut system =
        System::read_xyz("tests/fixtures/synthetic/models/orthorhombic/Ar_48.xyz").unwrap();
    system.thermalize(35., 151).unwrap();
    assert_eq!(protocol.specification().system, system);
    assert_eq!(
        protocol.specification().ensemble,
        Ensemble::NoseHoover {
            temperature: 20.,
            tau: 80.
        }
    );
    let mut out = vec![];
    protocol.execute(primary(), 1, &mut out).unwrap();
    assert_eq!(out, b"35 20 35\n135 20 136\n");
}

#[test]
fn repeated_computations_keep_captured_histories_separate() {
    let (_, out) = script(
        r#"
for i in 1..=4 {
    compute value (100 * i + step) as measured every 2 steps
    output print i measured measured.samples every 2 steps
}
for j in 1..=400 {
    compute value (step + j) as v
    if j == 400 { output result v }
}
run 4 steps
"#,
    );
    assert_eq!(
        out,
        "0 0 v 1 0 0 2 400\n1 102 1\n2 202 1\n3 302 1\n4 402 1\n1 104 2\n2 204 2\n3 304 2\n4 404 2\n"
    );
}

#[test]
fn oversized_expression_trees_are_diagnosed_including_expanded_aliases() {
    let mut aliases = String::from("let dynamic a0 = step\n");
    for i in 0..50 {
        aliases.push_str(&format!("let dynamic a{} = a{i} + a{i}\n", i + 1));
    }
    for source in [aliases, format!("let sum = step{}", " + 1".repeat(2000))] {
        let error = Protocol::from_spec(spec(), &source, "deep.rmd")
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("too large or too deep"), "{error}");
    }
}

#[test]
fn long_decimal_time_periods_tie_with_steps_in_registration_order() {
    // At 6144 steps the two rounded physical quotients straddle the integer.
    let mut setup = spec();
    setup.dt = 0.1;
    let protocol = Protocol::from_spec(
        setup,
        r#"
output print "first" step every (6144 * 0.1) fs
output print "second" step every 6144 steps
output print "third" step every 614.4 fs
run 6143 steps
run 1 step
"#,
        "roundoff.rmd",
    )
    .unwrap();
    let mut out = vec![];
    protocol.execute(primary(), 1, &mut out).unwrap();
    assert_eq!(out, b"first 6144\nsecond 6144\nthird 6144\n");
}

#[test]
fn rust_and_text_inputs_reject_invalid_static_physics_during_compilation() {
    for case in 0..4 {
        let mut bad = spec();
        match case {
            0 => bad.skin = -1.,
            1 => bad.dt = 0.,
            2 => {
                bad.potential = rusty_md::Potential::LennardJones {
                    epsilon: 1.,
                    sigma: -1.,
                    cutoff: 5.,
                }
            }
            3 => bad.system.velocities[0][0] = f64::MAX,
            _ => unreachable!(),
        }
        let expected = bad
            .clone()
            .start(primary(), 1, Sampling::None)
            .err()
            .unwrap();
        let err = Protocol::from_spec(bad, "output thermo", "api.rmd")
            .err()
            .unwrap();
        assert_eq!(err.to_string(), format!("api.rmd:1:1: {expected}"));
    }
    let source = "potential morse depth 1 eV alpha -1 1/A equilibrium 3 A cutoff 8 A\nsystem examples/argon-fcc.xyz\nrun 500 steps";
    let err = Protocol::compile(source, "model.rmd").err().unwrap();
    assert!(err.to_string().starts_with("model.rmd:1:1: Morse"), "{err}");
    let err = Protocol::from_spec(
        spec(),
        "run 10 steps\ncompute rdf cutoff 1e5 A bins 10",
        "size.rmd",
    )
    .err()
    .unwrap();
    assert!(
        err.to_string().starts_with("size.rmd:2:1: RDF cutoff"),
        "{err}"
    );
}

#[test]
fn substep_samples_and_edits_observe_every_intermediate_population() {
    // At every completed step, two insertions and one deletion intervene
    // between different observations, including a tie with a step clock.
    let commands = r#"
compute value atoms as pop every 0.5 fs
modify insert Ar at (4 * atoms) 14 12 A every 0.5 fs
output print step pop.samples pop atoms last_id every 0.5 fs
modify delete id last_id every 1 fs
output print "end" step atoms last_id every 1 step
run 1 step
run 0 steps
run 1 step
"#;
    let (result, trace) = script(commands);
    assert_eq!(
        trace,
        concat!(
            "1 1 2 3 9007199254740994\n",
            "1 2 3 4 9007199254740995\n",
            "end 1 3 9007199254740994\n",
            "2 3 3 4 9007199254740996\n",
            "2 4 4 5 9007199254740997\n",
            "end 2 4 9007199254740996\n"
        )
    );
    let mut md = spec()
        .start(
            primary(),
            common::workers_for(primary(), 2),
            Sampling::Full(1),
        )
        .unwrap();
    for x in [8., 12.] {
        md.advance(1).unwrap();
        md.insert(Atom::new("Ar", [x, 14., 12.]).unwrap()).unwrap();
        let id = md
            .insert(Atom::new("Ar", [x + 4., 14., 12.]).unwrap())
            .unwrap();
        md.delete(id).unwrap();
    }
    assert_eq!(result.simulation.system(), md.system());
    assert_eq!(result.simulation.forces(), md.forces());
    let stats = result.simulation.statistics();
    assert_eq!(
        (
            stats.force_evaluations,
            stats.particle_edits,
            stats.energy_evaluations
        ),
        (9, 6, 0)
    );
}

#[test]
fn recurring_decimal_events_follow_an_integer_clock_across_split_runs() {
    use std::fmt::Write;
    // Independent clock in hundredths of a femtosecond. Several periods
    // coincide between steps, with some starting partway through the run.
    const END: u64 = 16_384;
    let mut setup = spec();
    setup.dt = 0.1;
    let mut source = String::from("let dynamic s = step\n");
    let mut events = Vec::new();
    let mut origin = 0;
    let periods = [
        7, 11, 12, 13, 16, 25, 30, 33, 45, 50, 60, 63, 70, 100, 125, 157, 200,
    ];
    for (i, p) in periods.into_iter().enumerate() {
        let start = match i {
            4 => 1,
            7 => 3,
            10 => 16,
            13 => 45,
            _ => origin,
        };
        if start > origin {
            writeln!(source, "run {} steps", start - origin).unwrap();
            origin = start;
        }
        let interval = if i % 3 == 0 && p % 10 == 0 {
            format!("{} steps", p / 10)
        } else {
            format!("{:.2} fs", p as f64 / 100.)
        };
        writeln!(source, "compute value s as f{i} every {interval}").unwrap();
        writeln!(
            source,
            "output print {i} s f{i} f{i}.samples every {interval}"
        )
        .unwrap();
        for tick in 1..=(END - start) * 10 / p {
            events.push((start * 10 + tick * p, i, tick));
        }
    }
    writeln!(
        source,
        "for i in 0..127 {{ run 100 steps }}\nrun {} steps",
        END - 12700 - origin
    )
    .unwrap();
    let mut output = vec![];
    let result = Protocol::from_spec(setup, &source, "calendar.rmd")
        .unwrap()
        .execute(primary(), 1, &mut output)
        .unwrap();
    assert_eq!(result.simulation.step(), END);
    assert_eq!(result.simulation.statistics().force_evaluations, END + 1);
    let output = String::from_utf8(output).unwrap();
    events.sort_unstable();
    assert_eq!(events.len(), 111_147);
    assert_eq!(output.lines().count(), events.len());
    for ((time, which, tick), row) in events.into_iter().zip(output.lines()) {
        let step = time.div_ceil(10);
        assert_eq!(
            row,
            format!("{which} {step} {step} {tick}"),
            "at {time} hundredths of a fs"
        );
    }
}

#[test]
fn dynamic_intervals_are_read_once_at_registration_and_use_the_same_clock() {
    let mut setup = spec();
    setup.dt = 0.3;
    let commands = r#"
let dynamic period = time / 3
run 1 step
compute value step as mark every period fs
output print step mark mark.samples every 0.1 fs
output print "end" step mark.samples every step steps
run 0.3 fs
run 0 steps
run 0.6 fs
"#;
    let mut output = vec![];
    let run = Protocol::from_spec(setup.clone(), commands, "cadence.rmd")
        .unwrap()
        .execute(primary(), 1, &mut output)
        .unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "2 2 1\n2 2 2\n2 2 3\nend 2 3\n\
         3 3 4\n3 3 5\n3 3 6\nend 3 6\n\
         4 4 7\n4 4 8\n4 4 9\nend 4 9\n"
    );
    assert_eq!(run.readings["mark"].samples, 9);
    assert_eq!(run.simulation.statistics().force_evaluations, 5);

    let error = Protocol::from_spec(
        setup,
        "run 1 step\noutput thermo every (step - 1) fs\nrun 2 steps",
        "invalid.rmd",
    )
    .unwrap()
    .execute(primary(), 1, std::io::sink())
    .err()
    .unwrap();
    assert!(
        error
            .to_string()
            .contains("invalid.rmd:2:1: every requires a positive interval")
    );
}

#[test]
fn recurring_deletes_distinguish_captured_id_from_live_selection() {
    let mut s = spec();
    s.system = s.system.replicate([3, 1, 1]).unwrap();
    let check = |source: &str| Protocol::from_spec(s.clone(), source, "edits.rmd");
    for bad in [
        "let fixed = id(0)\nmodify delete id fixed every 1 step\nrun 2 steps",
        "modify delete id -3 every 1 step\nrun 1 step\nif step { output thermo }\nrun 1 step",
        "for j in 3..=1 by -1 {modify delete id j every 2 steps\nrun 2 steps}",
        "modify delete id -3 every 1 step\nrun 1 step\nmodify delete id -3",
    ] {
        let e = check(bad).err().unwrap().to_string();
        assert!(e.contains("twice") || e.contains("no atom with ID"), "{e}");
    }
    for (source, count) in [
        ("modify delete id -3 every 1.5 fs\nrun 2 steps", 1),
        (
            "run 4 steps\nmodify delete id -3 every 2 steps\nrun 1 step\nrun 2 steps",
            1,
        ),
        (
            "modify delete id -3 every 1 step\nfor i in 0..5 {run 1 step\nbreak}",
            1,
        ),
        ("modify delete id -3 every 1 step\nif 0 {run 3 steps}", 0),
        ("modify delete id last_id every 1 step\nrun 3 steps", 3),
        (
            "let dynamic oldest = id(0)\nmodify delete id oldest every 1 step\nrun 3 steps",
            3,
        ),
        (
            "for j in 3..3 {modify delete id -3 every 1 step}\nrun 3 steps",
            0,
        ),
    ] {
        let program = check(source).unwrap();
        program.check(primary(), 1).unwrap();
        let state = program
            .execute(primary(), 1, std::io::sink())
            .unwrap()
            .simulation;
        assert_eq!(state.statistics().particle_edits, count);
    }
    let p = check("modify delete id (step - 4) every 1 step\nrun 2 steps").unwrap();
    p.check(primary(), 1).unwrap();
    let e = p
        .execute(primary(), 1, std::io::sink())
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("edits.rmd:1:1: no atom with ID -2"), "{e}");
}

#[test]
fn setup_constants_propagate_to_deadlines_without_freezing_live_durations() {
    let mut setup = spec();
    setup.dt = 0.3;
    setup.system = setup.system.replicate([3, 1, 1]).unwrap();
    let check = |text| Protocol::from_spec(setup.clone(), text, "deadline.rmd");
    for bad in [
        "let d = dt\nlet dynamic p = d / 1000\nmodify delete id -3 every p ps\nrun d fs\nrun d fs",
        "let d = dt\nmodify delete id -3 every d fs\nlet d = 2 * d\nrun d fs",
        "let p = dt\nmodify delete id -3 every p fs\nfor i in 0..(2*dt/dt) {run dt fs}",
        "let dynamic a = dt\nmodify delete id -3 every (a / 2) fs\nrun a fs",
        "modify delete id -3 every dt fs\nif dt > 0 {run (2 * dt) fs}",
    ] {
        let error = check(bad).err().unwrap_or_else(|| panic!("accepted {bad}"));
        assert!(error.to_string().contains("twice"), "{error} for {bad}");
    }
    for (source, count) in [
        ("modify delete id -3 every dt fs\nrun dt fs", 1),
        (
            "modify delete id id(0) every dt fs\nrun dt fs\nrun dt fs",
            2,
        ),
        (
            "let n = 1\nmodify delete id -3 every dt fs\nfor i in 0..2 {run n steps\nlet n = 0}",
            1,
        ),
        (
            "let n = 2\nif atoms > 0 {let n = 1}\nmodify delete id -3 every dt fs\nrun n steps",
            1,
        ),
    ] {
        let run = check(source)
            .unwrap()
            .execute(primary(), 1, std::io::sink())
            .unwrap();
        assert_eq!(run.simulation.statistics().particle_edits, count);
    }
    let live = check("modify delete id -3 every dt fs\nrun atoms steps").unwrap();
    live.check(primary(), 1).unwrap();
    assert!(live.execute(primary(), 1, std::io::sink()).is_err());
}

#[test]
fn invalid_setup_arithmetic_has_a_location_and_respects_short_circuiting() {
    let check = |text: &str| Protocol::from_spec(spec(), text, "deadline.rmd");
    for (line, message) in [
        (
            "modify delete id -3 every (d / (dt - d)) fs",
            "division by zero",
        ),
        ("run max(0, sqrt(-dt)) fs", "non-finite"),
        ("let n = 1 % (dt - d)", "division by zero"),
    ] {
        let error = check(&format!("let d = dt\n{line}"))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("deadline.rmd:2:"), "{error}");
        assert!(error.contains(message), "{error}");
    }
    for lhs in ["dt > 0", "atoms > 0"] {
        let text = format!("run (({lhs}) or (dt / (dt - dt))) steps");
        let p = check(&text).unwrap();
        for backend in backends() {
            let run = p.execute(backend, 1, std::io::sink()).unwrap();
            assert_eq!(run.simulation.step(), 1);
        }
    }
}

#[test]
fn fixed_deletions_also_conflict_across_first_firings() {
    let mut setup = spec();
    setup.system = setup.system.replicate([3, 1, 1]).unwrap();
    let check = |body: &str| Protocol::from_spec(setup.clone(), body, "first.rmd");
    // Two first firings can conflict. Report the second registration to
    // fire, including the nominal order within one completed step.
    for (body, line) in [
        (
            "for i in 2..4 {\nmodify delete id -3 every i steps\n}\nrun 3 steps",
            2,
        ),
        (
            "for i in 1000000000..2 by -1 {\nmodify delete id -3 every i steps\n}\nrun 4 steps",
            2,
        ),
        (
            "modify delete id -3 every 3 steps\nfor j in 1..2 {run 1 step\nmodify delete id (-3*j) every 1.5 fs}\nrun 2 steps",
            1,
        ),
        (
            "modify delete id -3 every 2 steps\nfor i in 1..2 {\nmodify delete id -3 every i steps}\nrun 2 steps",
            1,
        ),
        (
            "modify delete id -3 every 2 steps\nfor i in 0..2 {run 1 step}\nmodify delete id -3",
            3,
        ),
        (
            "for i in 1..2 {modify delete id -3}\nmodify delete id -3 every 3 steps\nrun 3 steps",
            2,
        ),
        (
            "if atoms>0 {modify delete id -3 every 4 steps} else {modify delete id -3 every 3 steps}\nmodify delete id -3 every 5 steps\nrun 5 steps",
            2,
        ),
    ] {
        let err = check(body)
            .err()
            .unwrap_or_else(|| panic!("accepted {body}"));
        let location = format!("first.rmd:{line}:1: cannot delete the same ID -3 twice");
        assert!(err.to_string().contains(&location), "{body}: {err}");
    }
    for body in [
        "for i in 2..4 {modify delete id -3 every i steps}\nrun 2 steps",
        "for i in 2..4 {if i == 3 {break}\nmodify delete id -3 every i steps}\nrun 3 steps",
        "if atoms>0 {modify delete id -3 every 4 steps} else {modify delete id -3 every 3 steps}\nrun 4 steps",
        "if atoms<0 {modify delete id -3 every 3 steps}\nmodify delete id -3 every 4 steps\nrun 4 steps",
        "for i in 2..4 {modify delete id id(0) every i steps}\nrun 3 steps",
    ] {
        for backend in backends() {
            check(body)
                .unwrap()
                .execute(backend, 1, std::io::sink())
                .unwrap();
        }
    }
}

#[test]
fn deletion_deadlines_follow_loop_paths_and_captures() {
    let mut setup = spec();
    setup.system = setup.system.replicate([3, 1, 1]).unwrap();
    let check = |body: &str| Protocol::from_spec(setup.clone(), body, "loops.rmd");
    for tail in [
        "for i in 0..2 {run 1 step\ncontinue}",
        "for i in 1..3 {run i steps}",
        "for i in 1..3 {let n = i\nrun n steps\nif i==2 {break}}",
        "for i in 0..3 {for j in 0..4 {run 1 step\nbreak}\ncontinue}",
        "for i in 1..4 {if i == 2 {continue}\nrun 1 step}",
        "for i in 0..3 {run 1 step\nif atoms>0 {continue}\nrun 2 steps}",
        "for i in 0..9 {run 1 step\nbreak}\nrun 1 step",
        "while true {run 2 steps\nbreak}",
        "let k = 0\nwhile k < 2 {let k = k + 1\nrun 1 step\ncontinue}",
        "for i in 0..1000000000000 {run 1 step\ncontinue}",
    ] {
        let source = format!("modify delete id -3 every dt fs\n{tail}");
        let err = check(&source)
            .err()
            .unwrap_or_else(|| panic!("accepted {source}"));
        assert!(
            err.to_string()
                .contains("loops.rmd:1:1: cannot delete the same ID -3 twice"),
            "{source} {err}"
        );
    }
    for source in [
        "for i in 1..2 {let p = i*dt\nmodify delete id -3 every (p*1.5) fs\nlet p = 22}\nrun 1 step\nrun 2 steps",
        "for i in 0..3 {if i<2 {continue}\nmodify delete id -3 every 0.5 fs}\nrun 1 step",
        "for i in 1..3 {run i steps\nmodify delete id -3 every 1 step}",
        "for i in 1..1000 {let irrelevant = i}\nfor j in 1..3 {modify delete id -3 every j steps}\nrun 2 steps",
        "for i in 1000..=1 by -1 {modify delete id -3 every i steps}\nrun 2 steps",
        "let p = 1\nfor i in 1..1000 {let p = i}\nmodify delete id -3 every p steps\nrun 1998 steps",
        "for i in 1..1000 {let x = i}\nmodify delete id -3 every dt fs\nwhile true {run 2 steps\nbreak}",
        "modify delete id -3 every 250000250000 steps\nfor i in 1..=1000000 {run i steps}",
    ] {
        let err = check(source)
            .err()
            .unwrap_or_else(|| panic!("accepted {source}"));
        assert!(err.to_string().contains("twice"), "{err}");
    }
    for (body, edits) in [
        (
            "modify delete id -3 every 1 step\nfor i in 0..3 {run 1 step\nbreak\nrun 5 steps}",
            1,
        ),
        (
            "modify delete id -3 every 1 step\nfor i in 1..3 {if i==2 {continue}\nrun i steps}",
            1,
        ),
        (
            "modify delete id -3 every 1 step\nfor i in 0..8 {run 1 step\nif atoms>0 {break}}",
            1,
        ),
        (
            "for i in 0..3 {continue\nmodify delete id -3 every 1 step}\nrun 4 steps",
            0,
        ),
        (
            "for i in 1..3 {run 3 steps\nif i==2 {modify delete id -3 every i steps}}\nrun 2 steps",
            1,
        ),
        (
            "for i in 1..2 {let p = i*1.5\nmodify delete id -3 every p fs\nlet p = 0.25}\nrun 2 steps",
            1,
        ),
        (
            "for i in 0..0 {modify delete id -3 every 1 step}\nrun 2 steps",
            0,
        ),
        (
            "let p = 1\nfor i in 1..1000 {let p = i}\nmodify delete id -3 every p steps\nrun 1997 steps",
            1,
        ),
        (
            "let p = 10\nfor i in 1000..=1 by -1 {if i == 500 {break}\nlet p = i}\nmodify delete id -3 every p steps\nrun 2 steps",
            0,
        ),
        (
            "modify delete id id(0) every dt fs\nfor i in 1..3 {run i steps\ncontinue}",
            3,
        ),
    ] {
        for backend in backends() {
            let program = check(body).unwrap();
            let out = program.execute(backend, 1, std::io::sink()).unwrap();
            assert_eq!(out.simulation.statistics().particle_edits, edits, "{body}");
        }
    }
}

#[test]
fn guarded_run_lengths_follow_the_index_progression() {
    // The conflict is in the middle, arbitrarily far from either endpoint.
    // The guard can also miss, skip an index or refer to changing state.
    let check = |body: &str| {
        let source = format!("modify delete id -3 every 1 step\n{body}");
        Protocol::from_spec(spec(), &source, "guard.rmd")
    };
    for body in [
        "for i in 0..1000000000000 {if i == 999000 {run 2 steps}}",
        "let k = 3333\nfor i in 9999..0 by -3 {if k == i {run 2 steps}}",
        "for i in 0..1000 {if i >= 442 {if 443 >= i {run 1 step}}}",
        "for i in 0..1000 {if i == 555 {run abs(i - 557) steps}}",
        "for i in 1000..0 by -2 {if 556 == i {run ((558 - i) * dt) fs}}",
        "for i in 0..1000 {if i == 555 {run (1 + (i == 555 or x(-71))) steps}}",
        "for i in 0..1000 {if i != 222 {run 0 steps} else {run i steps}}",
        "for i in 0..1000 {if i < 2 {run 1 step} else {run 0 steps}}",
    ] {
        let err = check(body)
            .err()
            .unwrap_or_else(|| panic!("accepted {body}"));
        assert!(
            err.to_string().contains("guard.rmd:1:1: cannot delete"),
            "{err}"
        );
    }
    for body in [
        "for i in 0..1000 by 2 {if i == 451 {run 2 steps}}",
        "for i in 999..0 by -3 {if i == 500 {run 2 steps}}",
        "for i in 0..1000 {if i >= 442 {if 443 > i {run 1 step}}}",
        "for i in 0..1000 {if i == 555 {run (556 - i) steps}}",
        "for i in 0..1000 {if i == 555 {run ((556 - i) * dt) fs}}",
        "for i in 0..1000 {if i == 555 {run (step + i - 555) steps}}",
        "for i in 0..1000 {if i != 500 {continue}\nrun 1 step}",
        "for i in 0..1000 {if i == 500 {break}\nif i == 501 {run 2 steps}}",
        "for i in 0..1000 {if i == step {run 0 steps}}",
    ] {
        check(body).unwrap_or_else(|e| panic!("{body}: {e}"));
    }
}

#[test]
fn deletion_identity_follows_values_not_variable_names() {
    let mut setup = spec();
    setup.system = setup.system.replicate([3, 1, 1]).unwrap();
    let check = |body: &str| {
        Protocol::from_spec(
            setup.clone(),
            &format!("let v = id(0)\n{body}"),
            "capture.rmd",
        )
    };
    for (body, line) in [
        (
            "let copy = v\nmodify delete id copy every 3 steps\nlet copy = id(1)\nmodify delete id v every 2 steps\nrun 1 step\nrun 2 steps",
            3,
        ),
        (
            "modify delete id v every 1.8 fs\nmodify delete id v every 1.6 fs\nrun 2 steps",
            2,
        ),
        (
            "let copy = v\nmodify delete id v\nmodify delete id copy every 2 steps\nrun 2 steps",
            4,
        ),
        (
            "modify delete id v every 2 steps\nrun 2 steps\nmodify delete id v",
            4,
        ),
        (
            "if step {let v = id(1)}\nmodify delete id v every 2 steps\nmodify delete id v every 3 steps\nrun 3 steps",
            4,
        ),
        (
            "if atoms {modify delete id v every 2 steps} else {modify delete id v every 3 steps}\nmodify delete id v every 3 steps\nrun 3 steps",
            3,
        ),
        (
            "for j in 2..4 {\nmodify delete id v every j steps\ncontinue\n}\nrun 3 steps",
            3,
        ),
        (
            "for j in 1000000000..2 by -1 {\nmodify delete id v every j steps\n}\nrun 4 steps",
            3,
        ),
        (
            "let flag = dt > 0\nmodify delete id (flag or id(0)) every 1 step\nrun 2 steps",
            3,
        ),
        (
            "modify delete id ((dt < 0 and step) + v) every 1 step\nrun 2 steps",
            2,
        ),
    ] {
        let err = check(body)
            .err()
            .unwrap_or_else(|| panic!("accepted {body}"));
        assert!(
            err.to_string()
                .contains(&format!("capture.rmd:{line}:1: cannot delete the same ")),
            "{body}: {err}"
        );
    }
    for (body, edits) in [
        (
            "modify delete id v every 2 steps\nlet v = id(1)\nmodify delete id v every 3 steps\nrun 3 steps",
            2,
        ),
        (
            "let other = id(1)\nmodify delete id v every 2 steps\nmodify delete id other every 3 steps\nrun 3 steps",
            2,
        ),
        (
            "modify delete id v every 2 steps\nif atoms {let v = id(1)}\nmodify delete id v every 3 steps\nrun 3 steps",
            2,
        ),
        (
            "modify delete id v every 2 steps\nmodify delete id v every 3 steps\nrun 2 steps",
            1,
        ),
        (
            "for j in 2..4 {let v = id(j)\nmodify delete id v every j steps}\nrun 3 steps",
            2,
        ),
        ("for j in 0..2 {let v = id(0)\nmodify delete id v}", 2),
        (
            "if step {modify delete id v every 2 steps}\nmodify delete id v every 3 steps\nrun 3 steps",
            1,
        ),
        ("modify delete id id(0) every 1 step\nrun 2 steps", 2),
    ] {
        for backend in backends() {
            let p = check(body).unwrap_or_else(|e| panic!("{body}: {e}"));
            let run = p.execute(backend, 1, std::io::sink()).unwrap();
            assert_eq!(run.simulation.statistics().particle_edits, edits, "{body}");
        }
    }
}

#[test]
fn composed_captures_follow_immutable_operands() {
    let mut setup = spec();
    setup.system = setup.system.replicate([3, 1, 1]).unwrap();
    setup.system.ids = (1..=6).collect();
    let check = |body: &str| {
        Protocol::from_spec(
            setup.clone(),
            &format!("let v = id(0)\n{body}\nrun 3 steps"),
            "expression.rmd",
        )
    };
    for (body, line) in [
        (
            "let p = abs(dt + 1)\nmodify delete id (v + p) every 2 steps\nmodify delete id (v + abs(dt + 1)) every 3 steps",
            4,
        ),
        (
            "let p = dt > 0 or id(1234)\nmodify delete id (v + p) every 2 steps\nmodify delete id (v + (dt > 0 or id(1234))) every 3 steps",
            4,
        ),
        (
            "let copy = v + 1\nmodify delete id copy every 2 steps\nmodify delete id (v + 1) every 3 steps",
            4,
        ),
        (
            "let alias = v\nmodify delete id min(abs(v + 1), 6) every 2 steps\nmodify delete id min(abs(alias + 1), 6) every 3 steps",
            4,
        ),
        (
            "modify delete id (v + (dt > 0 or step)) every 2 steps\nmodify delete id (v + 1) every 3 steps",
            3,
        ),
        (
            "if step {modify delete id (v + 1) every 1.8 fs} else {modify delete id (v + 1) every 2 steps}\nmodify delete id (v + 1) every 3 steps",
            3,
        ),
        (
            "for j in 2..4 {\nmodify delete id (v + 1) every j steps\n}",
            3,
        ),
        (
            "modify delete id (v + 1)\nmodify delete id (v + 1) every 3 steps",
            3,
        ),
    ] {
        let err = check(body)
            .err()
            .unwrap_or_else(|| panic!("accepted {body}"));
        assert!(
            err.to_string().contains(&format!(
                "expression.rmd:{line}:1: cannot delete the same captured ID twice"
            )),
            "{body}: {err}"
        );
    }

    for body in [
        "modify delete id (v + 1) every 2 steps\nlet v = id(1)\nmodify delete id (v + 1) every 3 steps",
        "modify delete id abs(id(0)) every 2 steps\nmodify delete id abs(id(0)) every 3 steps",
        "for j in 2..4 {modify delete id (v + j) every j steps}",
        // Adding one to 2^53 changes the integer but rounds back in binary64.
        "let k = 9007199254740992\nmodify delete id (k + v - k + 2) every 2 steps\nlet k = 9007199254740992.0\nmodify delete id (k + v - k + 2) every 3 steps",
    ] {
        let program = check(body).unwrap_or_else(|e| panic!("{body}: {e}"));
        for backend in backends() {
            let run = program.execute(backend, 1, std::io::sink()).unwrap();
            assert_eq!(run.simulation.statistics().particle_edits, 2, "{body}");
        }
    }
}

#[test]
fn deletion_joins_distinguish_id_equality_from_operand_equality() {
    let mut setup = spec();
    setup.system = setup.system.replicate([3, 1, 1]).unwrap();
    setup.system.ids = (1..=6).collect();
    let check = |bindings: &str, a: &str, b: &str| {
        Protocol::from_spec(
            setup.clone(),
            &format!(
                "let v = id(0)\n{bindings}\nlet k = 9007199254740992\n\
                 modify delete id {a} every 2 steps\nmodify delete id {b} every 3 steps\nrun 3 steps"
            ),
            "join.rmd",
        )
    };
    for bindings in [
        "let a = 1\nlet b = 1.0\nif step {let a = v\nlet b = v}",
        "let a = v\nlet b = v\nif atoms {let a = 1\nlet b = 1.0}",
    ] {
        // On both incoming paths a and b denote the same ID. Only one
        // path preserves their types. At step zero, a is the integer 1
        // and b the real 1.0, so cancellation at 2^53 selects 3 and 2.
        let p = check(bindings, "(k + a - k + 2)", "(k + b - k + 2)").unwrap();
        for backend in backends() {
            let run = p.execute(backend, 1, std::io::sink()).unwrap();
            assert_eq!(run.simulation.system().ids, [1, 4, 5, 6], "{backend:?}");
        }
        let err = check(bindings, "a", "b").err().unwrap();
        assert!(
            err.to_string()
                .contains("cannot delete the same captured ID twice")
        );
    }

    // Copies made after a join share their operand type even when the
    // compiler only knows the integer ID at that point.
    let err = check(
        "let a = 1\nif step {let a = 1.0}\nlet b = a",
        "(v + a)",
        "(v + b)",
    )
    .err()
    .unwrap();
    assert!(
        err.to_string()
            .contains("cannot delete the same captured ID twice")
    );
}

#[test]
fn captured_fractional_deadlines_match_half_step_enumeration() {
    // Clock ticks are half steps. Count firings independently of Period,
    // with an assignment between registrations and a split final run.
    let mut setup = spec();
    setup.system = setup.system.replicate([3, 1, 1]).unwrap();
    for a in 1..=8 {
        for b in 1..=8 {
            for gap in 0..=3 {
                for tail in 0..=5 {
                    for same in [false, true] {
                        let assignment = if same { "original" } else { "id(1)" };
                        let body = format!(
                            "let original = id(0)\nlet v = original\nmodify delete id v every {} fs\nrun {gap} steps\nlet v = {assignment}\nmodify delete id v every {} fs\nrun {} steps\nrun {} steps",
                            0.5 * a as f64,
                            0.5 * b as f64,
                            tail / 2,
                            tail - tail / 2
                        );
                        let first = 2 * (gap + tail) / a;
                        let second = 2 * tail / b;
                        let conflict = first > 1 || second > 1 || (same && first + second > 1);
                        let result = Protocol::from_spec(setup.clone(), &body, "ticks.rmd");
                        assert_eq!(result.is_err(), conflict, "{body}");
                        if let Err(e) = result {
                            assert!(e.to_string().contains("twice"), "{body}: {e}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn live_hypot_distinguishes_the_last_finite_result_from_overflow() {
    // At x = MAX - one ulp, the two adjacent y values straddle
    // x² + y² = (2^1024 - 2^970)², the half-ulp overflow boundary.
    let x = f64::MAX.next_down();
    let y = f64::from_bits(0x7e53_988e_1409_212e);
    let max = f64::MAX;
    let small = f64::from_bits(1);
    let input = format!(
        "output print (hypot(-{max:e}, dt)) (hypot(dt * {small:e}, {max:e})) \
         (hypot(dt * {x:e}, {y:e})) (hypot(-{y:e}, dt * {x:e}))\n\
         output print step (hypot(dt * {x:e}, {:e}))",
        y.next_up()
    );
    let p = Protocol::from_spec(spec(), &input, "limit.rmd").unwrap();
    for backend in backends() {
        let mut text = Vec::new();
        let error = p.execute(backend, 1, &mut text).err().unwrap().to_string();
        assert!(
            error.starts_with("limit.rmd:2:1:") && error.contains("non-finite expression"),
            "{backend:?}: {error}"
        );
        assert_eq!(text, format!("{max} {max} {max} {max}\n").as_bytes());
    }
}

#[test]
fn live_hypot_rounds_high_midpoints_to_even_in_both_directions() {
    // Scale a 5:12:13 triangle by an odd number of half ulps. Its exact
    // length falls halfway between two results in the highest binade.
    let half_ulp = f64::from_bits((970 + 1023) << 52);
    for k in [(1_u64 << 50) + 1, (1_u64 << 50) + 3] {
        let x = (12 * k) as f64 * half_ulp;
        let y = (5 * k) as f64 * half_ulp;
        let below = (13 * k - 1) as f64 * half_ulp;
        let above = below.next_up();
        let even = if below.to_bits() & 1 == 0 {
            below
        } else {
            above
        };
        let source = format!(
            "output print (hypot({x:e} * dt, {:e})) (hypot({x:e} * dt, {y:e})) \
             (hypot({x:e} * dt, {:e}))",
            y.next_down(),
            y.next_up()
        );
        let p = Protocol::from_spec(spec(), &source, "tie.rmd").unwrap();
        for backend in backends() {
            let mut out = Vec::new();
            p.execute(backend, 1, &mut out).unwrap();
            assert_eq!(out, format!("{below} {even} {above}\n").as_bytes());
        }
    }
}

#[test]
fn live_signed_integer_division_products_and_real_conversion() {
    // All values depend on live state, including both 64-bit limbs of wide.
    let (_, text) = script(
        "
        let a = id(1)
        let wide = a * a
        let one = a - 9007199254740992
        let big = 170141183460469231731687303715884105726 + one
        output print wide (wide/a) (wide%a) (-wide%97) (wide%97)
        output print (wide > 81129638414606699710187514626048.0) (a > 9007199254740992.0)
        output print (-big) (big % wide) (big % -wide) (wide + 0.0)
        output print (one or big*2) (step and id(99)) (one and a)
    ",
    );
    let a = 9007199254740993_i128;
    let wide = a * a;
    let big = i128::MAX;
    let rem = big % wide;
    let cmp = u8::from(wide > 81129638414606699710187514626048_i128);
    assert_eq!(
        text,
        format!(
            "{wide} {a} 0 {} {}\n{cmp} 1\n-{} {rem} {rem} {}\n1 0 1\n",
            -wide % 97,
            wide % 97,
            big,
            wide as f64
        )
    );
    let p = Protocol::from_spec(spec(), "let a = id(1)\noutput print (a*a*a)", "wide.rmd").unwrap();
    let err = p
        .execute(primary(), 1, std::io::sink())
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("integer expression overflow"), "{err}");
}

#[test]
fn output_only_execution_preserves_resident_readings_needed_for_continuation() {
    let source = "
        system xyz argon-fcc.xyz repeat 2 2 2 temperature 35 K seed 4815
        potential lj epsilon 0.01032 eV sigma 3.405 A cutoff 8.5 A
        timestep 1 fs
        compute rdf bins 4096 cutoff 8 A as g
        compute value temperature as t
        ensemble nhc temperature (t + g[0] + 0.1 * step) K tau 100 fs
        output print step t temperature every 3 steps
        run 7 steps";
    let p = Protocol::compile(source, "examples/live.rmd").unwrap();
    for b in common::backends() {
        let mut a = Vec::new();
        let mut c = Vec::new();
        let mut original = p.execute(b, 1, &mut a).unwrap();
        let mut silent = p.run(b, 1, &mut c).unwrap();
        assert_eq!(a, c);
        assert!(original.readings.contains_key("g"));
        original.simulation.advance(20).unwrap();
        silent.advance(20).unwrap();
        assert_eq!(original.simulation.system(), silent.system());
        assert_eq!(original.simulation.forces(), silent.forces());
    }
}

#[test]
fn silent_samples_are_visible_to_later_consumers_across_edits_and_switches() {
    let source = "
        group dynamic all_ar element Ar
        compute value temperature group all_ar as instant every 1 step
        compute msd group all_ar as d every 1 step
        compute diffusion select speed >= 0 A/fs as diff every 2 steps
        compute rdf cutoff 8 A bins 40 group all_ar as g every 1 step
        compute viscosity temperature 30 K as stress every 3 steps
        compute viscosity temperature 30 K group all_ar as shear every 1 step
        compute value (pressure + total) group all_ar as isolated every 1 step
        compute value (d / (6*d.lag) + g[15] + instant + shear + isolated) as live every 1 step
        ensemble svr temperature (30 + (live.samples and live>28)) K tau 80 fs seed 123
        run 13 steps
        modify insert Ar at 10 5 5 A
        run 9 steps
        ensemble nhc temperature (31 + (live>27)) K tau 100 fs
        modify delete id -3
        run 79 steps
    ";
    for backend in backends() {
        let run = |prefix: &str| {
            Protocol::from_spec(spec(), &format!("{prefix}\n{source}"), "stream.rmd")
                .unwrap()
                .execute(backend, common::workers_for(backend, 2), std::io::sink())
                .unwrap()
        };
        let silent = run("");
        let observed = run("output print step every 1 step");
        assert_eq!(silent.readings["d"].samples, 101);
        assert_eq!(silent.readings["stress"].samples, 33);
        assert_eq!(silent.readings["diff"].samples, 50);
        assert_eq!(silent.readings, observed.readings);
        assert_eq!(silent.simulation.system(), observed.simulation.system());
        assert_eq!(silent.simulation.forces(), observed.simulation.forces());
        assert_eq!(silent.simulation.statistics().force_evaluations, 104);
    }
}

#[test]
fn first_failed_silent_sample_keeps_its_registration_and_stops_before_output() {
    for backend in backends() {
        for (operation, reason) in [
            (
                "compute value (step < 5 or x(-784)) as bad",
                "no atom with ID -784",
            ),
            ("compute msd select id < (2-step) as bad", "empty group"),
            (
                "compute value (step < 5 or potential) select element Ne as bad",
                "empty group",
            ),
            (
                "compute viscosity temperature 30 K select id < (2-step) as bad",
                "empty group",
            ),
            (
                "compute rdf bins 1 cutoff 2 A select id > (step - 9) as bad",
                "at least two atoms",
            ),
        ] {
            let source = format!(
                "compute value temperature as t every 1 step\n{operation} every 1 step\ncompute value (step < 7 or x(0)) as late every 1 step\noutput print step every 20 steps\nrun 50 steps"
            );
            let mut out = Vec::new();
            let error = Protocol::from_spec(spec(), &source, "failed.rmd")
                .unwrap()
                .execute(backend, common::workers_for(backend, 2), &mut out)
                .err()
                .unwrap()
                .to_string();
            assert!(out.is_empty());
            assert!(error.contains("2:1:") && error.contains(reason), "{error}");
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_repeated_samples_follow_controller_changes_and_edits() {
    let Some(backend) = common::required_cuda() else {
        return;
    };
    let backend = common::single_device(backend);
    // The second registration shares the last step of a batch. Keep
    // the same first registration through irregular boundaries, feedback,
    // an edit and a change of integrator. An earlier output on every
    // step forces independent observation of the same trajectory.
    let run = |prefix: &str| {
        let source = format!(
            "{prefix}
            compute value temperature as live every 1 step
            compute value live.samples as seen every 80 steps
            ensemble svr temperature (30 + (live.samples and live > 28)) K tau 80 fs seed 123
            run 179 steps
            run 103 steps
            modify insert Ar at 10 5 5 A
            run 167 steps
            ensemble nhc temperature (31 + (live > 27)) K tau 100 fs
            run 189 steps
            modify delete id -3
            run 175 steps
            ensemble nve
            run 177 steps"
        );
        Protocol::from_spec(spec(), &source, "repeat.rmd")
            .unwrap()
            .execute(backend, 1, std::io::sink())
            .unwrap()
    };
    let queued = run("");
    let separate = run("output print step every 1 step");
    assert_eq!(queued.readings["live"].samples, 990);
    assert_eq!(queued.readings["seen"].samples, 12);
    assert_eq!(queued.readings["seen"].values, [960.]);
    assert_eq!(queued.readings, separate.readings);
    assert_eq!(queued.simulation.system(), separate.simulation.system());
    assert_eq!(queued.simulation.forces(), separate.simulation.forces());
    assert_eq!(queued.simulation.statistics().force_evaluations, 993);

    let mut out = Vec::new();
    let error = Protocol::from_spec(
        spec(),
        "compute value (step < 69 or x(-784)) as bad every 1 step
        output print step bad every 128 steps
        run 257 steps",
        "repeat-error.rmd",
    )
    .unwrap()
    .execute(backend, 1, &mut out)
    .err()
    .unwrap()
    .to_string();
    assert!(
        error.contains("1:1:") && error.contains("no atom with ID -784"),
        "{error}"
    );
    assert!(out.is_empty());
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_scalar_ranges_keep_the_first_error_and_last_complete_row() {
    let Some(backend) = common::required_cuda() else {
        return;
    };
    // Both lookups are lazy on the first step. On the second they
    // straddle multiple warp loads. The later one must leave the
    // failing operand and the status at the end of the row intact.
    let middle = ["step"; 37].join(" + ");
    let value = format!("(step < 2 or x(-784)) + ({middle}) + (step < 2 or x(-901))");
    for (source, expected) in [
        (
            format!("output print id(1) ({value}) step every 1 step"),
            "9007199254740993 39 1\n",
        ),
        (
            format!(
                "compute value ({value}) as reading every 1 step\noutput print step every 20 steps"
            ),
            "",
        ),
    ] {
        let mut out = Vec::new();
        let error = Protocol::from_spec(spec(), &format!("{source}\nrun 50 steps"), "first.rmd")
            .unwrap()
            .execute(backend, 1, &mut out)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("no atom with ID -784"), "{error}");
        assert_eq!(String::from_utf8(out).unwrap(), expected);
    }
}
