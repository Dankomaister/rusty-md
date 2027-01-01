mod common;
use rusty_md::{Atom, Backend, Ensemble, Initialization, Nep4, Sampling, SimulationSpec, System};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("rusty-md-cli-{}-{id}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rusty-md"))
        .args(args)
        .output()
        .unwrap()
}

fn test_backend() -> Backend {
    common::required_cuda().unwrap_or(Backend::Portable)
}
fn configurations() -> Vec<Backend> {
    common::required_cuda().map_or_else(|| vec![Backend::Portable, Backend::Avx512], |b| vec![b])
}
fn run(backend: Backend, path: &str, workers: usize, check: bool) -> Output {
    let count = workers.to_string();
    let devices;
    let mut args = match backend {
        Backend::Cuda(ids) => {
            devices = ids
                .ordinals()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",");
            vec!["--backend", "cuda", "--devices", &devices, path]
        }
        Backend::Portable => vec!["--workers", &count, path, "--backend", "portable"],
        Backend::Avx512 => vec!["--workers", &count, path, "--backend", "avx512"],
    };
    if check {
        args.push("--check");
    }
    cli(&args)
}

fn error(out: Output, fragment: &str) {
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains(fragment),
        "expected {fragment:?} in {stderr:?}"
    );
}

#[test]
fn explicit_backend_and_nonzero_exit() {
    error(cli(&["no-file"]), "missing --backend");
    error(
        cli(&["--backend", "auto", "no-file"]),
        "unsupported backend",
    );
    error(
        cli(&["--backend", "portable", "--backend", "avx512", "no-file"]),
        "duplicate --backend",
    );
    error(
        cli(&["--backend", "portable", "--workers", "0", "no-file"]),
        "--workers",
    );
    error(cli(&["--backend", "portable"]), "missing input file");
    assert!(cli(&["--help"]).status.success());
    let version = cli(&["--version"]);
    assert_eq!(
        String::from_utf8(version.stdout).unwrap().trim(),
        format!("rusty-md {}", env!("CARGO_PKG_VERSION"))
    );
}

const SETUP: &str = r#"
system xyz "seed #1.xyz" temperature 8 K seed 18446744073709551615
potential lj sigma 3.405 A cutoff 8.5 A epsilon 10.32 meV
timestep 0.0005 ps
ensemble nvt svr seed 9223372036854775809 temperature 8 K tau 10 fs
"#;

fn make_input(dir: &Directory, body: &str) -> String {
    let path = dir.0.join("hello world.rmd");
    fs::write(dir.0.join("seed #1.xyz"),"2\nLattice=\"30 0 0 0 30 0 0 0 30\" Properties=id:I:1:species:S:1:pos:R:3\n-15 Ar 1 1 1\n91 Ar 5 1 1\n").unwrap();
    fs::write(&path, format!("{SETUP}{body}")).unwrap();
    path.to_str().unwrap().into()
}

#[test]
fn quoted_paths_comments_and_multiframe_xyz_run_from_another_directory() {
    for backend in configurations() {
        let dir = Directory::new();
        let path = make_input(
            &dir,
            r#"
output xyz "path with #.xyz"   # the comment starts outside the string
modify insert Ar at (5 + step * 2) 1 1 Å every 1 fs
output xyz to "path with #.xyz" every 2 steps
output thermo to observations.txt every 2 steps
run 1 step
run 1.5 fs
modify delete id -15
output xyz "path with #.xyz"
output print "done # { \"quoted\" }" step time atoms last_id
"#,
        );
        let xyz = dir.0.join("path with #.xyz");
        let check = run(backend, &path, 2, true);
        if backend == Backend::Avx512 && !backend.is_available() {
            let message = if cfg!(target_arch = "x86_64") {
                "AVX-512 unavailable on this CPU or OS"
            } else {
                "AVX-512 requires x86-64"
            };
            for result in [check, run(backend, &path, 2, false)] {
                assert!(result.stdout.is_empty());
                error(result, message);
                assert!(!xyz.exists());
                assert!(!dir.0.join("observations.txt").exists());
            }
            continue;
        }
        assert!(check.status.success(), "{:?}", check);
        assert!(!xyz.exists());
        let out = run(backend, &path, 2, false);
        assert!(out.status.success(), "{:?}", out);
        assert_eq!(out.stdout, b"done # { \"quoted\" } 4 2 3 93\n");
        assert_eq!(
            fs::read_to_string(dir.0.join("observations.txt"))
                .unwrap()
                .lines()
                .count(),
            2
        );
        let frames = fs::read_to_string(xyz).unwrap();
        let mut lines = frames.lines();
        for (step, ids) in [
            (0, vec![-15, 91]),
            (2, vec![-15, 91, 92]),
            (4, vec![-15, 91, 92, 93]),
            (4, vec![91, 92, 93]),
        ] {
            let frame = lines
                .by_ref()
                .take(ids.len() + 2)
                .collect::<Vec<_>>()
                .join("\n");
            let header = frame.lines().nth(1).unwrap();
            assert!(header.contains("id:I:1"));
            assert!(header.contains(&format!("Step={step} Time={}", step / 2)));
            assert_eq!(System::parse_xyz(&frame).unwrap().ids, ids);
        }
        assert!(lines.next().is_none());
    }
}

#[test]
fn preflight_does_not_truncate_output_or_run_earlier_commands_on_static_errors() {
    let dir = Directory::new();
    let output = dir.0.join("saved.txt");
    fs::write(&output, "previous data").unwrap();
    for (body, message) in [
        (
            "output thermo to saved.txt\nrun 500 steps\nif false {unknown thing}",
            "hello world.rmd:8:",
        ),
        ("output xyz to \"seed #1.xyz\"", "overwrite input"),
        ("output thermo to \"hello world.rmd\"", "overwrite input"),
        (
            "output thermo to saved.txt\noutput xyz to saved.txt",
            "cannot mix",
        ),
        (
            "output thermo to saved.txt\nrun 1 steps\nmodify insert Qq at 0 0 0 A",
            "unknown element",
        ),
        (
            "output thermo to saved.txt\nrun 1 steps\nlet x = sqrt(3, 5)",
            "arguments",
        ),
    ] {
        let path = make_input(&dir, body);
        let out = run(test_backend(), &path, 1, false);
        assert!(out.stdout.is_empty());
        error(out, message);
        assert_eq!(fs::read_to_string(&output).unwrap(), "previous data");
    }
}

#[test]
fn shipped_examples_run_unchanged_on_each_backend() {
    // Use the documented relative layout without touching the user's trajectory.
    let dir = Directory::new();
    for file in [
        "examples/fixed.rmd",
        "examples/growth.rmd",
        "examples/regions.rmd",
        "examples/argon-fcc.xyz",
        "tests/fixtures/synthetic/nep/FeC/nep.txt",
        "examples/iron.xyz",
    ] {
        let path = dir.0.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::copy(file, path).unwrap();
    }
    fs::create_dir(dir.0.join("target")).unwrap();
    for backend in common::backends() {
        let example = |file: &str| {
            let path = dir.0.join("examples").join(file);
            let out = run(backend, path.to_str().unwrap(), 4, false);
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap()
        };
        let thermo = example("fixed.rmd");
        let rows: Vec<_> = thermo.lines().skip(1).collect();
        assert_eq!(rows.len(), 5);
        for (i, row) in rows.iter().enumerate() {
            let fields: Vec<f64> = row.split_whitespace().map(|x| x.parse().unwrap()).collect();
            assert_eq!(fields[..3], [50. * i as f64, 50. * i as f64, 108.]);
            assert_eq!(fields[4] + fields[5], fields[6]);
        }
        let regions = example("regions.rmd");
        let mut observed = regions.lines().skip(1);
        for prefix in ["4 4 1 ", "8 4 2 ", "12 4 4 "] {
            let line = observed.next().unwrap();
            assert!(line.starts_with(prefix), "{line}");
            assert!(
                line.split_whitespace()
                    .last()
                    .unwrap()
                    .parse::<f64>()
                    .unwrap()
                    > 0.
            );
        }
        assert!(observed.next().is_none());
        let log = example("growth.rmd");
        let mut rows = log.lines().skip(1);
        let trajectory = fs::read_to_string(dir.0.join("target/growth.xyz")).unwrap();
        let growth = fs::read_to_string(dir.0.join("examples/growth.rmd")).unwrap();
        fs::write(
            dir.0.join("examples/verbose.rmd"),
            growth.replace("run 60 fs", "output print pressure every 1 step\nrun 60 fs"),
        )
        .unwrap();
        assert_eq!(example("verbose.rmd").lines().count(), 85);
        assert_eq!(
            trajectory,
            fs::read_to_string(dir.0.join("target/growth.xyz")).unwrap()
        );

        // Use the ordinary Rust API with an independent schedule and full
        // observations. Only the script splits the 20..40 interval at 30.
        let seed = System::read_xyz("examples/iron.xyz").unwrap();
        let initial = seed.positions.clone();
        let mut spec = SimulationSpec::new(
            seed,
            Nep4::read("tests/fixtures/synthetic/nep/FeC/nep.txt").unwrap(),
        );
        spec.dt = 2.;
        spec.skin = 1.;
        spec.ensemble = Ensemble::Svr {
            temperature: 300.,
            tau: 100.,
            seed: 7301,
        };
        let mut md = spec
            .start_with(
                backend,
                common::workers_for(backend, 4),
                Sampling::Full(1),
                Initialization {
                    repeats: None,
                    thermal: Some((300., 4815)),
                },
            )
            .unwrap();
        let mut lines = trajectory.lines();
        for (i, carbons) in [vec![], vec![91], vec![92], vec![92, 93], vec![93, 94]]
            .iter()
            .enumerate()
        {
            let count = 4 + carbons.len();
            let text = lines
                .by_ref()
                .take(count + 2)
                .collect::<Vec<_>>()
                .join("\n");
            let system = System::parse_xyz(&text).unwrap();
            assert_eq!(system.ids[..4], [0, 7, 31, 90]);
            assert_eq!(system.ids[4..], carbons[..]);
            assert!(system.species[4..].iter().all(|s| s == "C"));
            let step = i * 20;
            let time = step * 2;
            assert!(text.contains(&format!("Step={step} Time={time}")));
            if i > 0 {
                md.advance(20).unwrap();
                let [x, y] = [[8.75, 8.75], [11.25, 8.75], [8.75, 11.25], [11.25, 11.25]][i - 1];
                let mut carbon = Atom::new("C", [x, y, 13.]).unwrap();
                carbon.velocity[2] = -0.02;
                md.insert(carbon).unwrap();
                if step % 40 == 0 {
                    md.delete(90 + (step / 40) as i64).unwrap();
                }
                let row = rows.next().unwrap();
                assert!(row.starts_with(&format!("{step} {time} {count} {} ", 90 + i)));
                let observed: f64 = row.split_whitespace().last().unwrap().parse().unwrap();
                let expected = initial
                    .iter()
                    .flatten()
                    .zip(md.system().positions.iter().flatten())
                    .map(|(p, q)| (p - q).powi(2))
                    .sum::<f64>()
                    / 4.;
                assert!((observed - expected).abs() < 1e-14);
            }
            assert_eq!(system, *md.system());
        }
        assert!(lines.next().is_none());
        assert!(rows.next().is_none());
    }
}

#[test]
fn production_origin_and_temperature_example_outputs() {
    for backend in common::backends() {
        for (example, count) in [("production", 10), ("ramp", 24), ("sinusoid", 80)] {
            let path = format!("examples/{example}.rmd");
            let check = run(backend, &path, 1, true);
            assert!(check.status.success(), "{check:?}");
            let out = run(backend, &path, 2, false);
            assert!(out.status.success(), "{out:?}");
            let text = String::from_utf8(out.stdout).unwrap();
            assert_eq!(text.lines().count(), 1 + count);
            for line in text.lines().skip(1) {
                let v: Vec<_> = line
                    .split_whitespace()
                    .map(|x| x.parse::<f64>().unwrap())
                    .collect();
                assert!(v.iter().all(|x| x.is_finite()));
                if example == "production" {
                    assert_eq!(v[2], v[1] - 3000.);
                    assert!(v[3] > 0.);
                } else {
                    assert_eq!(v[1], v[0] - 1.);
                    let expected = if example == "ramp" {
                        300. + 1000. * (v[1] / 10000.).min(1.)
                    } else {
                        1300. + 100. * (std::f64::consts::TAU * v[1] / 10000.).sin()
                    };
                    assert!((v[2] - expected).abs() < 1e-10);
                    assert!(v[3] > 0.);
                }
            }
        }
    }
}

#[test]
fn neither_check_nor_execution_truncates_hard_linked_inputs_or_destinations() {
    for linked in ["initial.xyz", "nep.txt", "protocol.rmd", "first.txt"] {
        let dir = Directory::new();
        let base = &dir.0;
        fs::copy("tests/fixtures/angular/model.xyz", base.join("initial.xyz")).unwrap();
        fs::copy("tests/fixtures/angular/nep.txt", base.join("nep.txt")).unwrap();
        fs::write(base.join("first.txt"), "keep preceding output").unwrap();
        let source = base.join("protocol.rmd");
        fs::write(&source,"system initial.xyz\npotential nep4 nep.txt\noutput print 2 to first.txt\nrun 1 step\noutput print 3 to alias.txt\n").unwrap();
        fs::hard_link(base.join(linked), base.join("alias.txt")).unwrap();
        let names = [
            "initial.xyz",
            "nep.txt",
            "protocol.rmd",
            "first.txt",
            "alias.txt",
        ];
        let snapshot = || names.map(|name| fs::read(base.join(name)).unwrap());
        let before = snapshot();
        for check in [true, false] {
            let out = run(test_backend(), source.to_str().unwrap(), 1, check);
            assert_eq!(snapshot(), before, "linked to {linked}, check {check}");
            error(
                out,
                if linked == "first.txt" {
                    "conflicting outputs"
                } else {
                    "overwrite input"
                },
            );
        }
    }
}

#[test]
fn recheck_identity_on_execution_and_on_the_opened_handle() {
    use rusty_md::Protocol;
    use std::io::{self, Write};
    struct LinkOnWrite<'a>(&'a Directory, bool);
    impl Write for LinkOnWrite<'_> {
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            if !self.1 {
                self.1 = true;
                let dir = &self.0.0;
                fs::hard_link(dir.join("seed #1.xyz"), dir.join("late.txt"))?;
            }
            Ok(data.len())
        }
    }
    let dir = Directory::new();
    let path = make_input(&dir, "output print 10\noutput print 11 to late.txt\n");
    let protocol = Protocol::read(path).unwrap();
    let input = dir.0.join("seed #1.xyz");
    let alias = dir.0.join("late.txt");
    let before = fs::read(&input).unwrap();
    fs::hard_link(&input, &alias).unwrap();
    assert!(protocol.check(test_backend(), 1).is_err());
    let mut out = Vec::new();
    assert!(protocol.execute(test_backend(), 1, &mut out).is_err());
    assert!(out.is_empty());
    assert_eq!(fs::read(&input).unwrap(), before);
    fs::remove_file(alias).unwrap();
    protocol.check(test_backend(), 1).unwrap();
    let error = protocol
        .execute(test_backend(), 1, LinkOnWrite(&dir, false))
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("overwrite input"), "{error}");
    assert_eq!(fs::read(input).unwrap(), before);
}

#[test]
fn recurring_delete_rejected_before_output_with_location_and_no_truncation() {
    let dir = Directory::new();
    let script = dir.0.join("delete.rmd");
    let output = dir.0.join("saved.txt");
    fs::copy("examples/argon-fcc.xyz", dir.0.join("unit.xyz")).unwrap();
    fs::write(&output, "still here").unwrap();
    let prefix = "system unit.xyz repeat 3 3 3\npotential lj epsilon 0.01032 eV sigma 3.405 A cutoff 8.5 A\ntimestep 1 fs\noutput print 5 to saved.txt\n";
    for body in [
        "modify delete id 1 every dt fs\nrun 2 steps",
        "modify delete id 1 every (dt / 1000) ps\nrun dt fs\nrun dt fs",
        "modify delete id 1 every (max(dt, sqrt(dt * dt))) fs\nrun (2 * dt) fs",
        "modify delete id 1 every (skin / skin) steps\nrun (2 * volume / volume) steps",
        "modify delete id 1 every 1 step\nrun 2 steps",
        "modify delete id 1 every 1 step\nrun 1 step\nrun 0 steps\nensemble nve\nrun 1 step",
        "modify delete id 1 every 0.5 fs\nrun 1 step",
        "modify delete id 1 every 1.5 fs\nrun 2 steps\nif atoms > 3 { run 1 step } else { run 2 steps }",
        "modify delete id 1 every 5000000 steps\nfor i in 1..=10000000 { run 1 step }",
    ] {
        fs::write(&script, format!("{prefix}{body}")).unwrap();
        for check in [true, false] {
            let out = run(test_backend(), script.to_str().unwrap(), 1, check);
            assert!(out.stdout.is_empty());
            error(out, "delete.rmd:5:1: cannot delete the same ID 1 twice");
            assert_eq!(fs::read_to_string(&output).unwrap(), "still here");
        }
    }
}

#[test]
fn deletion_in_loops_fails_at_registration_before_any_output() {
    let dir = Directory::new();
    let script = dir.0.join("loop.rmd");
    let existing = dir.0.join("saved.txt");
    let new = dir.0.join("events.txt");
    fs::copy("examples/argon-fcc.xyz", dir.0.join("argon-fcc.xyz")).unwrap();
    let setup = include_str!("../examples/fixed.rmd")
        .split("output")
        .next()
        .unwrap();
    let prefix = format!(
        "{setup}output print step to saved.txt\noutput print step to events.txt every 1 step\n"
    );
    fs::write(&existing, "original").unwrap();
    for body in [
        "modify delete id 1 every dt fs\nfor i in 0..2 {\n run 1 step\n continue\n}",
        "modify delete id 1 every dt fs\nfor i in 1..3 {run i steps}",
        "for i in 1..2 {\n  modify delete id 1 every i steps\n}\nrun 2 steps",
        "for i in 2..=1 by -1 {\n let p = i * dt\n modify delete id 1 every p fs\n}\nrun 2 steps",
        "for i in 2..4 {\n  modify delete id 1 every i steps\n}\nrun 3 steps",
    ] {
        let source = format!("{prefix}{body}");
        let (row, line) = source
            .lines()
            .enumerate()
            .find(|(_, l)| l.contains("modify"))
            .unwrap();
        let col = line.find("modify").unwrap();
        let expected = format!(
            "loop.rmd:{}:{}: cannot delete the same ID 1 twice",
            row + 1,
            col + 1
        );
        fs::write(&script, source).unwrap();
        for cpu in common::backends() {
            for check in [true, false] {
                let out = run(cpu, script.to_str().unwrap(), 1, check);
                assert!(out.stdout.is_empty());
                error(out, &expected);
                assert_eq!(fs::read_to_string(&existing).unwrap(), "original");
                assert!(!new.exists());
            }
        }
    }
}

#[test]
fn failed_record_leaves_files_and_stdout_untouched() {
    for backend in common::backends() {
        let dir = Directory::new();
        let file = dir.0.join("saved.txt");
        for (setup, action, problem) in [
            ("", "print step temperature select element C", "empty group"),
            (
                "",
                "print \"a\" step kinetic last_id select element C",
                "empty",
            ),
            (
                "",
                "print step (1 / step) temperature select element C",
                "zero",
            ),
            ("", "thermo select element C", "empty group"),
            (
                "compute msd as d every 10 steps\nif atoms > 0 { run 1 step }\n",
                "result d",
                "no sample yet",
            ),
            (
                "group dynamic missing element C\nregion r sphere center missing.com_x 0 0 A radius 2 A\n",
                "xyz select inside r",
                "empty group",
            ),
        ] {
            let line = SETUP.lines().count() + setup.lines().count() + 1;
            for (dest, existing) in [
                (" to saved.txt", true),
                (" to saved.txt", false),
                ("", false),
            ] {
                if existing {
                    fs::write(&file, "sentinel").unwrap();
                }
                let path = make_input(&dir, &format!("{setup}output {action}{dest}\n"));
                let out = run(backend, &path, 1, false);
                assert!(out.stdout.is_empty(), "{backend:?}: {out:?}");
                assert!(
                    String::from_utf8_lossy(&out.stderr).contains(&format!(".rmd:{line}:1:")),
                    "{out:?}"
                );
                error(out, problem);
                if existing {
                    assert_eq!(
                        fs::read(&file).unwrap(),
                        b"sentinel",
                        "{backend:?} {action}"
                    );
                    fs::remove_file(&file).unwrap();
                } else {
                    assert!(!file.exists(), "{backend:?} {action}");
                }
            }
        }
    }
}

#[test]
fn failed_recurring_record_retains_complete_rows_from_all_writers() {
    for backend in common::backends() {
        for dest in ["", " to saved.txt"] {
            let dir = Directory::new();
            let script = format!(
                "output print \"start\"{dest}
modify insert C at 10 1 1 A
modify delete id 92 every 2 steps
output print step atoms kinetic (atoms == 0 or temperature >= 0) select element C{dest} every 1 step
output print \"carbon\" step (temperature >= 0) select element C{dest} flush every 1 step
run 1 step
run 1 step"
            );
            let path = make_input(&dir, &script);
            let out = run(backend, &path, 1, false);
            let rows = if dest.is_empty() {
                out.stdout.clone()
            } else {
                fs::read(dir.0.join("saved.txt")).unwrap()
            };
            error(out, ".rmd:10:1: temperature requested for an empty group");
            let rows = String::from_utf8(rows).unwrap();
            let mut lines = rows.lines();
            assert_eq!(lines.next(), Some("start"));
            assert!(lines.next().unwrap().starts_with("1 1 "));
            assert_eq!(lines.next(), Some("carbon 1 1"));
            assert_eq!(lines.next(), Some("2 0 0 1"));
            assert_eq!(lines.next(), None, "{backend:?} {rows:?}");
            assert!(rows.ends_with('\n'));
        }
    }
}

#[test]
fn evaluation_precedes_io_and_physical_writes_can_still_fail_mid_record() {
    // A fixed slice accepts the prefix, then reports WriteZero. This is a
    // real writer failure, independent of evaluating a later field.
    for backend in common::backends() {
        let dir = Directory::new();
        for (columns, expected) in [("temperature select element C", b"xx"), ("atoms", b"0 ")] {
            let path = make_input(&dir, &format!("output print step {columns}"));
            let protocol = rusty_md::Protocol::read(path).unwrap();
            let mut out = *b"xx";
            let err = protocol
                .execute(backend, 1, &mut out[..])
                .err()
                .unwrap()
                .to_string();
            assert!(err.contains("hello world.rmd:6:1:"), "{err}");
            assert_eq!(err.contains("empty group"), expected == b"xx", "{err}");
            assert_eq!(&out, expected);
        }
    }
}

#[test]
fn captured_deletion_conflicts_precede_md_and_all_output() {
    let dir = Directory::new();
    let script = dir.0.join("conflict.rmd");
    let file = dir.0.join("saved.txt");
    fs::copy("examples/argon-fcc.xyz", dir.0.join("argon-fcc.xyz")).unwrap();
    let setup = include_str!("../examples/fixed.rmd")
        .split("output")
        .next()
        .unwrap();
    for (edits, offending, id) in [
        (
            "let p = dt + 1\nmodify delete id (victim + p) every 2 steps\nmodify delete id (victim + (dt + 1)) every 3 steps\nrun 3 steps",
            2,
            "captured ID",
        ),
        (
            "modify delete id 1 every 1 step\nfor i in 1..=65 { if i == 64 { run 2 steps } }",
            0,
            "ID 1",
        ),
        (
            "modify delete id 1 every 1 step\nfor i in 1..=66 { if i == 64 { run 2 steps } }",
            0,
            "ID 1",
        ),
        (
            "modify delete id 1 every 1 step\nfor i in 1..=66 { if i == 64 { run (i - 62) steps } }",
            0,
            "ID 1",
        ),
        (
            "modify delete id victim every 2 steps\nmodify delete id victim every 3 steps\nrun 3 steps",
            1,
            "captured ID",
        ),
        (
            "modify delete id (victim + 1) every 2 steps\nmodify delete id (victim + 1) every 3 steps\nrun 3 steps",
            1,
            "captured ID",
        ),
        (
            "modify delete id (dt > 0 or step) every 1 step\nrun 2 steps",
            0,
            "ID 1",
        ),
    ] {
        let prefix = format!(
            "{setup}let victim = id(0)\noutput print step to saved.txt\noutput print step\n"
        );
        let line = prefix.lines().count() + offending + 1;
        fs::write(&script, format!("{prefix}{edits}")).unwrap();
        fs::write(&file, "sentinel").unwrap();
        for backend in common::backends() {
            for check in [true, false] {
                let out = run(backend, script.to_str().unwrap(), 1, check);
                let message = format!("conflict.rmd:{line}:1: cannot delete the same {id} twice");
                assert!(out.stdout.is_empty(), "{out:?}");
                error(out, &message);
                assert_eq!(fs::read(&file).unwrap(), b"sentinel");
            }
        }
    }
}

#[test]
fn periodic_block_and_prism_include_their_translated_origin() {
    let dir = Directory::new();
    let script = dir.0.join("origin.rmd");
    fs::write(
        dir.0.join("origin.xyz"),
        "1\nLattice=\"16 0 0 0 16 0 0 0 16\"\nAr 32768 1 1\n",
    )
    .unwrap();
    fs::write(
        &script,
        "system origin.xyz
potential lj epsilon 0 eV sigma 1 A cutoff 1 A
region base prism origin 32768 1 1 A a 2.1 0 0 A b 0 1 0 A c 0 0 1 A
region repeated prism origin 32768 1 1 A a 2.1 0 0 A b 0 1 0 A c 0 0 1 A periodic
region box block lo 32768 1 1 A hi 32770.1 2 2 A periodic
output print count select inside base
output print count select inside repeated
output print count select inside box",
    )
    .unwrap();
    for backend in common::backends() {
        let out = run(backend, script.to_str().unwrap(), 1, false);
        assert!(out.status.success(), "{out:?}");
        assert_eq!(out.stdout, b"1\n1\n1\n", "{backend:?}");
    }
}

#[test]
fn cuda_selection_is_explicit_and_never_falls_back() {
    use rusty_md::CudaDevices;
    assert!(Backend::cuda(&[]).is_err());
    assert!(Backend::cuda(&[2, 2]).is_err());
    assert_eq!(
        "2,0"
            .parse::<CudaDevices>()
            .unwrap()
            .ordinals()
            .collect::<Vec<_>>(),
        [0, 2]
    );
    for bad in ["-1", "x", "0,,1", "1,", "64", ""] {
        error(
            cli(&["--backend", "cuda", "--device", bad, "no-file"]),
            "CUDA device",
        );
    }
    error(
        cli(&["--backend", "cuda", "--device", "1,1", "no-file"]),
        "duplicate CUDA device",
    );
    error(
        cli(&[
            "--backend",
            "cuda",
            "--device",
            "1",
            "--devices",
            "2",
            "no-file",
        ]),
        "duplicate --device",
    );
    error(
        cli(&["--backend", "portable", "--device", "0", "no-file"]),
        "requires --backend cuda",
    );
    error(
        cli(&["--backend", "cuda", "--workers", "2", "no-file"]),
        "--workers",
    );
    #[cfg(not(feature = "cuda"))]
    error(
        cli(&["--backend", "cuda", "no-file"]),
        "without CUDA support",
    );
}

#[test]
fn replica_checks_follow_id_wraparound_and_deletion() {
    let dir = Directory::new();
    fs::write(
        dir.0.join("unit.xyz"),
        "4\nLattice=\"30 0 0 0 30 0 0 0 30\" Properties=id:I:1:species:S:1:pos:R:3\n\
         9223372036854775805 Ar 1 1 1\n-17 Ar 3 1 1\n1 Ar 7 1 1\n3 Ar 9 1 1\n",
    )
    .unwrap();
    let setup = "system unit.xyz repeat 3 1 1\n\
                 potential lj epsilon 0 eV sigma 1 A cutoff 1 A\ntimestep 1 fs\nensemble nve\n";
    let script = dir.0.join("wrap.rmd");
    let path = script.to_str().unwrap();
    let body = "output print id(4) id(5) id(6) id(11)\n\
                modify delete id 1\nmodify insert Ar at 11 1 1 A\n\
                modify delete id 9223372036854775807\nmodify insert Ar at 13 1 1 A\n\
                output print atoms id(10) id(11) (mass(10) == mass(-17))\n";
    fs::write(&script, format!("{setup}{body}")).unwrap();
    for backend in common::backends() {
        let out = run(backend, path, 1, false);
        assert!(out.status.success(), "{out:?}");
        assert_eq!(
            out.stdout,
            b"9223372036854775806 9223372036854775807 2 8\n12 9 10 1\n"
        );
    }
    for (before, expr, diagnostic) in [
        ("", "mass(9)", "no atom with ID 9"),
        (body, "mass(1)", "no atom with ID 1"),
        (body, "mass(11)", "no atom with ID 11"),
        (body, "id(12)", "atom index 12 out of bounds"),
    ] {
        let source = format!("{setup}{before}output print {expr}");
        let e = rusty_md::Protocol::compile(&source, &script)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains(diagnostic), "{e}");
    }
}

#[test]
fn overflowing_thermo_total_never_opens_or_emits_a_partial_record() {
    let dir = Directory::new();
    fs::write(
        dir.0.join("hot.xyz"),
        concat!(
            "2\nLattice=\"16 0 0 0 16 0 0 0 16\" Properties=species:S:1:pos:R:3:vel:R:3\n",
            "Ar 0 0 0 3e150 0 0\nAr 1 0 0 0 0 0\n",
        ),
    )
    .unwrap();
    let setup = "system xyz hot.xyz
potential morse depth 4.514292885150251e306 eV alpha 0.1 1/A equilibrium 21 A cutoff 2 A
timestep 1 fs
ensemble nve\n";
    let script = dir.0.join("overflow.rmd");
    let file = dir.0.join("saved.txt");
    for backend in common::backends() {
        fs::write(&script, format!("{setup}output print kinetic potential")).unwrap();
        let launch = || run(backend, script.to_str().unwrap(), 1, false);
        let ok = launch();
        assert!(ok.status.success(), "{ok:?}");
        let parts: Vec<_> = String::from_utf8(ok.stdout)
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse::<f64>().unwrap())
            .collect();
        assert_eq!(parts.len(), 2);
        assert!(parts.iter().all(|v| v.is_finite()) && (parts[0] + parts[1]).is_infinite());
        for command in ["thermo", "print total", "thermo select element Ar"] {
            for (dest, existing, prior) in [
                (" to saved.txt", true, false),
                (" to saved.txt", false, false),
                ("", false, false),
                (" to saved.txt", true, true),
                ("", false, true),
            ] {
                if existing {
                    fs::write(&file, "sentinel").unwrap();
                }
                let first = if prior {
                    format!("output thermo select id 2{dest}\n")
                } else {
                    String::new()
                };
                fs::write(&script, format!("{setup}{first}output {command}{dest}\n")).unwrap();
                let out = launch();
                let expected = if prior { "0 0 1 0 0 0 0\n" } else { "" };
                assert_eq!(
                    out.stdout,
                    if dest.is_empty() { expected } else { "" }.as_bytes()
                );
                let line = if prior { 6 } else { 5 };
                error(out, &format!("overflow.rmd:{line}:1: non-finite"));
                if existing {
                    assert_eq!(
                        fs::read_to_string(&file).unwrap(),
                        if prior { expected } else { "sentinel" }
                    );
                    fs::remove_file(&file).unwrap();
                } else {
                    assert!(!file.exists());
                }
            }
        }
    }
}
