mod common;
use common::{backends, close};
use rusty_md::spatial::{Geometry, Group, Insertion, Region, Selection};
use rusty_md::{
    Backend, Cell, Ensemble, Potential, Protocol, Result, Sampling, SimulationSpec, System,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Result<Self> {
        static N: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "rmd-spatial-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn setup() -> Result<SimulationSpec> {
    let mut system = System::new(
        Cell::new([[20., 0., 0.], [2., 20., 0.], [1., 2., 20.]])?,
        ["Fe", "Fe", "Fe", "C"],
        vec![[19., 0., 0.], [1., 0., 0.], [0., 1.5, 0.], [4., 5., 6.]],
    )?;
    system.ids = vec![7, 9, 10, -4];
    system.velocities = vec![
        [0.2, 0.01, 0.],
        [0.25, 0., 0.03],
        [0.2, 0., 0.01],
        [-0.2, 0.1, 0.],
    ];
    let mut spec = SimulationSpec::new(
        system,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 0.1,
        },
    );
    spec.dt = 2.;
    spec.skin = 1.;
    Ok(spec)
}

fn run(body: &str, backend: Backend) -> Result<(rusty_md::protocol::Run, String)> {
    let p = Protocol::from_spec(setup()?, body, "script.rmd")?;
    p.check(backend, common::workers_for(backend, 2))?;
    let mut output = vec![];
    let result = p.execute(backend, common::workers_for(backend, 2), &mut output)?;
    Ok((result, String::from_utf8(output).unwrap()))
}

#[test]
fn language_primitives_set_operations_and_property_predicates() -> Result<()> {
    let body="
    region a block lo 0 0 0 A hi 2 2 2 A
    region b cone from 0 0 0 A to 0 0 2 A radii 2 0 A
    region c cylinder from 0 0 -1 A to 0 0 1 A radius 2 A
    region d ellipsoid axes 1 1.6 1 A center 0 0 0 A
    region side plane normal 1 0 0 point 0.1 0 0 A
    region box prism origin 0 0 0 A a 2 0 0 A b 0.5 2 0 A c 0 0 2 A
    region ball sphere center 0 0 0 nm radius 0.1 nm periodic
    region ab union a b
    region cd intersect c d
    region left complement side
    region diff difference ab left
    group dynamic first inside diff and inside box and inside cd
    group dynamic live (element Fe and not (group first or id 10)) or (element C and z > 0.5 nm)
    group shell inside ball and within 2 A of element Fe
    group test mass > 30 amu and id >= 9 and vx >= 200 A/ps and speed > 0 A/fs and force == 0 eV/A and fy == 0 eV/A and kinetic > 0 eV
    output print first.count live.count shell.count test.count
    output print atoms last_id id(0) x(9) fx(9) group first
    output print atoms select not (element Fe or element C)
    compute value atoms select element Fe and inside ball as population
    output print population population.atoms
    compute rdf bins 4 cutoff 5 A group shell as g
    compute msd select id != -4 as ms
    compute diffusion group shell as diffusion_test
    compute viscosity temperature 40 K select element Fe as eta
    output print g.atoms ms.atoms diffusion_test.atoms eta.atoms
    output thermo select element C";
    for backend in backends() {
        let (_, out) = run(body, backend)?;
        let rows: Vec<_> = out.lines().collect();
        assert_eq!(
            &rows[..5],
            ["1 2 2 2", "1 9 9 1 0", "0", "2 2", "2 3 2 3"],
            "{out}"
        );
        assert!(rows[5].starts_with("0 0 1 "));
    }
    Ok(())
}

#[test]
fn masks_follow_same_step_edits_and_captured_geometry_is_independent() -> Result<()> {
    let body = "
    let size = 1.1
    region box sphere center 0 0 0 A radius size A periodic
    let size = 20
    group frozen inside box
    group dynamic active inside box
    group dynamic guests element H
    modify insert H at 0.1 0 0 A every 2 steps
    output print frozen.count active.count guests.count every 2 steps
    modify delete select element H or (group frozen and id 7) every 2 steps
    output print frozen.count active.count guests.count every 2 steps
    run 4 steps";
    for backend in backends() {
        let (r, out) = run(body, backend)?;
        assert_eq!(out, "2 2 1\n1 0 0\n1 1 1\n1 0 0\n");
        assert_eq!(r.simulation.system().ids, [9, 10, -4]);
        assert_eq!(r.simulation.statistics().particle_edits, 4);
    }
    Ok(())
}

const FOLLOW: &str = "
group dynamic fe element Fe
group dynamic carbon element C
let dynamic radius = 0.5 * sqrt(5 / 3) * fe.rg
region feed sphere center fe.com_x fe.com_y fe.com_z A radius radius A
";

#[test]
fn between_frame_insertion_matches_rust_with_or_without_output_and_run_splits() -> Result<()> {
    for backend in backends() {
        let dir = Temp::new()?;
        let setup = setup()?;
        for bath in ["nhc", "svr seed 172"] {
            let prefix=format!("ensemble {bath} temperature 1500 K tau 100 fs\n{FOLLOW}
                modify insert C in feed seed 918 temperature 1500 K avoid element Fe 0.6 A avoid group carbon 0.35 A attempts 1000");
            let mut md =
                setup
                    .clone()
                    .start(backend, common::workers_for(backend, 3), Sampling::Full(1))?;
            md.set_ensemble(if bath == "nhc" {
                Ensemble::NoseHoover {
                    temperature: 1500.,
                    tau: 100.,
                }
            } else {
                Ensemble::Svr {
                    temperature: 1500.,
                    tau: 100.,
                    seed: 172,
                }
            })?;
            let fe = Group::dynamic(Selection::Element("Fe".into()));
            let geometry = Geometry::live({
                let fe = fe.clone();
                move |s| {
                    let m = fe.moments(s)?;
                    Region::sphere(m.center, 0.5 * (5f64 / 3.).sqrt() * m.radius)
                }
            });
            let geometry = if matches!(backend, Backend::Cuda(_)) {
                assert!(geometry.resolve(md.spatial()?).is_err());
                md.geometry_expression("sphere center fe.com_x fe.com_y fe.com_z A radius (0.5 * sqrt(5 / 3) * fe.rg) A", &[("fe",fe.clone())])?
            } else {
                geometry
            };
            let mut request = Insertion::new("C", geometry, 918)?;
            request.avoid = vec![
                (fe, 0.6),
                (Group::dynamic(Selection::Element("C".into())), 0.35),
            ];
            request.temperature = Some(1500.);
            let mut events = vec![];
            for tick in 1..=4 {
                md.advance(3)?;
                events.push(md.insert_in(&request, tick)?);
            }
            for extra in [" every 3 steps\nrun 12 steps", " log log.txt every 3 steps
                  output xyz group carbon to carbon.xyz flush every 4 steps
                  output print neighbor_builds particle_edits dt skin max_force fe.rg fe.temperature carbon.temperature every 4 steps
                  run 2 steps\nrun 1 step\nrun 0 steps\nrun 9 steps"]{
                let script=format!("{prefix}{extra}");
                let p=Protocol::from_spec(setup.clone(),&script,dir.0.join("s.rmd"))?;
                p.check(backend,common::workers_for(backend,3))?;
                let result=p.execute(backend,common::workers_for(backend,3),std::io::sink())?;
                assert_eq!(result.simulation.system(), md.system());
                assert_eq!(result.simulation.forces(),md.forces());
                assert_eq!(result.simulation.statistics().neighbor_builds,md.statistics().neighbor_builds);
            }
            let text = fs::read_to_string(dir.0.join("log.txt"))?;
            assert_eq!(text.lines().count(), 4);
            let mut last_radius = 0.;
            for (i, (line, event)) in text.lines().zip(events).enumerate() {
                let row: Vec<_> = line.split_whitespace().collect();
                assert_eq!(row[0], "accepted");
                assert_eq!(row[1].parse::<usize>().unwrap(), (i + 1) * 3);
                let x = |k: usize| row[k].parse::<f64>().unwrap();
                assert_eq!(x(2), (i + 1) as f64 * 6.);
                assert_eq!(x(3), event.id as f64);
                assert_eq!(x(4), event.attempts as f64);
                assert_eq!(Some(([x(5), x(6), x(7)], x(8))), event.sphere);
                assert_eq!(event.position, [x(9), x(10), x(11)]);
                assert_ne!(last_radius, x(8));
                last_radius = x(8);
                assert!(
                    (0..3)
                        .map(|k| (x(k + 5) - x(k + 9)).powi(2))
                        .sum::<f64>()
                        .sqrt()
                        <= x(8)
                );
                assert!(x(18) >= 0.6 && x(19) >= 0.35);
            }
            let xyz = fs::read_to_string(dir.0.join("carbon.xyz"))?;
            assert_eq!(xyz.matches("id:I:1").count(), 3);
            assert!(xyz.contains("5\nLattice="));
            assert!(!xyz.contains("Fe "));
        }
    }
    Ok(())
}

#[test]
fn event_peak_and_expression_use_the_same_committed_forces() -> Result<()> {
    let dir = Temp::new()?;
    // Both triclinic FCC fixtures have an octahedral site at a/4.
    // Target it directly so this checks the force log even in a dense cell.
    let system = common::argon();
    let [x, y, z] = system.cell.vectors()[0].map(|v| v / 4.);
    let body = format!(
        "
    region supply sphere center {x} {y} {z} A radius 0.1 A
    modify insert Ar in supply seed 408 avoid all 2.5 A attempts 1000 log events.txt
    output print max_force"
    );
    let setup = SimulationSpec::new(system, common::laws()[0].clone());
    let p = Protocol::from_spec(setup, &body, dir.0.join("s.rmd"))?;
    for backend in backends() {
        let mut out = vec![];
        let r = p.execute(backend, common::workers_for(backend, 2), &mut out)?;
        let forces = r.simulation.forces();
        assert_eq!(forces.len(), 49);
        let expected = forces
            .iter()
            .map(|v| v.iter().map(|x| x * x).sum::<f64>())
            .fold(0., f64::max)
            .sqrt();
        assert!(expected > 0.);
        let log = fs::read_to_string(dir.0.join("events.txt"))?;
        let peak = log.split_whitespace().nth(17).unwrap();
        assert_eq!(peak, String::from_utf8(out).unwrap().trim());
        assert_eq!(peak.parse::<f64>().unwrap(), expected);
    }
    Ok(())
}

#[test]
fn translating_and_expanding_iron_moves_only_the_expected_parameters() -> Result<()> {
    for backend in backends() {
        let eval = |offset: f64, scale: f64, carbon: f64| -> Result<[f64; 4]> {
            let mut s = setup()?;
            for p in &mut s.system.positions[..3] {
                if p[0] < 10. {
                    p[0] += 20.;
                }
                p[0] = 20. + scale * (p[0] - 20.) + offset;
                p[1] *= scale;
            }
            s.system.positions[3][0] = carbon;
            let source = format!("{FOLLOW}\noutput print fe.com_x fe.com_y fe.com_z radius");
            let mut text = vec![];
            Protocol::from_spec(s, &source, "test.rmd")?.execute(
                backend,
                common::workers_for(backend, 2),
                &mut text,
            )?;
            let values: Vec<_> = String::from_utf8(text)
                .unwrap()
                .split_whitespace()
                .map(|x| x.parse::<f64>().unwrap())
                .collect();
            Ok(values.try_into().unwrap())
        };
        let a = eval(0., 1., -3.)?;
        assert_eq!(a, eval(0., 1., 14.)?);
        let b = eval(23., 1., 14.)?;
        assert_eq!([a[0] + 23., a[1], a[2], a[3]], b);
        let c = eval(23., 2., 14.)?;
        close(c[3], b[3] * 2., 1e-14, 0.);
    }
    Ok(())
}

#[test]
fn deferred_dependencies_do_not_force_unused_observations() -> Result<()> {
    for backend in backends() {
        let (first, _) = run(
            "
        group dynamic empty element Xe
        region postponed sphere center empty.com_x pressure 0 A radius (1 / (step - 1)) A
        modify insert H in postponed seed 20 every 500 steps
        run 499 steps",
            backend,
        )?;
        let stats = first.simulation.statistics();
        assert_eq!((stats.energy_evaluations, stats.virial_evaluations), (0, 0));
        assert_eq!(stats.force_evaluations, 500);
        let (run, out) = run(
            "
        compute value step as n every 1 step
        region gate sphere center (n / 2) 0 0 A radius (1 + abs(pressure)) A periodic
        group dynamic g inside gate
        output print step g.count every 1 step
        run 2 steps",
            backend,
        )?;
        assert_eq!(run.simulation.statistics().virial_evaluations, 2);
        assert_eq!(out.lines().count(), 2);
    }
    Ok(())
}

#[test]
fn sampled_reads_in_geometry_and_group_thermostat_use_current_boundary() -> Result<()> {
    for backend in backends() {
        let (_, out) = run(
            "
        compute value atoms as n
        region gate sphere center 0 0 0 A radius (n / 4) A periodic
        group dynamic g inside gate
        output print g.count
        modify insert Fe at 1.2 0 0 A
        output print g.count
        compute sample n
        output print g.count
        ensemble nhc temperature (50 + g.count) K tau 100 fs
        run 1 step
        output print target_temperature",
            backend,
        )?;
        assert_eq!(out, "2\n2\n3\n53\n");
    }
    Ok(())
}

#[test]
fn diagnostics_for_cycles_empty_groups_and_exhausted_trials() -> Result<()> {
    for source in [
        "group dynamic looped group looped",
        "region a complement b\nregion b complement a",
        "region a sphere center g.com_x 0 0 A radius 1 A\ngroup dynamic g inside a",
    ] {
        let err = Protocol::from_spec(setup()?, source, "cyclic.rmd")
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("circular"), "{err}");
    }
    for source in [
        "region a sphere center 0 0 0 A radius -1 A",
        "region b plane point 0 0 0 A normal 0 0 0",
        "group x1 within 0 A of element C",
        "group a element C\ngroup a element Fe",
    ] {
        assert!(Protocol::from_spec(setup()?, source, "bad.rmd").is_err());
    }
    for backend in backends() {
        let e = run(
            "group dynamic empty element Xe\noutput print empty.rg",
            backend,
        )
        .err()
        .unwrap();
        assert!(e.to_string().contains("empty group"));
        let dir = Temp::new()?;
        let p = Protocol::from_spec(
            setup()?,
            &format!(
                "{FOLLOW}modify insert C in feed seed 7 avoid select (element Fe or element C) 80 A attempts 27 log failed.txt"
            ),
            dir.0.join("s.rmd"),
        )?;
        let e = p.execute(backend, 1, std::io::sink()).err().unwrap();
        assert!(e.to_string().contains("27 attempts"), "{e}");
        let failure = fs::read_to_string(dir.0.join("failed.txt"))?;
        assert!(failure.starts_with("failed 0 0"));
        assert!(failure.contains("last contacts"));
    }
    Ok(())
}

#[test]
fn scoped_reads_use_selected_indices_and_resident_ids() -> Result<()> {
    for backend in backends() {
        let (result, out) = run(
            "
        group dynamic subset id 9 or element C
        compute value atoms group subset as n
        output print n atoms id(0) id(1) last_id x(id(0)) z(last_id) vy(-4) max_force group subset
        output print atoms max_force select element Xe",
            backend,
        )?;
        assert_eq!(out, "2 2 9 -4 -4 1 6 0.1 0\n0 0\n");
        assert_eq!(result.readings["n"].atoms, 2);
        for bad in [
            "output print id(2) select element C",
            "output print x(7) select element C",
            "output print last_id select element Xe",
        ] {
            assert!(run(bad, backend).is_err(), "accepted {bad}");
        }
    }
    Ok(())
}

#[test]
fn explicit_group_dependencies_stay_global_in_scoped_value_and_output() -> Result<()> {
    let source = "
        region gate sphere center 0 0 0 A radius (50 + abs(pressure)) A
        group dynamic gated inside gate
        group carbon element C";
    for backend in backends() {
        for (actions, expected) in [
            (
                "output print step atoms gated.count group carbon every 3 steps",
                "3 1 4\n6 1 4\n",
            ),
            (
                "compute value (gated.count + atoms) select element Xe as v every 3 steps
              output print step v v.atoms every 3 steps",
                "3 4 0\n6 4 0\n",
            ),
            (
                "output print step gated.count atoms select element Xe every 3 steps",
                "3 4 0\n6 4 0\n",
            ),
        ] {
            let (r, out) = run(&format!("{source}\n{actions}\nrun 6 steps"), backend)?;
            assert_eq!(out, expected);
            assert_eq!(r.simulation.statistics().virial_evaluations, 2);
        }
        let (r, out) = run(
            &format!(
                "{source}
            compute rdf bins 4 cutoff 1 A group gated as g every 10 steps
            compute value potential group gated as v every 10 steps
            run 9 steps"
            ),
            backend,
        )?;
        assert!(out.is_empty());
        assert_eq!(r.simulation.statistics().energy_evaluations, 0);
        assert_eq!(r.simulation.statistics().virial_evaluations, 0);
    }
    Ok(())
}

#[test]
fn rust_and_script_share_spatial_feedback_and_selected_xyz() -> Result<()> {
    use rusty_md::{Atom, TargetInputs};
    let temp = Temp::new()?;
    let mut spec = setup()?;
    spec.system.thermalize(1500., 105)?;
    for backend in backends() {
        for bath in ["nhc", "svr seed 81"] {
            let code = format!(
                "
            group dynamic fe element Fe
            group dynamic active within 2.5 A of group fe
            ensemble {bath} temperature (1500 + fe.rg + active.count) K tau 100 fs
            output xyz group active to active.xyz
            output xyz select element Xe to empty.xyz
            run 2 steps
            modify insert C at 19.5 0.1 0.2 A
            output xyz group active to active.xyz
            run 3 steps
            modify delete id -4
            run 3 steps
            output xyz group active to active.xyz"
            );
            let protocol = Protocol::from_spec(spec.clone(), &code, temp.0.join("s.rmd"))?;
            let script = protocol
                .execute(backend, common::workers_for(backend, 3), std::io::sink())?
                .simulation;
            let mut md =
                spec.clone()
                    .start(backend, common::workers_for(backend, 3), Sampling::None)?;
            let fe = Group::dynamic(Selection::Element("Fe".into()));
            let active = Group::dynamic(Selection::Within(2.5, fe.clone()));
            let target = {
                let active = active.clone();
                let fe = fe.clone();
                move |s: rusty_md::spatial::SpatialState<'_>| {
                    Ok(1500. + fe.moments(s)?.radius + active.count(s)? as f64)
                }
            };
            let temperature = target(md.spatial()?)?;
            md.set_ensemble(if bath == "nhc" {
                Ensemble::NoseHoover {
                    temperature,
                    tau: 100.,
                }
            } else {
                Ensemble::Svr {
                    temperature,
                    tau: 100.,
                    seed: 81,
                }
            })?;
            if matches!(backend, Backend::Cuda(_)) {
                assert!(
                    md.set_spatial_temperature_function(TargetInputs::Kinetic, target)
                        .is_err()
                );
                md.set_temperature_expression(
                    "1500 + fe.rg + active.count",
                    &[("fe", fe), ("active", active.clone())],
                )?;
            } else {
                md.set_spatial_temperature_function(TargetInputs::Kinetic, target)?;
            }
            let mut xyz = vec![];
            md.write_group_xyz(&active, &mut xyz)?;
            let mut empty = vec![];
            md.write_group_xyz(&Group::dynamic(Selection::Element("Xe".into())), &mut empty)?;
            assert_eq!(empty, fs::read(temp.0.join("empty.xyz"))?);
            md.advance(1)?;
            md.advance(1)?;
            md.insert(Atom::new("C", [19.5, 0.1, 0.2])?)?;
            md.write_group_xyz(&active, &mut xyz)?;
            md.advance(3)?;
            md.delete(-4)?;
            md.advance(3)?;
            md.write_group_xyz(&active, &mut xyz)?;
            assert_eq!(xyz, fs::read(temp.0.join("active.xyz"))?);
            assert_eq!(md.system(), script.system());
            assert_eq!(md.target_temperature(), script.target_temperature());
            assert!(md.sample().is_none());
        }
    }
    Ok(())
}

#[test]
fn feedback_and_output_at_one_step_see_their_own_sample_levels() -> Result<()> {
    use rusty_md::TargetInputs;
    for backend in backends() {
        let mut md = setup()?.start(backend, common::workers_for(backend, 2), Sampling::Full(1))?;
        md.set_ensemble(Ensemble::Svr {
            temperature: 1500.,
            tau: 100.,
            seed: 56,
        })?;
        let live = Group::live(|s| {
            Ok(if s.sample().unwrap().virial.is_some() {
                Selection::All
            } else {
                Selection::Ids(vec![7])
            })
        });
        let live = if matches!(backend, Backend::Cuda(_)) {
            assert!(live.count(md.spatial()?).is_err());
            let g =
                md.group_expression("id 7 or mass > (1000 * (not has_virial)) amu", &[], &[])?;
            md.set_temperature_expression("1500 + view.count", &[("view", g.clone())])?;
            g
        } else {
            let view = live.clone();
            md.set_spatial_temperature_function(TargetInputs::Kinetic, move |s| {
                Ok(1500. + view.count(s)? as f64)
            })?;
            live
        };
        assert_eq!(live.count(md.spatial()?)?, 4);
        md.advance(1)?;
        assert_eq!(md.target_temperature(), Some(1501.));
        assert_eq!(live.count(md.spatial()?)?, 4);
    }
    Ok(())
}

#[test]
fn guarded_selected_fields_follow_empty_populations_in_event_order() -> Result<()> {
    let events = "
        group dynamic guest element C
        modify delete group guest
        output print (atoms > 0 and temperature > 0) select element C
        compute value (atoms > 0 and temperature > 0) select element C as first
        output print first first.atoms
        output print (atoms == 0 or temperature > 0) kinetic group guest
        output print (guest.count == 0 or guest.rg > 0) (guest.count > 0 and guest.com_x > 0)
        modify insert C at 8 8 8 A velocity 0.01 0 0 A/fs every 2 steps
        compute value (atoms > 0 and temperature > 0) group guest as early every 1 step
        modify delete group guest every 3 steps
        compute value (atoms > 0 and temperature > 0) select element C as hot every 1 step
        compute value (guest.count > 0 and guest.temperature > 0) as named every 1 step
        output print step early hot named hot.atoms (atoms == 0 or temperature > 0) group guest every 1 step
        output print (atoms > 0 and pressure > 0) (atoms == 0 or potential == 0) select element C every 1 step
    ";
    for cpu in backends() {
        for runs in ["run 3 steps", "run 1 step\nrun 1 step\nrun 1 step"] {
            let (state, text) = run(&format!("{events}{runs}"), cpu)?;
            assert_eq!(
                text,
                "0\n0 0\n1 0\n1 0\n1 0 0 0 0 1\n0 1\n2 1 1 1 1 1\n1 1\n3 1 0 0 0 1\n0 1\n"
            );
            let guest = Group::dynamic(Selection::Element("C".into()));
            let md = &state.simulation;
            assert_eq!(guest.kinetic(md.spatial()?)?, 0.);
            assert!(guest.temperature(md.spatial()?).is_err());
            assert!(guest.moments(md.spatial()?).is_err());
            assert!(md.group_sample(&guest).is_err());
        }
        for action in [
            "output print temperature group absent",
            "compute value (atoms == 0 and temperature > 0) select element Xe as hot",
            "output print (atoms > 0 or temperature > 0) select element Xe",
            "output print absent.rg",
            "output print absent.com_x",
            "output thermo group absent",
        ] {
            let e = run(&format!("group dynamic absent element Xe\n{action}"), cpu)
                .err()
                .unwrap();
            assert!(e.to_string().contains("empty group"), "{action}: {e}");
        }
    }
    Ok(())
}

#[test]
fn live_placement_parameters_and_seed_counters_survive_growth() -> Result<()> {
    for backend in backends() {
        let mut reference = setup()?.start(backend, 1, Sampling::None)?;
        let all = Group::dynamic(Selection::All);
        for step in 1..=42u64 {
            reference.advance(1)?;
            let mut r = Insertion::new("C", Region::sphere([10.; 3], 3.)?, step % 19)?;
            let x = step as f64;
            r.mass = 12. + x / 100.;
            r.velocity = [x / 10000., 0., 0.];
            r.temperature = Some(900. + x);
            r.attempts = 100 + step as usize;
            r.avoid.push((all.clone(), 0.25 + x / 1000.));
            reference.insert_in(&r, step.div_ceil(19))?;
        }
        let dir = Temp::new()?;
        for log in ["", " log events.txt"] {
            let code=format!("region feed sphere center 10 10 10 A radius 3 A
                modify insert C in feed seed (step % 19) attempts (100 + step) mass (12 + step / 100) amu velocity (step / 10000) 0 0 A/fs temperature (900 + step) K avoid all (0.25 + step / 1000) A{log} every 1 step
                run 9 steps
                run 11 steps
                run 22 steps");
            let run = Protocol::from_spec(setup()?, &code, dir.0.join("events.rmd"))?.execute(
                backend,
                1,
                std::io::sink(),
            )?;
            assert_eq!(reference.system(), run.simulation.system());
            assert_eq!(reference.forces(), run.simulation.forces());
            if !log.is_empty() {
                assert_eq!(
                    fs::read_to_string(dir.0.join("events.txt"))?
                        .lines()
                        .count(),
                    42
                );
            }
        }
    }
    Ok(())
}

#[test]
fn force_magnitudes_survive_extreme_squares_in_masks_expressions_and_reductions() -> Result<()> {
    for backend in backends() {
        for (r, epsilon, limit, count, peak) in [
            (1e-12, 1., "1e158", 0., 4.8e157),
            (1., 1e-200, "1e-200", 2., 2.4e-199),
            (1., 1e-161, "2.3e-160", 2., 2.4e-160),
        ] {
            // With nine atoms one partner is in a full SIMD packet and
            // the other in the scalar tail. The padding has zero force.
            for (n, axis) in [(2, [1., 0., 0.]), (9, [0.6, 0., 0.8])] {
                let mut p = vec![[0.; 3]];
                p.extend((1..n - 1).map(|k| [0., 4. * k as f64, 0.]));
                p.push(axis.map(|x| r * x));
                let spec = SimulationSpec::new(
                    System::new(Cell::orthorhombic([40.; 3])?, vec!["Ar"; n], p)?,
                    Potential::LennardJones {
                        epsilon,
                        sigma: 1.,
                        cutoff: 2.,
                    },
                );
                let source = format!(
                    "
                    group big force > {limit} eV/A
                    group dynamic moving force != 0 eV/A
                    compute value max_force as maximum
                    output print big.count moving.count max_force maximum
                    output print max_force select id 1
                    output print max_force select id {n}
                    output print max_force select force == 0 eV/A"
                );
                let script = Protocol::from_spec(spec, &source, "extreme.rmd")?;
                let mut output = vec![];
                let run = script.execute(backend, common::workers_for(backend, 2), &mut output)?;
                let xs: Vec<f64> = std::str::from_utf8(&output)
                    .unwrap()
                    .split_whitespace()
                    .map(|x| x.parse().unwrap())
                    .collect();
                assert_eq!(xs.len(), 7);
                assert_eq!((xs[0], xs[1], xs[6]), (count, 2., 0.));
                let actual = run.simulation.max_force()?;
                assert!((actual / peak - 1.).abs() < 5e-14, "{backend:?} {actual:e}");
                assert_eq!(&xs[2..6], &[actual; 4]);
            }
        }
    }
    Ok(())
}

#[test]
fn unrepresentable_maximum_is_an_error_but_can_still_be_compared() -> Result<()> {
    for backend in backends() {
        let spec = SimulationSpec::new(
            System::new(
                Cell::orthorhombic([16.; 3])?,
                ["Ar"; 3],
                vec![[0.; 3], [0.9, 0., 0.], [0., 0.9, 0.]],
            )?,
            Potential::LennardJones {
                epsilon: 1e306,
                sigma: 1.,
                cutoff: 1.1,
            },
        );
        let script = Protocol::from_spec(
            spec,
            "
            group first force > 1.75e308 eV/A
            output print first.count max_force select id 2",
            "range.rmd",
        )?;
        let mut out = vec![];
        let run = script.execute(backend, 1, &mut out)?;
        assert!(out.starts_with(b"1 "));
        assert!(
            run.simulation
                .forces()
                .iter()
                .flatten()
                .all(|x| x.is_finite())
        );
        assert!(run.simulation.max_force().is_err());
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_force_maximum_respects_guards_scopes_and_late_lanes() -> Result<()> {
    let Some(backend) = common::required_cuda() else {
        return Ok(());
    };
    // Two perpendicular bonds at the very end. Include whole idle
    // warps and a partial final pass through the force array.
    let mut positions = (1..=519)
        .map(|k| [0., 0., 4. * k as f64])
        .collect::<Vec<_>>();
    positions.extend([[0.; 3], [0.9, 0., 0.], [0., 0.9, 0.]]);
    for epsilon in [1., 1e-200, 1e306] {
        let spec = SimulationSpec::new(
            System::new(
                Cell::orthorhombic([2100.; 3])?,
                vec!["Ar"; positions.len()],
                positions.clone(),
            )?,
            Potential::LennardJones {
                epsilon,
                sigma: 1.,
                cutoff: 1.1,
            },
        );
        let script = "
            output print (id(0) == 1 or max_force > 0) (id(0) != 1 and max_force > 0)
            output print max_force select id 1
            compute value max_force select id 522 as one
            output print max_force one select id 521
            output print max_force";
        let mut out = vec![];
        let run = Protocol::from_spec(spec, script, "peak.rmd")?.execute(backend, 1, &mut out);
        let x: Vec<f64> = std::str::from_utf8(&out)
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(&x[..3], &[1., 0., 0.]);
        assert!(x[3] > 0.);
        assert_eq!(x[3], x[4]);
        if epsilon == 1e306 {
            assert_eq!(x.len(), 5);
            let error = run.err().unwrap().to_string();
            assert!(error.contains("non-finite expression result"), "{error}");
        } else {
            assert_eq!(x.len(), 6);
            assert_eq!(x[5], run?.simulation.max_force()?);
            assert!((x[5] / x[3] - std::f64::consts::SQRT_2).abs() < 1e-14);
        }
    }
    Ok(())
}
