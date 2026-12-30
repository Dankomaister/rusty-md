mod common;
use common::{backends, close};
use rusty_md::spatial::{Group, Insertion, Region, Selection};
use rusty_md::{Backend, Cell, Potential, Result, Settings, Simulation, System, Vec3};

fn clouds() -> Result<[System; 2]> {
    let mut systems = vec![];
    for cell in [
        Cell::orthorhombic([12., 13., 14.])?,
        Cell::new([[12., 0., 0.], [8., 13., 0.], [-5., 3., -14.]])?,
    ] {
        let n = 197;
        let points = (0..n)
            .map(|i| {
                cell.cartesian([
                    ((i * 29) % 199) as f64 / 103. - 0.5,
                    ((i * 37) % 199) as f64 / 181. + 0.25,
                    ((i * 53) % 199) as f64 / 149. + 0.125,
                ])
            })
            .collect();
        let mut s = System::new(
            cell,
            (0..n).map(|i| if i % 11 == 0 { "Fe" } else { "C" }),
            points,
        )?;
        s.ids = (0..n).map(|i| ((i * 13) % 199) as i64 - 97).collect();
        s.thermalize(500., 279)?;
        systems.push(s);
    }
    Ok(systems.try_into().unwrap())
}

fn gas(system: System, backend: Backend, workers: usize) -> Result<Simulation> {
    Simulation::new(
        system,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 0.1,
        },
        Settings {
            backend,
            workers: common::workers_for(backend, workers),
            ..Settings::default()
        },
    )
}

fn closest(cell: &Cell, p: Vec3, q: Vec3) -> f64 {
    let mut best = f64::INFINITY;
    for x in -4..=4 {
        for y in -4..=4 {
            for z in -4..=4 {
                let t = cell.cartesian([x as f64, y as f64, z as f64]);
                let d2 = (0..3).map(|a| (p[a] - q[a] - t[a]).powi(2)).sum::<f64>();
                best = best.min(d2);
            }
        }
    }
    best.sqrt()
}

#[test]
fn periodic_team_search_and_contacts_match_independent_image_cube() -> Result<()> {
    for s in clouds()? {
        let fe = Group::dynamic(Selection::Element("Fe".into()));
        let mut ins = Insertion::new("C", Region::sphere([1., 2., 3.], 4.)?, 7261)?;
        ins.avoid = vec![
            (fe.clone(), 1.1),
            (Group::dynamic(Selection::Element("C".into())), 0.9),
            (Group::dynamic(Selection::Element("Xe".into())), 1.),
        ];
        ins.temperature = Some(1500.);
        let nearest: Vec<_> = s
            .positions
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                s.positions
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| i != *j && s.species[*j] == "Fe")
                    .map(|(_, &q)| closest(&s.cell, p, q))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let mut first = None;
        for backend in backends() {
            for workers in [1, 4] {
                let mut md = gas(s.clone(), backend, workers)?;
                for cutoff in [0.01, 2.4, 4.2, 12.] {
                    let actual =
                        Group::dynamic(Selection::Within(cutoff, fe.clone())).ids(md.spatial()?)?;
                    let expected: Vec<_> = s
                        .ids
                        .iter()
                        .zip(&nearest)
                        .filter_map(|(&id, &r)| (r <= cutoff).then_some(id))
                        .collect();
                    assert_eq!(actual, expected);
                }
                let every = Group::dynamic(Selection::All);
                let direct = Group::dynamic(Selection::Within(1e-5, every));
                assert_eq!(direct.count(md.spatial()?)?, 0);
                let placed = md.insert_in(&ins, 171)?;
                let record = (placed.attempts, placed.position, placed.velocity);
                assert_eq!(*first.get_or_insert(record), record);
                assert_eq!(placed.closest[2], None);
                for (j, element) in ["Fe", "C"].into_iter().enumerate() {
                    let reference = s
                        .positions
                        .iter()
                        .zip(&s.species)
                        .filter(|(_, name)| *name == element)
                        .map(|(&p, _)| closest(&s.cell, p, placed.position))
                        .fold(f64::INFINITY, f64::min);
                    close(placed.closest[j].unwrap(), reference, 1e-13, 1e-13);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn masked_moments_use_one_image_and_match_direct_mass_sums() -> Result<()> {
    for s in clouds()? {
        let mut compact = s.clone();
        let mut reference = vec![];
        for (i, p) in compact.positions.iter_mut().enumerate() {
            let frac = [i % 7, i / 7 % 6, i / 42].map(|x| (x as f64 - 2.) / 61.);
            let point = s.cell.cartesian(frac);
            // Give different atoms distinct translations. Keep the lowest
            // selected ID in the primary image, then translate everyone.
            let k = if i == 0 {
                [0.; 3]
            } else {
                [(i % 2) as f64, -((i % 3) as f64), 1.]
            };
            let t = s.cell.cartesian(k);
            *p = std::array::from_fn(|a| point[a] + t[a]);
            compact.masses[i] = 4. + (i * 3 % 67) as f64;
            if compact.species[i] == "Fe" {
                reference.push((point, compact.masses[i]));
            }
        }
        let mass = reference.iter().map(|x| x.1).sum::<f64>();
        let center: Vec3 =
            std::array::from_fn(|k| reference.iter().map(|(p, m)| p[k] * m).sum::<f64>() / mass);
        let variance = reference
            .iter()
            .map(|(p, m)| (0..3).map(|k| (p[k] - center[k]).powi(2) * m).sum::<f64>())
            .sum::<f64>()
            / mass;
        let fe = Group::dynamic(Selection::Element("Fe".into()));
        for translation in [[0.; 3], s.cell.vectors()[0]] {
            let mut input = compact.clone();
            for p in &mut input.positions {
                for a in 0..3 {
                    p[a] += translation[a];
                }
            }
            let mut prior = None;
            for backend in backends() {
                let md = gas(input.clone(), backend, 3)?;
                let moment = fe.moments(md.spatial()?)?;
                assert_eq!(moment.mass, mass);
                for k in 0..3 {
                    close(moment.center[k], center[k] + translation[k], 1e-13, 1e-13);
                }
                close(moment.radius, variance.sqrt(), 1e-13, 1e-13);
                assert_eq!(*prior.get_or_insert(moment), moment);
            }
        }
    }
    Ok(())
}

#[test]
fn signed_id_and_property_masks_match_scalar_comparisons_including_tails() -> Result<()> {
    use rusty_md::spatial::{AtomProperty::*, Comparison::*};
    let mut system = clouds()?[0].clone();
    system.ids[5] = i64::MIN + 4;
    system.ids[11] = (1_i64 << 55) + 13;
    system.ids[12] = (1_i64 << 55) + 14;
    for backend in backends() {
        let md = gas(system.clone(), backend, 2)?;
        let state = md.spatial()?;
        for op in [Eq, Ne, Lt, Le, Gt, Ge] {
            let yes = |o: std::cmp::Ordering| match op {
                Eq => o.is_eq(),
                Ne => o.is_ne(),
                Lt => o.is_lt(),
                Le => o.is_le(),
                Gt => o.is_gt(),
                Ge => o.is_ge(),
            };
            for &id in &[system.ids[5], system.ids[11], -7, system.ids[196]] {
                let g = Group::dynamic(Selection::Id(op, id));
                assert_eq!(
                    g.ids(state)?,
                    system
                        .ids
                        .iter()
                        .copied()
                        .filter(|x| yes(x.cmp(&id)))
                        .collect::<Vec<_>>()
                );
            }
            for prop in [
                Position(0),
                Position(1),
                Position(2),
                Velocity(2),
                Force(0),
                Speed,
                ForceNorm,
                Mass,
                Kinetic,
            ] {
                let value = |i: usize| {
                    let v = system.velocities[i];
                    let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                    match prop {
                        Position(k) => system.positions[i][k],
                        Velocity(k) => v[k],
                        Mass => system.masses[i],
                        Speed => vv.sqrt(),
                        Force(_) | ForceNorm => 0.,
                        Kinetic => 0.5 * rusty_md::MASS_VELOCITY_TO_EV * system.masses[i] * vv,
                    }
                };
                let limit = value(11);
                let actual = Group::dynamic(Selection::Property(prop, op, limit)).ids(state)?;
                let expected: Vec<_> = system
                    .ids
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &id)| yes(value(i).partial_cmp(&limit).unwrap()).then_some(id))
                    .collect();
                assert_eq!(actual, expected, "{prop:?} {op:?}");
            }
        }
    }
    Ok(())
}

#[test]
fn region_packets_preserve_closed_boundaries_boolean_masks_and_overlapping_images() -> Result<()> {
    for mut s in clouds()? {
        let edges = [[4., 0., 0.], [1., 4., 0.], [2., -1., 4.]];
        s.positions[..9].copy_from_slice(&[
            [0.; 3],
            [4., 0., 0.],
            [3., 4., 0.],
            [1., 4., 0.],
            [2., -1., 4.],
            [7., 3., 4.],
            [0., 0., 4.],
            [0., 0., -4.],
            [5., 0., 0.],
        ]);
        let a = Region::sphere([0.; 3], 5.)?;
        let b = Region::block([-1.; 3], [4.; 3])?;
        let shapes = vec![
            a.clone(),
            b.clone(),
            Region::ellipsoid([0.; 3], [4., 3., 4.])?,
            Region::cylinder([0., 0., -4.], [0., 0., 4.], 5.)?,
            Region::cone([0.; 3], [7., 3., 4.], 1., 0.)?,
            Region::plane([0.; 3], [1., -1., -1.])?,
            Region::prism([0.; 3], edges)?,
            a.clone().union(b.clone()),
            a.clone().intersect(b.clone()),
            b.clone().difference(a.clone()),
            a.clone().complement(),
            a.clone().periodic()?.difference(b.clone().periodic()?),
            a.union(b).periodic()?,
            Region::sphere([0.; 3], 9.5)?.periodic()?,
            Region::prism([0.; 3], edges)?.periodic()?,
        ];
        for backend in backends() {
            let md = gas(s.clone(), backend, 4)?;
            for region in &shapes {
                let mut reference = vec![];
                for (&id, &p) in s.ids.iter().zip(&s.positions) {
                    if region.contains(p, &s.cell)? {
                        reference.push(id);
                    }
                }
                let actual =
                    Group::dynamic(Selection::Inside(region.clone().into())).ids(md.spatial()?)?;
                assert_eq!(actual, reference, "{region:?}");
            }
        }
    }
    Ok(())
}

#[test]
fn closed_faces_and_immediate_exteriors_survive_roundoff_in_packets_and_tails() -> Result<()> {
    let c = Cell::orthorhombic([1024.; 3])?;
    let eps = f64::EPSILON / 4.;
    let faces = [
        (
            Region::ellipsoid([0.; 3], [13., 26., 52.])?,
            [3., 8., 48.],
            [3_f64.next_up(), 8., 48.],
        ),
        (
            Region::plane([0.; 3], [1.; 3])?,
            [1., 0., -1.],
            [1., -eps, -1.],
        ),
        (
            Region::prism([-1., 0., 0.], [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])?,
            [0., 0.5, 0.5],
            [eps, 0.5, 0.5],
        ),
        (
            Region::cylinder([-1., 0., 0.], [0.; 3], 1.)?,
            [0., 1., 0.],
            [eps, 1., 0.],
        ),
        (
            Region::cone([-1., 0., 0.], [1., 0., 0.], 2., 0.)?,
            [0., 1., 0.],
            [eps, 1., 0.],
        ),
        (
            Region::cone([-3., -4., 0.], [3., 4., 0.], 10., 0.)?,
            [4., -3., 0.],
            [4_f64.next_up(), -3., 0.],
        ),
    ];
    for (r, boundary, exterior) in faces {
        let g = Group::dynamic(Selection::Inside(r.clone().into()));
        for (p, inside) in [(boundary, true), (exterior, false)] {
            assert_eq!(r.contains(p, &c)?, inside, "{r:?} at {p:?}");
            for i in [3, 16] {
                let mut cloud: Vec<_> = (0..17).map(|k| [100. + k as f64, 6., 8.]).collect();
                cloud[i] = p;
                let system = System::new(c, ["Ar"; 17], cloud)?;
                for backend in backends() {
                    let md = gas(system.clone(), backend, 1)?;
                    assert_eq!(
                        g.ids(md.spatial()?)?.contains(&(i as i64 + 1)),
                        inside,
                        "{backend:?} {r:?} at {p:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn distance_predicate_keeps_boundary_bits_before_rounding() -> Result<()> {
    // At a unit cutoff the transverse offset is too small to affect
    // the rounded square, but the true distance is strictly larger.
    let tiny = 2_f64.powi(-30);
    let anchor = Group::dynamic(Selection::Ids(vec![1]));
    let neighbors = Group::dynamic(Selection::Within(1., anchor));
    let pair = Group::dynamic(Selection::Ids(vec![1, 9]));
    let either = Group::dynamic(Selection::Within(1., pair));
    for cell in [
        Cell::orthorhombic([12., 13., 14.])?,
        Cell::new([[12., 0., 0.], [2., 13., 0.], [-1., 3., 14.]])?,
    ] {
        for shift in [0., 12.] {
            let input = System::new(
                cell,
                ["C"; 9],
                vec![
                    [0.; 3],
                    [1., 0., 0.],
                    [shift - 1., tiny, 0.],
                    [shift, 1., 0.],
                    [shift, -1., tiny],
                    [0., 0., -0.75],
                    [0., 0., 1.01],
                    [2., 0., 1.],
                    [tiny, 0., -1.],
                ],
            )?;
            // Two packets and a tail. Row 3 misses the first anchor by
            // less than a rounded ulp but clearly hits the second. Neither
            // anchor may select itself, even across a periodic seam.
            let mixed = System::new(
                cell,
                ["C"; 17],
                vec![
                    [0.; 3],
                    [-1., 0., 0.],
                    [1., tiny, 0.],
                    [0., 1., 0.],
                    [0., -1., tiny],
                    [0., 0., 0.75],
                    [0., 0., -1.01],
                    [1., 0., 1.],
                    [shift + 1.5, 0., 0.],
                    [2.5, 0., 0.],
                    [1.5, -1., tiny],
                    [1.5, 1., 0.],
                    [1.5, 0., 0.5],
                    [3., 0., 1.],
                    [2., 0., -1.],
                    [3., 2., 1.],
                    [1.5, tiny, -1.],
                ],
            )?;
            for backend in backends() {
                let md = gas(input.clone(), backend, 2)?;
                assert_eq!(
                    neighbors.ids(md.spatial()?)?,
                    [2, 4, 6],
                    "{backend:?} shift {shift}"
                );
                let md = gas(mixed.clone(), backend, 2)?;
                assert_eq!(
                    either.ids(md.spatial()?)?,
                    [2, 3, 4, 6, 10, 12, 13],
                    "{backend:?} shift {shift}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn insertion_exclusion_distinguishes_strict_contact_from_equality() -> Result<()> {
    let source = Region::block([1.; 3], [1.01; 3])?;
    let mut request = Insertion::new("C", source, 381)?;
    request.avoid = vec![(Group::dynamic(Selection::All), 1.)];
    request.attempts = 1;
    let input = |target| {
        let mut points = vec![target];
        points.extend((0..8).map(|k| [3. + k as f64, 4., 5.]));
        System::new(Cell::orthorhombic([14.; 3])?, ["C"; 9], points)
    };
    for backend in backends() {
        let mut md = gas(input([4.; 3])?, backend, 2)?;
        let [x, y, z] = md.insert_in(&request, 1)?.position;
        let edge = x - 1.;
        for other in [edge.next_down(), edge, edge.next_up()] {
            // All three differences round to exactly one.
            assert_eq!(x - other, 1.);
            let mut md = gas(input([other, y, z])?, backend, 2)?;
            let placed = md.insert_in(&request, 1);
            assert_eq!(placed.is_ok(), other <= edge, "{backend:?} {other:?}");
        }
    }
    Ok(())
}

#[test]
fn periodic_faces_compare_the_unrounded_image() -> Result<()> {
    for cell in [
        Cell::orthorhombic([12., 13., 14.])?,
        Cell::new([[12., 2., -1.], [1., 13., 0.], [-1., 3., 14.]])?,
    ] {
        let a = cell.cartesian([2., -1., 3.]);
        let [x, y, z] = a;
        let c = [x - 1., y, z];
        let lo = [x - 1., y - 1., z - 1.];
        let clip = Region::block(lo, [x + 1., y + 1., z + 1.])?;
        let shapes = [
            Region::block(lo, [x, y + 1., z + 1.])?,
            Region::sphere(c, 1.)?,
            Region::ellipsoid(c, [1., 2., 3.])?,
            Region::cylinder(c, a, 1.)?,
            Region::cone(c, a, 0., 1.)?,
            Region::prism(lo, [[1., 0., 0.], [0., 2., 0.], [0., 0., 2.]])?,
            clip.clone().intersect(Region::plane(a, [-1., 0., 0.])?),
            clip.difference(Region::sphere(c, 1.)?.complement()),
        ];
        for solid in shapes {
            let repeated = solid.periodic()?;
            let group = Group::dynamic(Selection::Inside(repeated.clone().into()));
            for delta in [-2_f64.powi(-55), 0., 2_f64.powi(-55)] {
                // Translating the test point first would round all three
                // x coordinates to the same face of this lattice copy.
                let p = [delta, 0., 0.];
                let inside = delta <= 0.;
                for i in [3, 8] {
                    let mut points: Vec<_> = (0..9).map(|k| [k as f64, 5., 5.]).collect();
                    points[i] = p;
                    let system = System::new(cell, ["Ar"; 9], points)?;
                    for backend in backends() {
                        let md = gas(system.clone(), backend, 1)?;
                        assert_eq!(
                            group.ids(md.spatial()?)?.contains(&(i as i64 + 1)),
                            inside,
                            "{backend:?} {repeated:?} at {p:?}"
                        );
                    }
                }
                assert_eq!(
                    repeated.contains(p, &cell)?,
                    inside,
                    "{repeated:?} at {p:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn insertion_contacts_use_the_shortest_lattice_translation_in_packets_and_tails() -> Result<()> {
    // All three basis vectors are long, but b - a has length four.
    let cell = Cell::new([[20., 0., 0.], [20., 4., 0.], [0., 0., 20.]])?;
    for backend in backends() {
        let mut request = Insertion::new("C", Region::block([0.; 3], [0.01; 3])?, 117)?;
        request.attempts = 1;
        request.avoid = vec![(Group::dynamic(Selection::All), 0.5)];
        for index in [0, 8] {
            for y in [1.5, 2., 2.5, 3.75, 4.75] {
                let mut points: Vec<_> = (0..9).map(|k| [4. + k as f64, 0., 8.]).collect();
                let target = [0., y, 0.];
                points[index] = target;
                let mut md = gas(System::new(cell, ["C"; 9], points)?, backend, 1)?;
                let result = md.insert_in(&request, 1);
                if y == 3.75 {
                    assert!(result.is_err());
                    assert_eq!(md.system().ids.len(), 9);
                } else {
                    let event = result?;
                    let reference = closest(&cell, target, event.position);
                    close(event.closest[0].unwrap(), reference, 1e-14, 1e-14);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn last_atom_can_reject_a_proposal_without_changing_later_draws() -> Result<()> {
    let cell = Cell::new([[64., 0., 0.], [7., 64., 0.], [-5., 4., -64.]])?;
    let shift = cell.cartesian([1., -2., 1.]);
    let regions = [
        Region::block([1.; 3], [5.; 3])?,
        Region::ellipsoid([3.; 3], [1., 2., 1.5])?.intersect(Region::plane([3.; 3], [1., 0., 0.])?),
    ];
    for backend in backends() {
        for region in &regions {
            let mut request = Insertion::new("C", region.clone(), 381)?;
            request.temperature = Some(350.);
            request.avoid = vec![
                (Group::dynamic(Selection::All), 0.),
                (Group::dynamic(Selection::Element("Fe".into())), 0.25),
                (Group::dynamic(Selection::Element("Xe".into())), 1.),
            ];
            let remote = System::new(cell, ["Fe"], vec![[25.; 3]])?;
            let first = gas(remote, backend, 1)?.insert_in(&request, 7)?;
            // Only a periodic image of the last row blocks this proposal.
            // Move that vote through partial and whole warps, then through
            // repeated sweeps of the same block.
            let mut target: Vec3 = std::array::from_fn(|i| first.position[i] + shift[i]);
            target[0] += 0.125;
            let mut expected = None;
            for n in [31, 32, 33, 64, 96, 128, 160, 192, 224, 255, 256, 257, 513] {
                let mut points = (0..n - 1)
                    .map(|i| [i % 8, i / 8 % 8, i / 64].map(|x| 15. + x as f64))
                    .collect::<Vec<_>>();
                points.push(target);
                let species = std::iter::repeat_n("Ar", n - 1).chain(["Fe"]);
                let system = System::new(cell, species, points)?;
                let mut md = gas(system.clone(), backend, 1)?;
                request.attempts = first.attempts;
                let failure = md.insert_in(&request, 7).unwrap_err();
                assert!(failure.to_string().contains("failed to place"), "{failure}");
                assert_eq!(md.system(), &system);
                request.attempts = 128;
                let placed = md.insert_in(&request, 7)?;
                assert!(placed.attempts > first.attempts);
                assert_eq!(placed.id, n as i64 + 1);
                assert_eq!(placed.velocity, first.velocity);
                assert_eq!(placed.closest[2], None);
                let distance = closest(&cell, target, placed.position);
                assert!(distance >= 0.25);
                for value in &placed.closest[..2] {
                    close(value.unwrap(), distance, 1e-14, 1e-14);
                }
                let actual = (placed.attempts, placed.position);
                assert_eq!(*expected.get_or_insert(actual), actual, "{backend:?} n={n}");
            }
        }
    }
    Ok(())
}

#[test]
fn skew_prism_uses_closed_determinant_faces_in_packets_and_tails() -> Result<()> {
    let cubic = Cell::orthorhombic([60.; 3])?;
    let edges = [[4.2, 3.9, 6.1], [4.2, 3.97, 6.1], [5.4, -1.4, -1.6]];
    let r = Region::prism([0.; 3], edges)?;
    assert!(r.contains(edges[0], &cubic)?);
    for index in [4, 16] {
        let mut points: Vec<_> = (0..17).map(|k| [20. + k as f64, 10., 11.]).collect();
        points[index] = edges[0];
        let system = System::new(cubic, ["Ar"; 17], points)?;
        for cpu in backends() {
            let md = gas(system.clone(), cpu, 1)?;
            assert_eq!(
                Group::dynamic(Selection::Inside(r.clone().into())).ids(md.spatial()?)?,
                [index as i64 + 1]
            );
        }
    }

    // Independent Cramer tests. The edges are integers. Scale just the
    // replaced row so that even a one-ULP perturbation remains exact.
    fn det([a, b, c]: [[i128; 3]; 3]) -> i128 {
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
    }
    let h = [[4, 4, 6], [4, 5, 6], [6, -2, -2]];
    let cell = Cell::new([[64., 0., 0.], [3., 64., 0.], [-4., 1., -64.]])?;
    let origin = [18., 20., 22.];
    for axes in [h, [h[1], h[0], h[2]]] {
        for shift in [[0.; 3], cell.cartesian([1., -1., -1.])] {
            let prism = Region::prism(origin, axes.map(|v| v.map(|x| x as f64)))?;
            let prism = if shift == [0.; 3] {
                prism
            } else {
                prism.periodic()?
            };
            let base: Vec3 = std::array::from_fn(|i| origin[i] + shift[i]);
            for change in 0..7 {
                let mut pts = vec![];
                let mut expected = vec![];
                // All 8 corners, 12 edge midpoints, 6 face centers and the center.
                for k in 0..27 {
                    let mut p: Vec3 = std::array::from_fn(|a| {
                        base[a]
                            + (0..3)
                                .map(|j| axes[j][a] as f64 * ((k / [1, 3, 9][j]) % 3) as f64 / 2.)
                                .sum::<f64>()
                    });
                    if change > 0 {
                        let x = &mut p[(change - 1) / 2];
                        *x = if change % 2 == 1 {
                            x.next_up()
                        } else {
                            x.next_down()
                        };
                    }
                    const UNIT: i128 = 1i128 << 50;
                    let delta = std::array::from_fn(|a| {
                        (p[a] * UNIT as f64) as i128 - (base[a] as i128) * UNIT
                    });
                    let inside = (0..3).all(|axis| {
                        let mut m = axes;
                        m[axis] = delta;
                        (0..=det(axes).abs() * UNIT).contains(&(det(m) * det(axes).signum()))
                    });
                    assert_eq!(prism.contains(p, &cell)?, inside, "{p:?} {k} {change}");
                    if inside {
                        expected.push(k as i64 + 1);
                    }
                    pts.push(p);
                }
                let s = System::new(cell, ["Ar"; 27], pts)?;
                for cpu in backends() {
                    let md = gas(s.clone(), cpu, 1)?;
                    assert_eq!(
                        Group::dynamic(Selection::Inside(prism.clone().into()))
                            .ids(md.spatial()?)?,
                        expected,
                        "{cpu:?} {shift:?} {change}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn periodic_candidate_bounds_preserve_closed_endpoints_in_packets_and_tails() -> Result<()> {
    // All coordinates, lengths and shifts here are exact on this integer
    // grid. The only possible matching copy has the prescribed shift:
    // other rows in the triangular lattice differ by at least 16 in z,
    // then y, then x. No inverse, midpoint or production predicate is
    // involved in deciding the expected answer.
    let units = |x: f64| (x * (1_u64 << 52) as f64) as i128;
    for cell in [
        Cell::orthorhombic([16.; 3])?,
        Cell::new([[16., 0., 0.], [3., 16., 0.], [-2., 1., 16.]])?,
        Cell::new([[16., 0., 0.], [3., 16., 0.], [-2., 1., -16.]])?,
    ] {
        for x in [-2_f64.powi(42), -32768., 32768., 2_f64.powi(42)] {
            let origin = [x, 1., 1.];
            let end = x + 2.1;
            let block = Region::block(origin, [end, 2., 2.])?;
            let a = [2.1, 0., 0.];
            let b = [0., 1., 0.];
            let c = [0., 0., 1.];
            let plane = Region::plane(origin, [1., 0., 0.])?;
            let edge = units(end) - units(x);
            for (base, width) in [
                (block.clone(), edge),
                (block.clone().intersect(plane), edge),
                (Region::prism(origin, [a, b, c])?, units(2.1)),
                (Region::prism(origin, [a, c, b])?, units(2.1)),
            ] {
                let repeated = base.periodic()?;
                let group = Group::dynamic(Selection::Inside(repeated.clone().into()));
                for shift in [[0.; 3], cell.cartesian([2., -1., 1.])] {
                    let mut points = Vec::new();
                    for t in [x, end] {
                        let p = t + shift[0];
                        for dx in [p.next_down(), p, p.next_up()] {
                            for y in [1., 1.5, 2.] {
                                points.push([dx, y + shift[1], 1. + shift[2]]);
                            }
                        }
                    }
                    // Put both faces in the two-row scalar tail too.
                    points.swap(1, 16);
                    points.swap(4, 17);
                    let mut expected = Vec::new();
                    for (i, &p) in points.iter().enumerate() {
                        let delta = units(p[0]) - units(shift[0]) - units(x);
                        let inside = (0..=width).contains(&delta);
                        if inside {
                            expected.push(i as i64 + 1);
                        }
                        assert_eq!(
                            repeated.contains(p, &cell)?,
                            inside,
                            "{p:?} {shift:?} {width}"
                        );
                    }
                    let system = System::new(cell, ["Ar"; 18], points)?;
                    for backend in backends() {
                        let md = gas(system.clone(), backend, 1)?;
                        assert_eq!(
                            group.ids(md.spatial()?)?,
                            expected,
                            "{backend:?} {origin:?} {shift:?}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn repeated_thin_solid_counts_both_rounded_placement_endpoints() -> Result<()> {
    let cell = Cell::orthorhombic([16.; 3])?;
    for x in [-32768_f64, 32768.] {
        let r = Region::block([x, 1., 1.], [x.next_up(), 2., 2.])?.periodic()?;
        // Rounding produces either endpoint. Both have exactly one preimage.
        for backend in backends() {
            let mut md = gas(System::new(cell, ["Ar"], vec![[8.; 3]])?, backend, 1)?;
            let mut ins = Insertion::new("Ar", r.clone(), 31 ^ 0x504f534954494f4e)?;
            ins.attempts = 1;
            for draw in 0..64 {
                let placed = md.insert_in(&ins, draw)?;
                assert_eq!(placed.position, r.sample(&cell, 31, draw, 1)?);
                md.delete(placed.id)?;
            }
        }
        for draw in 0..64 {
            let p = r.sample(&cell, 31, draw, 1)?;
            assert!(r.contains(p, &cell)?);
            assert!(p[0] == 0. || p[0] == x.next_up() - x);
        }
    }
    Ok(())
}

#[test]
fn periodic_derived_boxes_enclose_faces_between_representable_coordinates() -> Result<()> {
    // At 32769 the high face lies halfway between doubles. Its image
    // sixteen units to the left has half the spacing and is representable.
    let cell = Cell::orthorhombic([16.; 3])?;
    let x = 32768_f64;
    let r = 1. + (x.next_up() - x) / 2.;
    assert_eq!(x + r, x + 1.);
    let edge = (x - 16.) + r;
    assert!(edge > x - 15.);
    let c = [x, 1., 1.];
    for solid in [
        Region::sphere(c, r)?,
        Region::ellipsoid(c, [r, 1., 1.])?,
        Region::cone(c, [x, 1., 2.], r, 0.)?,
        Region::cylinder(c, [x, 1., 2.], r)?,
        Region::prism(c, [[r, 0., 0.], [0., 1., 0.], [0., 0., 1.]])?,
    ] {
        let repeated = solid.periodic()?;
        for p in [edge.next_down(), edge, edge.next_up()] {
            assert_eq!(
                repeated.contains([p, 1., 1.], &cell)?,
                p <= edge,
                "{repeated:?} {p:?}"
            );
            let group = Group::dynamic(Selection::Inside(repeated.clone().into()));
            for backend in backends() {
                let md = gas(System::new(cell, ["Ar"], vec![[p, 1., 1.]])?, backend, 1)?;
                assert_eq!(
                    group.count(md.spatial()?)?,
                    usize::from(p <= edge),
                    "{backend:?} {repeated:?} {p:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn bounded_plane_compositions_resolve_on_the_selected_backend() -> Result<()> {
    let c = Cell::orthorhombic([8.; 3])?;
    let simplex = Region::plane([0.; 3], [1., 0., 0.])?
        .intersect(Region::plane([0.; 3], [0., 1., 0.])?)
        .intersect(Region::plane([0.; 3], [0., 0., 1.])?)
        .intersect(Region::plane([1., 0., 0.], [-1.; 3])?);
    let slab = |axis: usize, start: f64| -> Result<_> {
        let mut n = [0.; 3];
        n[axis] = 1.;
        Ok(Region::plane([start; 3], n)?.difference(Region::plane([start + 1.; 3], n)?))
    };
    let cubes = slab(0, 0.)?
        .union(slab(0, 2.)?)
        .intersect(slab(1, 0.)?.union(slab(1, 2.)?))
        .intersect(slab(2, 0.)?);
    for backend in backends() {
        let system = System::new(
            c,
            ["Ar"; 3],
            vec![[0.25, 0.25, 0.5], [8., 0.5, 0.25], [2.5, 2.5, 0.25]],
        )?;
        let mut md = gas(system.clone(), backend, 3)?;
        let stats = md.statistics();
        let mut hits = [0; 4];
        let mut sum = 0.;
        for (r, expected) in [(&simplex, 2), (&cubes, 3)] {
            let periodic = Group::dynamic(Selection::Inside(r.clone().periodic()?.into()));
            assert_eq!(periodic.count(md.spatial()?)?, expected);
            let shape = r.clone().into();
            for draw in 0..4096 {
                let p = md.sample_region(&shape, 17, draw, 200)?;
                assert_eq!(p, r.sample(&c, 17, draw, 200)?);
                if expected == 2 {
                    assert!(p.into_iter().all(|x| x >= 0.) && p.iter().sum::<f64>() <= 1.);
                    sum += p[0];
                } else {
                    assert!(
                        p.into_iter()
                            .all(|x| (0. ..1.).contains(&x) || (2. ..3.).contains(&x))
                    );
                    assert!(p[2] < 1.);
                    hits[usize::from(p[0] >= 2.) + 2 * usize::from(p[1] >= 2.)] += 1;
                }
            }
        }
        assert!((sum / 4096. - 0.25).abs() < 0.02);
        assert!(
            hits.into_iter().all(|n: i32| (n - 1024).abs() < 130),
            "{hits:?}"
        );
        assert_eq!(md.statistics(), stats);
        assert_eq!(md.system(), &system);
    }
    Ok(())
}

#[test]
fn tilted_planes_keep_translated_vertices_in_the_periodic_search() -> Result<()> {
    // The boundary lines are x = 1 + 1.1 |y - y0| and x = 3 - 1.1 |y - y0|.
    // Every tested point has just one possible image. Check both inequalities
    // with integer products, without projecting or inverting the planes.
    let units = |x: f64| (x * (1_u64 << 53) as f64) as i128;
    for y in [16777216., -16777216., 2_f64.powi(40), -2_f64.powi(40)] {
        let o = [1., y, 1.];
        let far = [3., y, 1.];
        let face = |p, x, a| Region::plane(p, [x, a, 0.]);
        let base = face(o, 1., 1.1)?
            .intersect(face(o, 1., -1.1)?)
            .intersect(face(far, -1., 1.1)?)
            .intersect(face(far, -1., -1.1)?)
            .intersect(Region::plane(o, [0., 0., 1.])?)
            .intersect(Region::plane([1., y, 2.], [0., 0., -1.])?);
        let repeated = base.clone().periodic()?;
        let g = Group::dynamic(Selection::Inside(repeated.clone().into()));
        for cell in [
            Cell::orthorhombic([16.; 3])?,
            Cell::new([[16., 3., 0.], [0., 16., 0.], [0., 2., 16.]])?,
            Cell::new([[16., 3., 0.], [0., 16., 0.], [0., 2., -16.]])?,
        ] {
            for shift in [[0.; 3], cell.cartesian([1., -1., 2.])] {
                let mut points = Vec::new();
                for x in [1., 3.] {
                    let p = x + shift[0];
                    let q = y + shift[1];
                    for j in [q.next_down(), q, q.next_up()] {
                        for i in [p.next_down(), p, p.next_up()] {
                            points.push([i, j, x * 0.5 + 0.5 + shift[2]]);
                        }
                    }
                }
                points.swap(4, 16);
                points.swap(13, 17);
                let mut ids = Vec::new();
                for (i, p) in points.iter().enumerate() {
                    let x = units(p[0]) - units(shift[0]);
                    let dy = (units(p[1]) - units(shift[1]) - units(y)).abs();
                    let expected =
                        (x - units(1.)).min(units(3.) - x) * units(1.) >= dy * units(1.1);
                    if expected {
                        ids.push(i as i64 + 1);
                    }
                    if shift == [0.; 3] {
                        assert_eq!(base.contains(*p, &cell)?, expected);
                    }
                    assert_eq!(repeated.contains(*p, &cell)?, expected, "{p:?} {shift:?}");
                }
                let s = System::new(cell, ["Ar"; 18], points)?;
                for backend in backends() {
                    let md = gas(s.clone(), backend, 1)?;
                    assert_eq!(g.ids(md.spatial()?)?, ids, "{backend:?} {y} {shift:?}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn oblique_clips_keep_their_volume_with_extreme_normal_scales() -> Result<()> {
    // All three weights of both elimination rounds matter. Products of
    // four normals can overflow or underflow while the region is unchanged.
    let c = Cell::new([[32., 0., 0.], [3., 32., 0.], [-5., 4., -32.]])?;
    let normals = [[8, 3, -2], [-1, 8, 2], [2, -3, 8]];
    for y in [2_f64.powi(35), -2_f64.powi(35)] {
        let low = [4., y, 8.];
        let high = low.map(|x| x + 2.);
        let inside = |p: Vec3| {
            let unit = |x: f64| (x * (1_u64 << 53) as f64) as i128;
            normals.iter().all(|n| {
                let height = |q: Vec3| {
                    (0..3)
                        .map(|k| n[k] * (unit(q[k]) - unit(low[k])))
                        .sum::<i128>()
                };
                (0..=height(high)).contains(&height(p))
            })
        };
        let mut points = vec![
            low.map(|x| x + 1.),
            low.map(|x| x - 1.),
            high.map(|x| x + 1.),
        ];
        for point in [low, high] {
            for k in 0..3 {
                for x in [point[k].next_down(), point[k].next_up()] {
                    let mut p = point;
                    p[k] = x;
                    points.push(p);
                }
            }
            points.push(point);
        }
        let ids: Vec<_> = points
            .iter()
            .enumerate()
            .filter(|&(_, p)| inside(*p))
            .map(|(i, _)| i as i64 + 1)
            .collect();
        let sys = System::new(c, ["Ar"; 17], points)?;
        for power in [-450, 0, 450] {
            let slab = |n: [i128; 3]| -> Result<_> {
                let w = n.map(|x| x as f64 * 2_f64.powi(power));
                Ok(Region::plane(low, w)?.intersect(Region::plane(high, w.map(|x| -x))?))
            };
            let r = slab(normals[0])?
                .intersect(slab(normals[1])?)
                .intersect(slab(normals[2])?);
            let g = Group::dynamic(Selection::Inside(r.clone().periodic()?.into()));
            let geometry = r.clone().into();
            for backend in backends() {
                let mut md = gas(sys.clone(), backend, 1)?;
                assert_eq!(g.ids(md.spatial()?)?, ids, "{backend:?} {power}");
                for draw in 0..8 {
                    let p = md.sample_region(&geometry, 29, draw, 256)?;
                    assert_eq!(p, r.sample(&c, 29, draw, 256)?);
                    assert!(inside(p), "{backend:?} {power} {p:?}");
                }
                let spec = Insertion::new("C", r.clone(), 31)?;
                assert!(inside(md.insert_in(&spec, 17)?.position));
            }
        }
    }
    Ok(())
}

#[test]
fn live_projection_tracks_changes_and_does_not_cache_failed_resolution() -> Result<()> {
    let c = Cell::new([[64., 0., 0.], [61., 64., 0.], [-60., -51., -64.]])?;
    let shift = c.cartesian([3., -2., 1.]);
    let y = 2_f64.powi(35);
    let points = (0..9)
        .map(|i| [4. + i as f64 + shift[0], y + shift[1], 8. + shift[2]])
        .collect();
    let sys = System::new(c, ["Ar"; 9], points)?;
    for backend in backends() {
        let mut md = gas(sys.clone(), backend, 1)?;
        let plane = |x: usize, t: f64, z: usize, [a, b, d]: Vec3| {
            md.geometry_expression(
                &format!("plane point ({x} + step % 7) {t} {z} A normal {a} {b} {d}"),
                &[],
            )
        };
        let slab = |n: Vec3| -> Result<_> {
            Ok(plane(4, y, 8, n)?.intersect(plane(6, y + 2., 10, n.map(|x| -x))?))
        };
        let r = slab([1.3, 0.12, -0.3])?
            .intersect(slab([-0.3, 1.1, 0.42])?)
            .intersect(slab([0.25, -0.2, 1.3])?);
        let g = Group::dynamic(Selection::Inside(r.clone().periodic()?));
        let clip = md.geometry_expression("plane point 0 0 0 A normal 1 1 0", &[])?;
        // Fixed CPU operands can fail at construction. A device program
        // diagnoses the same unbounded intersection at first use.
        let invalid = clip
            .clone()
            .intersect(clip)
            .periodic()
            .map(|r| Group::dynamic(Selection::Inside(r)));
        for step in 0..15 {
            // At y=y0 and z=8 the first two lower faces point in opposite
            // x directions. Only their common vertex is in the region.
            let expected = 1 + step % 7;
            let ids = g.ids(md.spatial()?)?;
            assert_eq!(ids, [expected], "{backend:?} at {step}");
            let err = match &invalid {
                Ok(group) => group.count(md.spatial()?).unwrap_err(),
                Err(e) => e.clone(),
            };
            assert!(err.to_string().contains("bounded region"), "{err}");
            let draw = md.sample_region(&r, 173, step as u64, 256)?;
            let again = md.sample_region(&r, 173, step as u64, 256)?;
            assert_eq!(draw, again);
            assert_eq!(g.ids(md.spatial()?)?, ids);
            md.advance(1)?;
        }
    }
    Ok(())
}

#[test]
fn clipped_solid_masks_and_draws_span_compact_and_streamed_projections() -> Result<()> {
    // The first four normals bound a tetrahedron. Successive cuts vary
    // both signs, exact cancellations and the number of parallel faces.
    let normals: [[i32; 3]; 17] = [
        [1, 1, 1],
        [1, -1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, 1, -1],
        [-1, -1, -1],
        [-1, 1, 1],
        [1, -1, 1],
        [1, 1, -2],
        [-1, 2, -1],
        [2, -1, 1],
        [-2, 1, -1],
        [1, 0, 1],
        [0, 1, -1],
        [-1, 1, 0],
        [1, 0, -1],
        [1, 1, 0],
    ];
    let cell = Cell::new([[32., 0., 0.], [3., 32., 0.], [-5., 4., -32.]])?;
    let shift = cell.cartesian([2., -1., 1.]);
    let center = [16., -2_f64.powi(40), 32.];
    let grid = [-3., -1., 0., 1., 3.];
    let points: Vec<Vec3> = (0..125)
        .map(|i| std::array::from_fn(|k| center[k] + grid[(i / [1, 5, 25][k]) % 5]))
        .collect();
    let sys = System::new(
        cell,
        ["Ar"; 125],
        points
            .iter()
            .map(|p| std::array::from_fn(|k| p[k] + shift[k]))
            .collect(),
    )?;
    for backend in backends() {
        clipping_contradiction_order(backend)?;
        let mut md = gas(sys.clone(), backend, 1)?;
        let mut poly: Option<Region> = None;
        // Redundant faces also test the end of a word in each
        // projection, with different normal scales.
        for i in 0..40 {
            let n = normals[i % normals.len()];
            let p = std::array::from_fn(|k| center[k] - f64::from(n[k]));
            let scale = 2_f64.powi([-450, 0, 450][i % 3]);
            let cut = Region::plane(p, n.map(|x| f64::from(x) * scale))?;
            poly = Some(match poly {
                None => cut,
                Some(r) => r.intersect(cut),
            });
            if !matches!(i + 1, 4 | 5 | 7 | 9 | 10 | 11 | 12 | 17 | 31 | 32 | 33 | 40) {
                continue;
            }
            // Every coordinate in the search box is a multiple of 2^-50.
            let inside = |x: Vec3| {
                normals.iter().take(i + 1).all(|n| {
                    let unit = 1_i128 << 50;
                    (0..3)
                        .map(|k| {
                            let v = i128::from(n[k]);
                            let offset = ((x[k] - center[k]) * unit as f64) as i128;
                            v * (offset + v * unit)
                        })
                        .sum::<i128>()
                        >= 0
                })
            };
            let expected: Vec<_> = points
                .iter()
                .enumerate()
                .filter(|&(_, p)| inside(*p))
                .map(|(j, _)| j as i64 + 1)
                .collect();
            let r = poly.as_ref().unwrap();
            let g = Group::dynamic(Selection::Inside(r.clone().periodic()?.into()));
            assert_eq!(
                g.ids(md.spatial()?)?,
                expected,
                "{backend:?} at {} faces",
                i + 1
            );
            let shape = r.clone().into();
            for draw in 0..3 {
                let p = md.sample_region(&shape, 211, draw, 1024)?;
                assert_eq!(p, r.sample(&cell, 211, draw, 1024)?);
                assert!(inside(p), "{backend:?} at {} faces {p:?}", i + 1);
            }
        }
    }
    Ok(())
}

// With 24 copies of y <= h, and 12 each of y >= ±(x + z), eliminating
// y creates 288 rows of each sign. Their 82,944 pairs exceed the common
// 65,536-row work limit. A negative h gives an earlier contradiction,
// leaving only the sphere in the union. Repeat after an error.
fn clipping_contradiction_order(backend: Backend) -> Result<()> {
    let c = Cell::orthorhombic([16.; 3])?;
    let mut md = gas(
        System::new(c, ["Ar"; 2], vec![[1.; 3], [5.; 3]])?,
        backend,
        1,
    )?;
    let plane = |p: &str| md.geometry_expression(p, &[]);
    let upper = plane("plane point 0 (2 - 4 * (step % 2)) 0 A normal 0 -1 0")?;
    let left = plane("plane point 0 0 0 A normal 1 1 1")?;
    let right = plane("plane point 0 0 0 A normal -1 1 -1")?;
    let both = left.intersect(right);
    let ceiling = upper.clone().intersect(upper);
    let mut part = both.clone().intersect(ceiling.clone());
    for _ in 1..12 {
        part = part.intersect(both.clone()).intersect(ceiling.clone());
    }
    let sphere = plane("sphere center 1 1 1 A radius 0.125 A")?;
    let group = Group::dynamic(Selection::Inside(part.union(sphere).periodic()?));
    for step in 0..4 {
        let ids = group.ids(md.spatial()?);
        if step % 2 == 0 {
            assert!(
                ids.unwrap_err()
                    .to_string()
                    .contains("plane intersection exceeds sampling limits"),
                "{backend:?}"
            );
        } else {
            assert_eq!(ids?, [1], "{backend:?}");
        }
        md.advance(1)?;
    }
    Ok(())
}
