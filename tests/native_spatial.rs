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
            workers,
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
        }
    }
    Ok(())
}
