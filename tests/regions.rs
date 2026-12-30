mod common;
use rusty_md::{Cell, Potential, Result, Sampling, SimulationSpec, System, Vec3, spatial::Region};

// Keep the standalone Cell/Region tests useful on a CPU-only host. The
// required-device suite takes the draws through a resident simulation and
// checks them with the same independent volume and membership assertions.
fn sampler(
    cell: Cell,
    region: &Region,
) -> Result<impl FnMut(u64, u64, usize) -> Result<Vec3> + '_> {
    let mut device = if let Some(backend) = common::required_cuda() {
        let system = System::new(cell, ["Ar"], vec![[0.; 3]])?;
        let spec = SimulationSpec::new(
            system,
            Potential::LennardJones {
                epsilon: 0.,
                sigma: 1.,
                cutoff: 0.25,
            },
        );
        Some((
            spec.start(backend, 1, Sampling::None)?,
            region.clone().into(),
        ))
    } else {
        None
    };
    Ok(move |seed, draw, attempts| match &mut device {
        Some((md, g)) => md.sample_region(g, seed, draw, attempts),
        None => region.sample(&cell, seed, draw, attempts),
    })
}

#[test]
fn primitives_include_faces_rims_and_tips() -> Result<()> {
    let c = Cell::orthorhombic([10.; 3])?;
    let x = [1., 0., 0.];
    let center = [0.; 3];
    let z = [0., 0., 2.];
    let prism = [[2., 0., 0.], [1., 2., 0.], [1., 0., -3.]];
    for (r, boundary, outside) in [
        (Region::block([-1.; 3], [1.; 3])?, [1.; 3], [1., 2., 0.]),
        (Region::sphere(center, 1.)?, x, [1f64.next_up(), 0., 0.]),
        (
            Region::ellipsoid(center, [1., 2., 3.])?,
            [0., -2., 0.],
            [1., 1., 1.],
        ),
        (
            Region::cylinder(center, z, 1.)?,
            [1., 0., 2.],
            [0., 0., 2.1],
        ),
        (Region::cone(center, z, 1., 0.)?, z, [0.01, 0., 2.]),
        (
            Region::cone(center, z, 1., 0.)?,
            [0.5, 0., 1.],
            [0.51, 0., 1.],
        ),
        (Region::plane(center, [2., -2., 0.])?, [1.; 3], [0., 1., 0.]),
        (Region::prism(center, prism)?, [4., 2., -3.], [3., 0., 0.]),
    ] {
        assert!(r.contains(center, &c)?);
        assert!(r.contains(boundary, &c)?, "{r:?}");
        assert!(!r.contains(outside, &c)?);
    }
    assert!(Region::plane(center, center).is_err());
    assert!(Region::cone(x, x, 0., 1.).is_err());
    assert!(Region::cylinder(x, z, -1.).is_err());
    assert!(Region::ellipsoid(x, [1., f64::NAN, 1.]).is_err());
    assert!(Region::prism(x, [[1.; 3]; 3]).is_err());
    assert!(Region::block(center, [1., 0., 1.]).is_err());
    assert!(Region::sphere(center, 0.).is_err());
    Ok(())
}

#[test]
fn boolean_boundaries_volume_and_periodic_images() -> Result<()> {
    let a = Region::sphere([0.; 3], 2.)?;
    let b = Region::plane([0.; 3], [1., 0., 0.])?;
    let both = a.clone().intersect(b.clone());
    let left = a.clone().difference(b.clone());
    assert!(b.clone().periodic().is_err());
    for cell in [
        Cell::orthorhombic([5., 7., 8.])?,
        Cell::new([[5., 0., 0.], [12., -3., 0.], [1., -2., 5.]])?,
    ] {
        assert!(both.contains([0.; 3], &cell)?);
        assert!(!left.contains([0.; 3], &cell)?);
        assert!(!b.clone().complement().contains([0.; 3], &cell)?);
        assert!(left.contains([-2., 0., 0.], &cell)?);
        assert!(sampler(cell, &b)?(0, 0, 4).is_err());
        assert!(sampler(cell, &a.clone().difference(a.clone()))?(5, 0, 10).is_err());
        let r = both.clone().periodic()?;
        let shift = cell.cartesian([77., -26., 9.]);
        let p = [shift[0] + 2., shift[1], shift[2]];
        assert!(!both.contains(p, &cell)?);
        assert!(r.contains(p, &cell)?);
        // Oracle over a fixed set of candidate images, including shifts
        // far from the componentwise nearest fractional image.
        for i in -20..=20 {
            let p = [i as f64 * 0.25, 1.25, 0.25];
            let mut inside = false;
            for x in -9..=9 {
                for y in -3..=3 {
                    for z in -2..=2 {
                        let t = cell.cartesian([x as f64, y as f64, z as f64]);
                        let q = std::array::from_fn(|i| p[i] - t[i]);
                        inside |= both.contains(q, &cell)?;
                    }
                }
            }
            assert_eq!(r.contains(p, &cell)?, inside);
        }
    }
    Ok(())
}

#[test]
fn samples_are_uniform_by_volume_not_radius_or_overlap_count() -> Result<()> {
    let cell = Cell::orthorhombic([3., 1., 1.])?;
    let a = Region::block([0.; 3], [2., 1., 1.])?;
    let b = Region::block([1., 0., 0.], [3., 1., 1.])?;
    let repeated = Region::block([0.; 3], [4., 1., 1.])?.periodic()?;
    for r in [a.union(b), repeated] {
        let mut sample = sampler(cell, &r)?;
        let mut count = [0; 3];
        for i in 0..12000 {
            let p = sample(92, i, 50)?;
            assert!(r.contains(p, &cell)?);
            count[p[0] as usize] += 1;
        }
        assert!(
            count.into_iter().all(|n: i32| (n - 4000).abs() < 240),
            "{count:?}"
        );
    }
    let sphere = Region::sphere([0.; 3], 1.)?;
    let mut sample = sampler(cell, &sphere)?;
    let mut m2 = [0.; 3];
    let mut inner = 0;
    for i in 0..24000 {
        let p = sample(918, i, 1)?;
        assert_eq!(sample(918, i, 1)?, p);
        for k in 0..3 {
            m2[k] += p[k] * p[k];
        }
        inner += usize::from(p.iter().map(|x| x * x).sum::<f64>() < 0.25);
    }
    assert!((2775..3225).contains(&inner), "{inner}");
    assert!(m2.iter().all(|x| (x / 24000. - 0.2).abs() < 0.008));
    Ok(())
}

#[test]
fn sampling_oblique_halfspace_intersections_and_slender_cones() -> Result<()> {
    let c = Cell::orthorhombic([40.; 3])?;
    // Nonnegative octant, clipped by x+y+z <= 1.
    let simplex = Region::plane([0.; 3], [1., 0., 0.])?
        .intersect(Region::plane([0.; 3], [0., 1., 0.])?)
        .intersect(Region::plane([0.; 3], [0., 0., 1.])?)
        .intersect(Region::plane([1., 0., 0.], [-1.; 3])?);
    let periodic = simplex.clone().periodic()?;
    assert!(periodic.contains([40., 0.5, 0.25], &c)?);
    let cone = Region::cone([0.; 3], [1000.; 3], 0.1, 0.)?;
    let cylinder = Region::cylinder([0.; 3], [1., 0., 0.], 0.0001)?;
    let mut draw_simplex = sampler(c, &simplex)?;
    let mut draw_cone = sampler(c, &cone)?;
    let mut draw_cylinder = sampler(c, &cylinder)?;
    let mut sum = [0.; 3];
    for i in 0..4096 {
        let p = draw_simplex(17, i, 200)?;
        assert!(p.into_iter().all(|v| v >= 0.) && p.iter().sum::<f64>() <= 1.);
        sum[0] += p[0];
        let q = draw_cone(17, i, 1)?;
        sum[1] += q.into_iter().sum::<f64>() / 3000.;
        let r = draw_cylinder(17, i, 1)?;
        sum[2] += r[0];
    }
    for (s, m) in sum.into_iter().zip([0.25, 0.25, 0.5]) {
        assert!((s / 4096. - m).abs() < 0.02);
    }
    Ok(())
}

#[test]
fn clipping_distributes_intersection_across_two_disjoint_unions() -> Result<()> {
    let c = Cell::orthorhombic([8.; 3])?;
    let slab = |axis, start| -> Result<_> {
        let mut n = [0.; 3];
        n[axis] = 1.;
        let lower = Region::plane([start; 3], n)?;
        let upper = Region::plane([start + 1.; 3], n)?;
        Ok(lower.difference(upper))
    };
    let x = slab(0, 0.)?.union(slab(0, 2.)?);
    let y = slab(1, 0.)?.union(slab(1, 2.)?);
    let cubes = x.intersect(y).intersect(slab(2, 0.)?);
    let repeated = cubes.clone().periodic()?;
    let mut sample = sampler(c, &cubes)?;
    let mut hits = [0i32; 4];
    for i in 0..4000 {
        let p = sample(912, i, 50)?;
        assert!(
            p.into_iter()
                .all(|v| (0. ..1.).contains(&v) || (2. ..3.).contains(&v))
        );
        assert!(p[2] < 1.);
        assert!(repeated.contains(p.map(|v| v + 80.), &c)?);
        hits[usize::from(p[0] >= 2.) + 2 * usize::from(p[1] >= 2.)] += 1;
    }
    assert!(hits.into_iter().all(|v| (v - 1000).abs() < 130), "{hits:?}");
    Ok(())
}

#[test]
fn separate_repeated_operands_sample_one_copy_of_the_cell() -> Result<()> {
    for h in [
        [[3., 0., 0.], [0., 2., 0.], [0., 0., 4.]],
        [[3., 0., 0.], [6., -2., 0.], [-3., 1., 4.]],
    ] {
        let c = Cell::new(h)?;
        let piece = |x| Region::prism([x, 0., 0.], [[2., 0., 0.], h[1], h[2]])?.periodic();
        let a = piece(0.)?;
        let b = piece(1.)?;
        let all = a.clone().union(b.clone());
        let overlap = a.clone().intersect(b.clone());
        let first = a.clone().difference(b);
        let last = a.clone().complement();
        let mut sample = sampler(c, &all)?;
        let mut pieces = [
            (&first, sampler(c, &first)?),
            (&overlap, sampler(c, &overlap)?),
            (&last, sampler(c, &last)?),
        ];
        let mut hits = [0i32; 3];
        for i in 0..6000 {
            let p = sample(731, i, 1)?;
            let uvw = c.fractional(p);
            assert!(uvw.iter().all(|u| (0. ..1.).contains(u)));
            hits[(3. * uvw[0]) as usize] += 1;
            for (j, (r, draw)) in pieces.iter_mut().enumerate() {
                let p = draw(872, i, 100)?;
                assert_eq!((3. * c.fractional(p)[0]) as usize, j);
                assert!(r.contains(p, &c)?);
            }
        }
        assert!(hits.into_iter().all(|v| (v - 2000).abs() < 150), "{hits:?}");
        let mixed = a.intersect(Region::plane([0.; 3], [1., 0., 0.])?);
        assert!(sampler(c, &mixed)?(123, 1, 100).is_err());
    }
    Ok(())
}

#[test]
fn sparse_unions_weight_volume_once_even_with_overlaps_and_clipping() -> Result<()> {
    let c = Cell::orthorhombic([10.; 3])?;
    // Two 2 Å³ blocks overlap in 1 Å³. The remote block has a hole.
    let local =
        Region::block([0.; 3], [2., 1., 1.])?.union(Region::block([1., 0., 0.], [3., 1., 1.])?);
    let far = Region::block([1e6; 3], [1e6 + 4., 1e6 + 1., 1e6 + 1.])?
        .difference(Region::block([1e6; 3], [1e6 + 1., 1e6 + 1., 1e6 + 1.])?);
    let union = local.union(far);
    let mut sample = sampler(c, &union)?;
    let mut hits = [0i32; 6];
    for i in 0..12000 {
        let p = sample(817, i, 50)?;
        assert!(union.contains(p, &c)?);
        hits[if p[0] < 3. {
            p[0] as usize
        } else {
            (p[0] - 1e6) as usize + 2
        }] += 1;
    }
    assert!(hits.iter().all(|n| (n - 2000).abs() < 175), "{hits:?}");
    Ok(())
}

#[test]
fn repeated_solids_covering_the_cell_take_one_proposal() -> Result<()> {
    for cell in [
        Cell::orthorhombic([10.; 3])?,
        Cell::new([[10., 0., 0.], [2., -7., 0.], [-3., 5., 8.]])?,
    ] {
        let region = Region::block([-40.; 3], [40.; 3])?.periodic()?;
        let mut sample = sampler(cell, &region)?;
        let mut sum = [0.; 3];
        for i in 0..3000 {
            let p = sample(17, i, 1)?;
            assert!(region.contains(p, &cell)?);
            for (s, u) in sum.iter_mut().zip(cell.fractional(p)) {
                assert!((0. ..1.).contains(&u));
                *s += u;
            }
        }
        assert!(sum.into_iter().all(|n| (n / 3000. - 0.5).abs() < 0.02));
    }
    Ok(())
}

#[test]
fn separate_primitive_proposals_use_their_analytic_volumes() -> Result<()> {
    // All five regions have volume 4π/3. Their enclosing boxes have
    // different volumes. The prism has a left-handed basis.
    let c = Cell::orthorhombic([60.; 3])?;
    let union = Region::sphere([0.; 3], 1.)?
        .union(Region::ellipsoid([10., 0., 0.], [2., 1., 0.5])?)
        .union(Region::cone([20., 0., 0.], [20., 0., 4.], 0., 1.)?)
        .union(Region::cylinder([30., 0., 0.], [30., 0., 4. / 3.], 1.)?)
        .union(Region::prism(
            [40., 0., 0.],
            [
                [1., 0., 0.],
                [0.5, 1., 0.],
                [0., 0., -4. * std::f64::consts::PI / 3.],
            ],
        )?);
    let mut sample = sampler(c, &union)?;
    let mut hits = [0i32; 5];
    for i in 0..25000 {
        let p = sample(6391, i, 1)?;
        assert!(union.contains(p, &c)?);
        hits[(p[0] / 10.).round() as usize] += 1;
    }
    assert!(hits.iter().all(|n| (n - 5000).abs() < 300), "{hits:?}");
    Ok(())
}

#[test]
fn nearest_image_resolves_a_half_period_before_rounding() -> Result<()> {
    for cell in [
        Cell::orthorhombic([12., 13., 14.])?,
        Cell::new([[12., 0., 0.], [2., 13., 0.], [1., 3., 14.]])?,
    ] {
        for sign in [-1., 1.] {
            let a = [sign * 2_f64.powi(-55), 0., 0.];
            let b = [6., 0., 0.];
            assert_eq!(cell.nearest_displacement(a, b)?, [sign * 6., 0., 0.]);
            assert_eq!(cell.nearest_displacement(b, a)?, [-sign * 6., 0., 0.]);
        }
    }
    // A non-dyadic cell can round the fractional separation toward
    // the wrong image, even for moderate absolute coordinates.
    let cell = Cell::orthorhombic([10.1, 13., 14.])?;
    assert_eq!(
        cell.nearest_displacement([0.; 3], [25.25, 0., 0.])?[0],
        (-3.0_f64).mul_add(10.1, 25.25)
    );
    let cell = Cell::new([[-3.1, 0., 0.], [0., 13., 0.], [0., 0., 14.]])?;
    let b = [-1.24e16, 0., 0.];
    assert_eq!(
        cell.nearest_displacement([0.; 3], b)?[0],
        (-4e15_f64).mul_add(-3.1, b[0])
    );
    Ok(())
}
