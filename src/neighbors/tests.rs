use super::*;
use crate::geometry::sub;
use std::collections::BTreeSet;

struct TestRange<const HALF: bool>(f64);
impl<const H: bool> Range for TestRange<H> {
    const ORDER: PairOrder = if H {
        PairOrder::ByOwner
    } else {
        PairOrder::Directed
    };
    const SHORT_ROW_LIMIT: usize = if H { 4 } else { 0 };
    fn maximum(&self) -> f64 {
        self.0
    }
    fn cutoff(&self, i: usize, j: usize) -> f64 {
        if (i + j) % 3 == 1 {
            self.0 * 0.7
        } else {
            self.0
        }
    }
}

fn check<const HALF: bool>(cell: Cell, p: &[Vec3], r: f64, skin: f64) {
    let model = TestRange::<HALF>(r);
    let mut list = Neighbors::default();
    let mut bins = Builder::default();
    list.rebuild(
        &mut bins,
        &mut Team::new(1).unwrap(),
        &cell,
        p,
        &model,
        skin,
    )
    .unwrap();
    list.compact(&mut bins);
    let mut expected = BTreeSet::new();
    let mut actual = BTreeSet::new();
    for (i, &a) in p.iter().enumerate() {
        for &id in list.row(i) {
            let id = id as usize;
            // Infer the image from the packed position, independently
            // of both the integer ID and the refresh representation.
            let translation = |k: usize| {
                let q = list.coords[k].0[..3].try_into().unwrap();
                sub(q, p[list.owners[k]])
            };
            let shift = cell
                .fractional(sub(translation(id), translation(i)))
                .map(|v| v.round() as i32);
            assert!(actual.insert((i, list.owners[id], shift)));
        }
        for (j, &b) in p.iter().enumerate() {
            if HALF && i > j {
                continue;
            }
            let base = cell.fractional(sub(a, b)).map(|v| v.round() as i32);
            let limit = (model.cutoff(i, j) + skin).powi(2);
            for x in -9..=9 {
                for y in -9..=9 {
                    for z in -9..=9 {
                        let shift = [x + base[0], y + base[1], z + base[2]];
                        if i == j && (shift == [0; 3] || HALF && shift < [0; 3]) {
                            continue;
                        }
                        let d = add(sub(b, a), cell.cartesian(shift.map(f64::from)));
                        if dot(d, d) <= limit {
                            expected.insert((i, j, shift));
                        }
                    }
                }
            }
        }
    }
    assert!(
        expected == actual,
        "first mismatch: {:?}",
        expected.symmetric_difference(&actual).next()
    );

    // Check both layouts against the full image map after a drift.
    // Even when no edge reads a global point, a local range always
    // stores the private center. Compute its reference independently.
    let drifted: Vec<_> = p
        .iter()
        .enumerate()
        .map(|(i, &r)| add(r, [0.01 * i as f64, -0.02, 0.1]))
        .collect();
    let fresh: Vec<_> = list
        .owners
        .iter()
        .zip(&list.shifts)
        .map(|(&owner, shift)| {
            let q = if list.rebased {
                sub(drifted[owner], p[owner])
            } else {
                drifted[owner]
            };
            let [x, y, z] = add(q, shift.0[..3].try_into().unwrap());
            Point([x, y, z, 0.])
        })
        .collect();
    let mut dense = vec![Point([f64::NAN; 4]); fresh.len()];
    refresh_points(
        &mut dense,
        &list.owners,
        &list.shifts,
        &drifted,
        list.rebased.then_some(&list.reference),
    );
    for (got, expected) in dense.iter().zip(&fresh) {
        assert_eq!(got.0, expected.0);
    }
    let mut local = PairImages::default();
    for rows in [p.len() / 3..p.len(), 0..1, 0..p.len().div_ceil(2)] {
        local.prepare(&list, rows.clone());
        list.local = false;
        list.coords.fill(Point([f64::NAN; 4]));
        list.refresh(&drifted);
        for i in 0..p.len() {
            for &id in list.row(i) {
                let j = id as usize;
                assert_eq!(list.coords[i].0, fresh[i].0);
                assert_eq!(list.coords[j].0, fresh[j].0);
            }
        }
        // The local path must not use a stale global center or ghost.
        list.coords.fill(Point([f64::NAN; 4]));
        list.local = true;
        list.refresh(&drifted);
        let view = local.refresh(&list, &drifted, rows.start);
        for i in rows {
            assert_eq!(view.center(i).0, fresh[i].0);
            assert_eq!(list.row(i).len(), view.row(i).len());
            for (offset, (&a, &b)) in list.row(i).iter().zip(view.row(i)).enumerate() {
                let (a, b) = (a as usize, b as usize);
                assert_eq!(list.owners[a], view.owners[b]);
                assert_eq!(fresh[a].0, view.coords[b].0);
                assert_eq!(
                    view.delta(i, b),
                    std::array::from_fn(|k| fresh[a].0[k] - fresh[i].0[k])
                );
                let (order, delta) = list.exact_distance(&drifted, i, a, r, 0.);
                assert_eq!(order.is_lt().then_some(delta), view.inside(i, offset, r));
            }
        }
    }
}

#[test]
fn exact_boundary_image_sets_including_self_replicas() {
    struct Uniform<const HALF: bool, const IMAGES: bool = false>(
        f64,
        #[cfg(target_arch = "x86_64")] bool,
    );
    impl<const H: bool, const I: bool> Uniform<H, I> {
        fn new(cutoff: f64, _wide: bool) -> Self {
            Self(
                cutoff,
                #[cfg(target_arch = "x86_64")]
                _wide,
            )
        }
    }
    impl<const H: bool, const I: bool> Range for Uniform<H, I> {
        const ORDER: PairOrder = if I {
            PairOrder::ByImage
        } else if H {
            PairOrder::ByOwner
        } else {
            PairOrder::Directed
        };
        fn maximum(&self) -> f64 {
            self.0
        }
        fn cutoff(&self, _: usize, _: usize) -> f64 {
            self.0
        }
        #[cfg(target_arch = "x86_64")]
        fn search_cpu(&self) -> Option<crate::avx512::Avx512> {
            if self.1 {
                crate::avx512::Avx512::detect()
            } else {
                None
            }
        }
    }
    // Independent fixed-point enumeration, units of 2^-53 A.
    let unit = (1_u64 << 53) as f64;
    let fx = |x: f64| {
        let v = (x * unit) as i128;
        assert_eq!(v as f64 / unit, x);
        v
    };
    let k = 1_000_000_018. / 1_073_741_824.;
    let r: f64 = 5. * k;
    let h = [[r, 0., 0.], [3. * k, 4. * k, 0.], [-k, k / 2., -4. * k]];
    let cell = Cell::new(h).unwrap();
    let p = [
        [0.; 3],
        [3. * k, 0., 0.5],
        [1., 2., 3.],
        [r * 2. + 1., 2., 4.],
    ];
    for radius in [r.next_down(), r, r.next_up()] {
        let mut expected = BTreeSet::new();
        for (i, &a) in p.iter().enumerate() {
            for (j, &b) in p.iter().enumerate() {
                // Inverse row norms times the largest possible distance
                // plus the fractional offsets bound these indices by 6.
                for x in -6..=6 {
                    for y in -6..=6 {
                        for z in -6..=6 {
                            let n = [x, y, z];
                            if i == j && n == [0; 3] {
                                continue;
                            }
                            let d2: i128 = (0..3)
                                .map(|aidx| {
                                    let t: i128 =
                                        (0..3).map(|vo| i128::from(n[vo]) * fx(h[vo][aidx])).sum();
                                    (fx(b[aidx]) - fx(a[aidx]) + t).pow(2)
                                })
                                .sum();
                            if d2 <= fx(radius).pow(2) {
                                assert!(expected.insert((i, j, n)));
                            }
                        }
                    }
                }
            }
        }
        let cutoff = radius - 0.5;
        for (half, wide, images) in [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (true, false, true),
            (true, true, true),
        ] {
            let mut list = Neighbors::default();
            if images {
                list.build(&cell, &p, &Uniform::<true, true>::new(cutoff, wide), 0.5)
                    .unwrap();
            } else if half {
                list.build(&cell, &p, &Uniform::<true>::new(cutoff, wide), 0.5)
                    .unwrap();
            } else {
                list.build(&cell, &p, &Uniform::<false>::new(cutoff, wide), 0.5)
                    .unwrap();
            }
            let mut actual = BTreeSet::new();
            for i in 0..p.len() {
                for &id in list.row(i) {
                    let j = id as usize;
                    let owner = list.owners[j];
                    let image = sub(list.images[j], list.images[i]);
                    let n = image.map(|v| v as i32);
                    assert!(actual.insert((i, owner, n)));
                    if half {
                        assert!(actual.insert((owner, i, n.map(|a| -a))));
                    }
                }
            }
            assert_eq!(actual, expected, "{half} {wide} {radius}");
        }
    }
}

#[test]
fn exhaustive_periodic_images() {
    for cell in [
        Cell::orthorhombic([2.5, 3.0, 4.0]).unwrap(),
        Cell::new([[2.2, -0.1, 0.2], [3.3, 1.8, 0.1], [-1.9, 0.1, 3.4]]).unwrap(),
        Cell::new([[11., -2., 1.], [2., 8., 1.], [0.9, -1., -12.]]).unwrap(),
        Cell::orthorhombic([100., 200., 300.]).unwrap(),
    ] {
        let mut rng = crate::random::Stream::new(44, 0);
        let mut p: Vec<Vec3> = (0..17)
            .map(|_| cell.cartesian(std::array::from_fn(|_| rng.normal() * 1.7)))
            .collect();
        p[0] = [0.; 3];
        p[1] = [0.4, 0., 0.];
        check::<false>(cell, &p, 4.1, 0.5);
        check::<true>(cell, &p, 4.1, 0.5);
    }
    if let Some(root) = std::env::var_os("RMD_CUTOFF_IMAGES") {
        super::reduced::check_model_images(std::path::Path::new(&root));
    }
}

#[test]
fn private_centers_even_on_empty_lists() {
    let cell = Cell::orthorhombic([40.; 3]).unwrap();
    let mut p: Vec<_> = (0..4).map(|i| [10. * i as f64, 0., 0.]).collect();
    check::<false>(cell, &p, 2., 0.5);
    check::<true>(cell, &p, 2., 0.5);
    p[3][0] = 39.;
    check::<true>(cell, &p, 2., 0.5);
    check::<false>(cell, &p, 2., 0.5);
}

#[test]
fn large_image_offsets_on_bin_boundaries() {
    let cell = Cell::orthorhombic([10., 2., 2.]).unwrap();
    let p = [[2., 0., 0.], [1., 1., 1.], [40964., 0., 0.]];
    check::<false>(cell, &p, 2., 0.);
    check::<true>(cell, &p, 1.5, 0.5);

    // A left-handed lattice with strong shear, dyadic positions and
    // different, large lattice translations for every particle.
    let cell = Cell::new([[8., 0., 0.], [22., 2., 0.], [7., 1., -8.]]).unwrap();
    let p: Vec<_> = (0..13)
        .map(|k| {
            let t = f64::from(k - 7);
            cell.cartesian([t * 62317. + t / 16., t * -9019., t * t * 15379. + t / 8.])
        })
        .collect();
    check::<false>(cell, &p, 3.75, 0.25);
    check::<true>(cell, &p, 3.75, 0.25);
}

#[test]
fn parallel_rebuilds_preserve_row_order() {
    let cell = Cell::new([[25., 0., 0.], [-5., 24., 0.], [1., 4., 22.]]).unwrap();
    let mut rng = crate::random::Stream::new(101, 6);
    let positions: Vec<_> = (0..297)
        .map(|_| cell.cartesian(std::array::from_fn(|_| rng.normal())))
        .collect();
    let mut builder = Builder::default();
    let mut team = Team::new(5).unwrap();
    let mut serial = Neighbors::default();
    let mut parallel = Neighbors::default();
    // Alternate large and small stencils to vary team participation
    // and exercise reuse of the serial and parallel output buffers.
    for r in [6., 0.1, 3., 0.7, 8., 1., 2., 9.] {
        let model = TestRange::<true>(r);
        serial.build(&cell, &positions, &model, 0.3).unwrap();
        parallel
            .rebuild(&mut builder, &mut team, &cell, &positions, &model, 0.3)
            .unwrap();
        assert_eq!(serial.offsets, parallel.offsets);
        assert!(serial.edges == parallel.edges);
    }
    assert_eq!(builder.blocks.len(), 5);
}

#[test]
fn alternating_serial_and_parallel_builds_reuse_the_same_storage() {
    let workers = if std::env::var_os("RMD_MANY_WORKERS").is_some() {
        33
    } else {
        5
    };
    let mut team = Team::new(workers).unwrap();
    let mut builder = Builder::default();
    let mut parallel = Neighbors::default();
    let cell = Cell::new([[25., -1., 0.], [5., 27., 0.], [1., 4., -24.]]).unwrap();
    let mut rng = crate::random::Stream::new(305, 8);
    let mut positions: Vec<_> = (0..577)
        .map(|_| cell.cartesian(std::array::from_fn(|_| rng.normal() * 4.)))
        .collect();
    let mut visit = |n, r, separation| {
        positions[1] = add(positions[0], [separation, 0., 0.]);
        let p = &positions[..n];
        let model = TestRange::<false>(r);
        let mut serial = Neighbors::default();
        serial.build(&cell, p, &model, 0.3).unwrap();
        parallel
            .rebuild(&mut builder, &mut team, &cell, p, &model, 0.3)
            .unwrap();
        assert_eq!(serial.offsets, parallel.offsets);
        assert_eq!(serial.edges, parallel.edges);
        assert_eq!(serial.contacts, parallel.contacts);
        // Growing after a short build must discard stale ghost owners.
        assert!(parallel.owners[..n].iter().copied().eq(0..n));
        assert_eq!(serial.owners, parallel.owners);
        serial.check_contacts(p).unwrap();
        parallel.check_contacts(p).unwrap();
        assert_eq!(serial.corrections, parallel.corrections);
        assert_eq!(parallel.has_corrections(), separation < 1e-6);
        // A serial dispatch gives the whole input to block zero.
        builder.blocks[0].rows == (0..n)
    };
    for n in [577, 342, 113, 401] {
        assert!(!visit(n, 12., 1e-8));
        // The first short search can still use the previous length
        // estimate. Its empty result forces a serial search next.
        visit(2, 0.1, 5.);
        assert!(visit(2, 0.1, 1e-8));
        assert!(visit(2, 0.1, 5.));
        assert!(!visit(n, 7.5, 5.));
    }
    assert_eq!(builder.blocks.len(), workers);
}

#[test]
fn inclusive_and_crossing() {
    let cell = Cell::orthorhombic([4.; 3]).unwrap();
    check::<false>(cell, &[[0.; 3], [1., 0., 0.]], 3.5, 0.5);
    let mut list = Neighbors::default();
    let mut p = [[3.95, 0., 0.], [0.6, 0., 0.]];
    list.build(&cell, &p, &TestRange::<false>(1.), 0.5).unwrap();
    p[0][0] += 0.15;
    list.refresh(&p);
    assert_eq!(list.row(0).len(), 1);
    assert!((list.delta(0, list.row(0)[0] as usize)[0] - 0.5).abs() < 1e-14);
}
#[cfg(target_arch = "x86_64")]
#[test]
fn compressed_rows_match_portable_for_varied_tails() {
    use crate::avx512::Avx512;
    let Some(token) = Avx512::detect() else {
        return;
    };
    struct Uniform<const HALF: bool>(f64, Option<Avx512>, Option<f64>);
    impl<const H: bool> Range for Uniform<H> {
        const ORDER: PairOrder = if H {
            PairOrder::ByImage
        } else {
            PairOrder::Directed
        };
        fn maximum(&self) -> f64 {
            self.0
        }
        fn cutoff(&self, _i: usize, _j: usize) -> f64 {
            self.0
        }
        fn search_cpu(&self) -> Option<Avx512> {
            self.1
        }
        fn grouping(&self) -> Grouping<'_> {
            self.2.map_or(Grouping::None, |r| Grouping::Uniform(r, &[]))
        }
    }
    let mut rng = crate::random::Stream::new(73, 98);
    let mut bins = Builder::default();
    let mut team = Team::new(4).unwrap();
    let mut c = Neighbors::default();
    let mut counts = [0; 4];
    let direct = Cell::orthorhombic([512.; 3]).unwrap();
    let mut half = Neighbors::default();
    for n in 1..=57 {
        let cell = Cell::new([[8., 0.3, -1.], [2.5, 6.1, 1.3], [2.1, 0., 4.7]]).unwrap();
        let p: Vec<_> = (0..n)
            .map(|_| cell.cartesian(std::array::from_fn(|_| rng.normal() * 2.2)))
            .collect();
        for r in [1.1, 4., 7.6] {
            let mut a = Neighbors::default();
            let mut b = Neighbors::default();
            a.build(&cell, &p, &Uniform::<false>(r, None, None), 0.3)
                .unwrap();
            b.build(&cell, &p, &Uniform::<false>(r, Some(token), None), 0.3)
                .unwrap();
            assert_eq!(a.offsets, b.offsets);
            assert!(a.edges == b.edges);
            assert!(a.contacts == b.contacts);
            // Disjoint, overlapping and identical angular and
            // outer skins must leave room for every angular packet.
            for inner in [0.6 * r, r - 0.1, r] {
                let grouped = Uniform::<false>(r, Some(token), Some(inner));
                c.rebuild(&mut bins, &mut team, &cell, &p, &grouped, 0.3)
                    .unwrap();
                assert_eq!(a.offsets, c.offsets);
                assert_eq!(a.contacts, c.contacts);
                for compact in [false, true] {
                    if compact {
                        c.compact(&mut bins);
                    }
                    for i in 0..n {
                        let row = c.grouped_row(i).unwrap();
                        for (&original, (id, shell)) in a.row(i).iter().zip(row) {
                            let j = original as usize;
                            assert_eq!(a.owners[j], c.owners[id as usize]);
                            assert_eq!(a.images[j], c.images[id as usize]);
                            let d = a.delta(i, j);
                            let d2 = dot(d, d);
                            let expected = usize::from(d2 > inner * inner)
                                + usize::from(d2 > (inner + 0.3).powi(2) + a.distance_guard);
                            let expected = expected + usize::from(expected == 2 && d2 > r * r);
                            assert_eq!(shell, expected);
                            counts[shell] += 1;
                        }
                    }
                    for &(i, j) in &c.contacts {
                        let d = c.delta(i as usize, j as usize);
                        assert!(dot(d, d) <= c.contact_limit2);
                    }
                }
            }
        }
        // Reuse the same bins and list across changes between real points
        // and replicas. Half lists must use the right order in either case.
        for cell in [&direct, &cell, &direct] {
            let mut reference = Neighbors::default();
            reference
                .build(cell, &p, &Uniform::<true>(4., None, None), 0.3)
                .unwrap();
            let model = Uniform::<true>(4., Some(token), None);
            half.rebuild(&mut bins, &mut team, cell, &p, &model, 0.3)
                .unwrap();
            assert_eq!(half.offsets, reference.offsets);
            assert_eq!(half.edges, reference.edges);
            assert_eq!(half.contacts, reference.contacts);
            for (ghost, &owner) in half.owners.iter().enumerate().skip(n) {
                assert!(sub(half.images[ghost], half.images[owner]) > [0.; 3]);
            }
        }
    }
    assert!(counts.into_iter().all(|n| n > 0));
}

#[test]
fn copies_block_edges_in_row_order_across_empty_ranges_and_resizes() {
    // Exercise both serial and parallel concatenation with uneven work.
    // The last edge belongs to a nonempty row followed by an empty one.
    let max = if std::env::var_os("RMD_MANY_WORKERS").is_some() {
        33
    } else {
        5
    };
    let mut team = Team::new(max).unwrap();
    let mut lists = Neighbors::default();
    for count in [2, max, 3, 5] {
        let mut blocks: Vec<_> = (0..count).map(|_| Block::default()).collect();
        for (pass, size) in [0, 1, 4096, 4095, 4097, 65536, 0, 65535, 8192, 127]
            .into_iter()
            .enumerate()
        {
            let mut reference = Vec::new();
            let mut offsets = Vec::new();
            let mut remaining = size;
            for (j, b) in blocks.iter_mut().enumerate() {
                b.edges.clear();
                b.offsets.clear();
                let n = if j + 1 == count {
                    remaining
                } else if (j + pass).is_multiple_of(3) {
                    0
                } else {
                    remaining / 3
                };
                remaining -= n;
                for m in [0, n / 4, 0, n - n / 4, 0] {
                    offsets.push(reference.len());
                    b.offsets.push(b.edges.len());
                    for _ in 0..m {
                        let edge = (pass as u32) << 24 | (j as u32) << 16 | b.edges.len() as u32;
                        b.edges.push(edge);
                        reference.push(edge);
                    }
                }
            }
            assert_eq!(reference.len(), size);
            lists.offsets.clear();
            lists.concatenate(&mut team, &blocks);
            assert_eq!(lists.edges, reference);
            assert_eq!(lists.offsets, offsets);
        }
    }
}

#[test]
fn raw_replica_slabs_include_both_faces_in_order() {
    // Look at every candidate before the spherical search and compaction.
    // These arguments are exact dyadics, far enough apart for the outward
    // rounding guard to add no replica beyond a face.
    let cell = Cell::new([[0., 2., 0.], [4., 0., 0.], [0., 0., 8.]]).unwrap();
    let mut list = Neighbors::default();
    let mut bins = Builder::default();
    let mut team = Team::new(3).unwrap();
    for far in [false, true] {
        let home: Vec<_> = (0..16)
            .map(|i| [i, (5 * i) % 16, (7 * i + i / 4) % 16])
            .collect();
        let wraps: Vec<_> = (0..16)
            .map(|i| {
                if far {
                    [i - 6, 4 - 2 * i, i % 3 + 2]
                } else {
                    [0; 3]
                }
            })
            .collect();
        let p: Vec<_> = home
            .iter()
            .zip(&wraps)
            .map(|(u, t)| {
                cell.cartesian(std::array::from_fn(|a| {
                    f64::from(u[a]) / 16. + f64::from(t[a])
                }))
            })
            .collect();
        // Widths from 1/64 to six cell lengths. Enumerate in integers
        // with lengths and radii scaled by 16, independently of binning.
        for r in [2, 8, 16, 32, 64, 128, 192] {
            let range = TestRange::<true>(f64::from(r) / 32.);
            list.rebuild(&mut bins, &mut team, &cell, &p, &range, range.maximum())
                .unwrap();
            let mut j = p.len();
            for (i, u) in home.iter().enumerate() {
                assert_eq!(list.images[i], wraps[i].map(|q| f64::from(-q)));
                for a in -7..=7 {
                    for b in -4..=4 {
                        for c in -2..=2 {
                            let s = [a, b, c];
                            if s == [0; 3]
                                || [2, 4, 8].into_iter().enumerate().any(|(axis, length)| {
                                    let x = length * (u[axis] + 16 * s[axis]);
                                    x < -r || x > 16 * length + r
                                })
                            {
                                continue;
                            }
                            assert_eq!(list.owners[j], i);
                            assert_eq!(
                                list.images[j],
                                std::array::from_fn(|k| f64::from(s[k] - wraps[i][k]))
                            );
                            assert_eq!(bins.packed.positive[j], s > [0; 3]);
                            j += 1;
                        }
                    }
                }
            }
            assert_eq!(j, list.owners.len());
        }
    }
}

// Poison all coordinates between the build and refresh. Only the two
// endpoints of each stored edge need to be current. Exercise switching
// between different occupied rows, ghost IDs, density and list lifetimes.
#[test]
fn refresh_every_buffered_endpoint() {
    fn check_rows<const HALF: bool>() {
        const N: usize = 160;
        let cell = Cell::new([[64., 0., 0.], [5., 256., 0.], [-7., 2., 256.]]).unwrap();
        let mut team = Team::new(4).unwrap();
        let mut bins = Builder::default();
        let mut list = Neighbors::default();
        let mut checked_sparse = false;
        for (pairs, images, compact, distant) in [
            (0, true, true, false),
            (80, false, true, false),
            (2, false, true, false),
            (2, true, false, false),
            (0, false, true, false),
            (4, true, true, false),
            (0, true, true, true),
        ] {
            let mut p: Vec<_> = (0..N)
                .map(|i| {
                    [
                        32.,
                        12. + 16. * (i % 10) as f64,
                        12. + 16. * (i / 10) as f64,
                    ]
                })
                .collect();
            for i in 0..pairs {
                p[N - 1 - i] = add(p[i], [2.25, 0., 0.]);
            }
            // Keep every translation and increment dyadic. Even the
            // distant cases admit an exact single-operation reference.
            let shift = if distant {
                64. * (1_u64 << 30) as f64
            } else {
                0.
            };
            if images {
                p[31] = [0.25 + shift, 12., 12.];
                p[2] = [63.5 - shift, 12., 12.];
                p[143] = [64.5, 12., 12.];
            }
            list.rebuild(&mut bins, &mut team, &cell, &p, &TestRange::<HALF>(6.), 0.8)
                .unwrap();
            // The only nonempty groups are dimers and at most
            // one triangle across a face. Every row is short.
            if HALF {
                let sources: Vec<_> = (0..N)
                    .flat_map(|i| std::iter::repeat_n(i as u32, list.row(i).len()))
                    .collect();
                assert_eq!(list.sources, sources);
            } else {
                assert!(list.sources.is_empty());
            }
            if !HALF {
                // Real grouped NEP rows may use the top bits of the ID.
                list.grouped = true;
                for e in &mut list.edges {
                    *e |= 3 << GROUP_SHIFT;
                }
            }
            if compact {
                list.compact(&mut bins);
            }
            assert_eq!(list.owners.len() > N, images);
            let mut active = vec![false; list.coords.len()];
            // Missing SIMD lanes can read position zero.
            active[0] = !list.edges.is_empty();
            for (i, pair) in list.offsets.windows(2).enumerate() {
                for &e in &list.edges[pair[0]..pair[1]] {
                    active[i] = true;
                    active[(e & ID_MASK) as usize] = true;
                }
            }
            // The refresh set includes ghosts. Force assignments must
            // see only real rows, even at the last or an empty range.
            if !list.live.is_empty() {
                checked_sparse = true;
                let ids: Vec<_> = active
                    .iter()
                    .enumerate()
                    .filter(|&(_, &set)| set)
                    .map(|(i, _)| i as u32)
                    .collect();
                assert_eq!(list.live, ids);
                let owners = ids.partition_point(|&i| i < N as u32);
                for i in 0..=N {
                    let k = ids.partition_point(|&id| id < i as u32);
                    assert_eq!(list.sparse_rows(&(0..i)), Some(&ids[..k]));
                    assert_eq!(list.sparse_rows(&(i..N)), Some(&ids[k..owners]));
                    assert_eq!(list.sparse_rows(&(i..i)), Some(&[][..]));
                }
            }
            for (i, v) in p.iter_mut().enumerate() {
                *v = add(*v, [i as f64 / 2048., 0.0625, -0.125]);
            }
            list.coords.fill(Point([f64::NAN; 4]));
            list.refresh(&p);
            list.check_contacts(&p).unwrap();
            for (j, &needed) in active.iter().enumerate() {
                if needed {
                    let expected = add(p[list.owners[j]], cell.cartesian(list.images[j]));
                    assert_eq!(&list.coords[j].0[..3], expected);
                }
            }
            if images {
                p[143] = add(p[31], [64. - shift, 0., 0.]);
                list.refresh(&p);
                assert!(list.check_contacts(&p).is_err());
            }
        }
        assert!(checked_sparse);
    }
    check_rows::<true>();
    check_rows::<false>();
}

#[test]
fn short_edge_views_switch_to_rows_for_dense_pockets() {
    fn lj() -> crate::pair::Lj {
        crate::pair::Lj::new(1., 1., 6.).unwrap()
    }
    check_edge_views(crate::pair::Pair(lj()), 8);
    #[cfg(target_arch = "x86_64")]
    if let Some(cpu) = crate::avx512::Avx512::detect() {
        check_edge_views(crate::pair_avx512::Wide(lj(), cpu), 3);
    }
}

fn check_edge_views<P: Range>(model: P, largest: usize) {
    const N: usize = 96;
    let cell = Cell::new([[2048., 0., 0.], [1., 48., 0.], [0., 1., 72.]]).unwrap();
    let mut list = Neighbors::default();
    let mut bins = Builder::default();
    let mut team = Team::new(4).unwrap();
    let mut images = PairImages::default();

    // k nearby atoms have k(k-1) directed edges or half as many on a half list.
    // Put the pocket in the middle so the worker subranges include
    // leading and trailing empty rows as well as a nonzero base.
    for k in [8, 9, 2, 3, 0, 4, 7, 16, 5] {
        let p: Vec<_> = (0..N)
            .map(|i| {
                let x = if (40..40 + k).contains(&i) {
                    640. + (i - 40) as f64 * 0.25
                } else {
                    16. * i as f64
                };
                [x, 24., 36.]
            })
            .collect();
        list.rebuild(&mut bins, &mut team, &cell, &p, &model, 0.5)
            .unwrap();
        list.compact(&mut bins);
        assert_eq!(
            list.edges.len(),
            k * k.saturating_sub(1) / if P::HALF { 2 } else { 1 }
        );
        let short = (2..=largest).contains(&k);
        assert_eq!(!list.sources.is_empty(), short);

        for local in [false, true] {
            list.local = local;
            for rows in [0..40, 0..N, 39..42, 42..44, 44..N, N..N] {
                if local {
                    images.prepare(&list, rows.clone());
                }
                let view = images.refresh(&list, &p, rows.start);
                let batch = view.short_edges(rows.end);
                assert_eq!(batch.is_some(), short);
                if let Some((sources, edges)) = batch {
                    let expected: Vec<_> = rows
                        .flat_map(|i| view.row(i).iter().map(move |&j| (i as u32, j)))
                        .collect();
                    assert!(
                        sources
                            .iter()
                            .copied()
                            .zip(edges.iter().copied())
                            .eq(expected)
                    );
                    assert_eq!(sources.len(), edges.len());
                }
            }
        }
        list.local = false;
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn vector_binning_matches_scalar_in_tilted_and_distant_cells() {
    use crate::avx512::Avx512;
    let Some(token) = Avx512::detect() else {
        return;
    };
    struct R(Option<Avx512>);
    impl Range for R {
        const ORDER: PairOrder = PairOrder::Directed;
        fn maximum(&self) -> f64 {
            3.4
        }
        fn cutoff(&self, _: usize, _: usize) -> f64 {
            3.4
        }
        fn search_cpu(&self) -> Option<Avx512> {
            self.0
        }
    }
    let mut random = crate::random::Stream::new(5523, 3);
    let mut old = Neighbors::default();
    let mut new = Neighbors::default();
    let mut a = Builder::default();
    let mut b = Builder::default();
    let mut t = Team::new(1).unwrap();
    let mut at = 0;
    for h in [
        [[10., 0., 0.], [0., 12., 0.], [0., 0., 14.]],
        [[10.1, -3.3, 1.4], [2.5, 12.4, 1.3], [2.1, 0., 15.7]],
        [[8., -6., 1.], [2., 8., 0.], [1., 2., -8.]],
        [[8., 1e-7, 1.], [2.5, 6.1, 1.3], [2.1, 0., 4.7]],
        [
            [22.155, 5.23, 6.7],
            [1.239, -21.562, 0.],
            [5.005, 1.074, 31.9425],
        ],
        [[30., 0., 0.], [6.88, 1.1, 0.], [12.33, 1.112, 15.2]],
    ] {
        let c = Cell::new(h).unwrap();
        for far in [0., 1., 2., 22., 1e3, 1e9, 1e11] {
            for n in 1..=49 {
                let mut p: Vec<_> = (0..n)
                    .map(|_| {
                        c.cartesian(std::array::from_fn(|_| {
                            let t = random.normal().clamp(-1., 1.);
                            0.5 + random.normal() * 0.13 + far * t
                        }))
                    })
                    .collect();
                match n % 6 {
                    0 => p[n / 3] = [0.; 3],
                    1 => p[0] = [0.000001, 3.0000000001, -0.0001],
                    2 => p[n / 2] = [f64::from_bits(1), -2.0_f64.powi(-50), 0.],
                    _ => {}
                }
                old.rebuild(&mut a, &mut t, &c, &p, &R(None), 0.5).unwrap();
                new.rebuild(&mut b, &mut t, &c, &p, &R(Some(token)), 0.5)
                    .unwrap();
                assert_eq!(a.packed.wrapped, b.packed.wrapped);
                assert_eq!(a.packed.bin, b.packed.bin);
                assert_eq!(a.packed.offsets, b.packed.offsets);
                assert_eq!(old.owners, new.owners);
                assert_eq!(old.images, new.images);
                assert_eq!(old.rebased, new.rebased);
                assert_eq!(old.pair_guard, new.pair_guard);
                assert_eq!(old.offsets, new.offsets);
                assert_eq!(old.edges, new.edges);
                assert_eq!(old.contacts, new.contacts);
                for (i, &image) in new.images.iter().enumerate() {
                    assert_eq!(old.shifts[i].0, new.shifts[i].0);
                    assert_eq!(old.coords[i].0, new.coords[i].0);
                    if new.rebased && i < n {
                        let refq = crate::exact::reference_point(p[i], image, &h);
                        assert_eq!(refq, new.coords[i].0[..3]);
                        at += 1;
                    }
                }
            }
        }
    }
    assert!(at > 30000, "{at}");
    eprintln!("{at} rebased points");
}

// Verify the connected components independently by graph traversal.
// Permuting these chains changes which end of each bridge is seen first.
#[test]
fn cancel_only_common_shifts_in_connected_packed_components() {
    fn check<const HALF: bool>(cutoff: f64) {
        const LEN: usize = 32;
        let cell = Cell::new([[512., 0., 0.], [0.25, 96., 0.], [0.125, 0., 64.]]).unwrap();
        let mut bins = Builder::default();
        let mut team = Team::new(3).unwrap();
        let mut list = Neighbors::default();
        for order in [1, 37, 127] {
            for compact in [false, true] {
                for distant in [false, true] {
                    let mut p: Vec<_> = (0..4 * LEN)
                        .map(|k| {
                            let t = (k * order) % (4 * LEN);
                            let (layer, i) = (t / LEN, t % LEN);
                            let x = match layer {
                                0 => -12.,
                                // A genuine shift midway along the chain fixes both halves.
                                1 if i < LEN / 2 => -10.,
                                1 => 502.,
                                // Alternating sides of the face create packed ghosts.
                                2 if i % 2 == 0 => -0.5,
                                2 => 0.5,
                                _ if distant => 512. * 12345. - 4.,
                                _ => 35.,
                            };
                            [x, 10. + 2. * i as f64, 12. + 12. * layer as f64]
                        })
                        .collect();
                    list.rebuild(
                        &mut bins,
                        &mut team,
                        &cell,
                        &p,
                        &TestRange::<HALF>(cutoff),
                        0.4,
                    )
                    .unwrap();
                    if !HALF {
                        for id in &mut list.edges {
                            *id |= 2 << GROUP_SHIFT;
                        }
                    }
                    if compact {
                        list.compact(&mut bins);
                    }
                    let mut adjacent = vec![vec![]; list.owners.len()];
                    for (i, w) in list.offsets.windows(2).enumerate() {
                        for &id in &list.edges[w[0]..w[1]] {
                            let j = (id & ID_MASK) as usize;
                            adjacent[i].push(j);
                            adjacent[j].push(i);
                        }
                    }
                    let mut expected = list.images.clone();
                    let mut seen = vec![false; adjacent.len()];
                    let mut counts = [0; 2];
                    for i in 0..adjacent.len() {
                        if adjacent[i].is_empty() || seen[i] {
                            continue;
                        }
                        let mut stack = vec![i];
                        let mut group = vec![];
                        while let Some(k) = stack.pop() {
                            if !std::mem::replace(&mut seen[k], true) {
                                group.push(k);
                                stack.extend(&adjacent[k]);
                            }
                        }
                        if group.iter().all(|&k| list.images[i] == list.images[k]) {
                            for k in group {
                                expected[k] = [0.; 3];
                            }
                            if list.images[i] != [0.; 3] {
                                counts[0] += 1;
                            }
                        } else {
                            counts[1] += 1;
                        }
                    }
                    assert!(counts.into_iter().all(|count| count > 0));
                    list.remove_common_shifts(&mut bins);
                    assert_eq!(list.images, expected);
                    for step in 0..=1 {
                        if step == 1 {
                            for (i, q) in p.iter_mut().enumerate() {
                                q[0] += (i % 7) as f64 / 64.;
                            }
                            list.refresh(&p);
                        }
                        for (i, &used) in seen.iter().enumerate() {
                            if used {
                                let expected_q =
                                    add(p[list.owners[i]], cell.cartesian(expected[i]));
                                assert_eq!(list.coords[i].0, Point::from(expected_q).0);
                            }
                        }
                    }
                }
            }
        }
    }
    for cutoff in [3.1, 11.4] {
        check::<true>(cutoff);
        check::<false>(cutoff);
    }
}

// Exhaust every undirected graph on four centers and a ghost.
// Check connected groups by transitive closure. Include constraints
// that only appear in the middle of a row and through shared slots.
#[test]
fn shift_cancellation_on_every_five_slot_graph() {
    const N: usize = 5;
    let mut list = Neighbors {
        coords: vec![Point([0.; 4]); N],
        shifts: vec![Point([0.; 4]); N],
        owners: vec![0, 1, 2, 3, 0],
        reference: vec![[0.; 3]; N - 1],
        ..Neighbors::default()
    };
    let mut bins = Builder::default();
    bins.packed.id.resize(N + 1, 0);
    for graph in 0..(1 << (N * (N - 1) / 2)) {
        let mut reach = [0; N];
        list.edges.clear();
        list.offsets.clear();
        let mut mask = 1;
        for i in 0..N {
            list.offsets.push(list.edges.len());
            for j in i + 1..N {
                if graph & mask != 0 {
                    list.edges.push(j as u32 | 3 << GROUP_SHIFT);
                    reach[i] |= 1 << j;
                    reach[j] |= 1 << i;
                }
                mask <<= 1;
            }
        }
        for k in 0..N {
            for i in 0..N {
                if reach[i] & (1 << k) != 0 {
                    reach[i] |= reach[k];
                }
            }
        }
        for choices in 0..(1 << N) {
            for offset in [0., 1.] {
                let shifts: [Vec3; N] =
                    std::array::from_fn(|i| [f64::from((choices >> i) & 1), -offset, 0.]);
                list.images.clear();
                list.images.extend_from_slice(&shifts);
                list.remove_common_shifts(&mut bins);
                for i in 0..N {
                    let labels = reach[i] & choices;
                    let moved = reach[i] != 0 && (labels == 0 || labels == reach[i]);
                    let expected = if moved { [0.; 3] } else { shifts[i] };
                    assert_eq!(
                        list.images[i], expected,
                        "graph {graph} labels {choices} at {i}"
                    );
                }
            }
        }
    }
}

// If the replica shift undoes the entire primary wrap, its exact
// build position is the original point. Subtracting the shift from
// the rounded primary can erase low bits of a non-dyadic coordinate.
#[test]
fn zero_image_ghost_recovers_owner_bits_after_rebasing() {
    let cell = Cell::orthorhombic([512., 32., 32.]).unwrap();
    let p = [
        [1.91, 8., 8.],
        [-1.91, 8., 8.],
        [20001. * 512. + 205., 8., 8.],
    ];
    let mut list = Neighbors::default();
    let mut workspace = Builder::default();
    list.rebuild(
        &mut workspace,
        &mut Team::new(1).unwrap(),
        &cell,
        &p,
        &TestRange::<false>(6.),
        0.5,
    )
    .unwrap();
    assert!(list.rebased);
    let [id] = list.row(0) else {
        panic!("expected one bond across the face")
    };
    let slot = *id as usize;
    assert!(slot >= p.len());
    assert_eq!(list.images[slot], [0.; 3]);
    assert_eq!(list.owners[slot], 1);
    assert_eq!(list.coords[slot].0, Point::from(p[1]).0);
    assert_eq!(list.shifts[slot].0, Point::from(p[1]).0);
}

// The fast path must be a proof about all integer images. At a tie,
// or when the diagonal bound is too pessimistic, keep periodic search.
#[test]
fn cartesian_bins_switch_only_when_all_nonzero_images_are_excluded() {
    fn check_shapes<const HALF: bool>() {
        let mut team = Team::new(3).unwrap();
        let mut bins = Builder::default();
        let mut list = Neighbors::default();
        for tilt in [0., 1.] {
            for sign in [1., -1.] {
                let cell = Cell::new([
                    [40. * sign, 0., 0.],
                    [6. * tilt, 20., 0.],
                    [-3. * tilt, 2. * tilt, 20.],
                ])
                .unwrap();
                // The column bound changes at a span of 26 with tilt and
                // 35 otherwise. Only the latter reaches the physical list edge.
                let tie: f64 = 35. - 9. * tilt;
                for x in [
                    tie - 0.125,
                    tie,
                    tie.next_down(),
                    tie.next_up(),
                    36.,
                    20.,
                    35.,
                    25.,
                ] {
                    let p = [[0., 0., 0.], [8., 8., 0.], [x, 0., 0.], [0.25, 2., 0.]];
                    let mut moved = p;
                    list.rebuild(
                        &mut bins,
                        &mut team,
                        &cell,
                        &p,
                        &TestRange::<HALF>(4.5),
                        0.5,
                    )
                    .unwrap();
                    assert_eq!(list.direct, x < tie.next_down());
                    assert_eq!(
                        list.row(0)
                            .iter()
                            .filter(|&&id| list.owners[id as usize] == 2)
                            .count(),
                        usize::from(x >= 35.)
                    );
                    list.compact(&mut bins);
                    for i in [0, 2] {
                        moved[i][0] += 0.125;
                    }
                    list.refresh(&moved);
                    for &id in list.row(0) {
                        let j = id as usize;
                        if list.owners[j] == 2 {
                            assert_eq!(list.delta(0, j), [x - 40., 0., 0.]);
                        }
                    }
                    check::<HALF>(cell, &p, 4.5, 0.5);
                }
            }
        }
    }
    check_shapes::<false>();
    check_shapes::<true>();
}

// Subtracting a common minimum and scaling can round both endpoints
// of a pair. Probe opposite sides of every bin edge, up to the cap.
#[test]
fn cartesian_stencil_covers_pairs_across_bin_edges() {
    for power in [-21, 0, 23] {
        let r = 2.0_f64.powi(power) * 1.03;
        let cell = Cell::orthorhombic([r * 100_000., r * 9., r * 7.]).unwrap();
        for offset in [-21.625, 0., 1.0e11] {
            let lo = offset * r;
            let mut p = vec![[lo; 3]; 75_000];
            p[1][0] = lo + 65_535.75 * r;
            let grid = Grid::new(&cell, r, &p).unwrap();
            let origin = grid.direct.unwrap();
            assert_eq!(grid.dims[0], 65_538);
            let bin = |x| grid.home(sub([x, lo, lo], origin)) / (grid.dims[1] * grid.dims[2]);
            for i in 1..65535 {
                let edge = lo + i as f64 / grid.scale[0];
                for x in [edge.next_down(), edge, edge.next_up()] {
                    // This outward step towards x guarantees distance < r
                    // for the original stored positions.
                    let y = (x + r).next_down();
                    assert!(bin(y).abs_diff(bin(x)) <= 1);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn nep_pair_shells_match_exhaustive_images_for_both_register_widths() {
    use crate::{
        Nep4, System,
        avx512::Avx512,
        nep::{Prepared, Wide},
    };
    let Some(cpu) = Avx512::detect() else { return };
    let source = include_str!("../../tests/fixtures/synthetic/nep/YC/nep.txt");
    // All coordinates and cutoffs are dyadic. Cover an angular maximum,
    // a ZBL maximum (2 A), and exact skin boundaries. The order of first
    // use deliberately differs from the order in the file.
    let limits = [
        [1.5, 1.],
        [3., 4.5],
        [5., 3.],
        [6., 4.],
        [5.5, 4.],
        [4., 3.5],
        [4., 3.],
        [6., 2.],
        [5., 2.5],
        [4., 4.],
    ];
    let fields = limits
        .iter()
        .map(|[r, a]| format!("{r} {a}"))
        .collect::<Vec<_>>()
        .join(" ");
    let model: Nep4 = source
        .replace("cutoff 7 4", &format!("cutoff {fields}"))
        .parse()
        .unwrap();
    let mut list = Neighbors::default();
    let mut builder = Builder::default();
    for width in [3, 10, 8, 9, 2] {
        let kinds: Vec<_> = (0..21).map(|i| width - 1 - i % width).collect();
        let species: Vec<_> = kinds.iter().map(|&i| &model.species()[i]).collect();
        for tilt in [0., 1.] {
            let cell =
                Cell::new([[6., 0., 0.], [tilt, 6.5, 0.], [-tilt, 0.5 * tilt, 5.25]]).unwrap();
            let p: Vec<_> = (0..21)
                .map(|i| {
                    [
                        1.25 * (i % 4) as f64,
                        1.5 * (i / 4 % 3) as f64,
                        2. * (i / 12) as f64,
                    ]
                })
                .collect();
            let state = System::new(cell, species.clone(), p.clone()).unwrap();
            let packed = Wide::new(Prepared::new(&model, &state).unwrap(), cpu);
            for (workers, skin) in [(1, 0.), (4, 0.5)] {
                let mut team = Team::new(workers).unwrap();
                list.rebuild(&mut builder, &mut team, &cell, &p, &packed, skin)
                    .unwrap();
                assert!(list.grouped, "lost shell tags at width {width}");
                list.compact(&mut builder);
                for (i, &a) in p.iter().enumerate() {
                    let mut expected = BTreeSet::new();
                    for (j, &b) in p.iter().enumerate() {
                        let [r, inner] = std::array::from_fn(|k| {
                            0.5_f64 * (limits[kinds[i]][k] + limits[kinds[j]][k])
                        });
                        let outer = r.max(inner).max(2.);
                        for x in -2..=2 {
                            for y in -2..=2 {
                                for z in -2..=2 {
                                    let n = [x, y, z];
                                    if i == j && n == [0; 3] {
                                        continue;
                                    }
                                    let d = add(sub(b, a), cell.cartesian(n.map(f64::from)));
                                    let d2 = dot(d, d);
                                    if d2 <= (outer + skin).powi(2) {
                                        let shell = if d2 <= inner * inner {
                                            0
                                        } else if d2 <= (inner + skin).powi(2) {
                                            1
                                        } else if d2 <= outer * outer {
                                            2
                                        } else {
                                            3
                                        };
                                        expected.insert((j, n, shell));
                                    }
                                }
                            }
                        }
                    }
                    let mut seen = BTreeSet::new();
                    for (id, shell) in list.grouped_row(i).unwrap() {
                        let id = id as usize;
                        let n = list.image_difference(i, id).map(|v| v as i32);
                        if width <= 8 {
                            assert_eq!(shell / 4, width - 1 - kinds[list.owners[id]]);
                        }
                        assert!(seen.insert((list.owners[id], n, shell % 4)));
                    }
                    assert_eq!(seen, expected, "width={width} center={i}");
                }
            }
        }
    }
}
