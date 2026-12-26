mod common;
use common::{backends, close};
use rusty_md::{
    Analysis, Atom, Backend, Cell, KB, MASS_VELOCITY_TO_EV, Measurement, Potential, Settings,
    Simulation, System,
};

fn gas(s: System, backend: Backend) -> Simulation {
    Simulation::new(
        s,
        Potential::LennardJones {
            epsilon: 0.,
            sigma: 1.,
            cutoff: 0.1,
        },
        Settings {
            backend,
            dt: 0.5,
            ..Settings::default()
        },
    )
    .unwrap()
}

// Count directed pairs in an independent fixed cube of image indices.
// More than one replica of a real pair falls inside this radius.
fn rdf_reference(s: &System, width: f64, bins: usize) -> Vec<f64> {
    let mut g = vec![0.; bins];
    let lattice = s.cell.vectors();
    for (i, p) in s.positions.iter().enumerate() {
        for (j, q) in s.positions.iter().enumerate() {
            if i == j {
                continue;
            }
            for a in -5..=5 {
                for b in -5..=5 {
                    for c in -5..=5 {
                        let r2 = (0..3)
                            .map(|k| {
                                (p[k] - q[k]
                                    + a as f64 * lattice[0][k]
                                    + b as f64 * lattice[1][k]
                                    + c as f64 * lattice[2][k])
                                    .powi(2)
                            })
                            .sum::<f64>();
                        if let Some(x) = g.get_mut((r2.sqrt() / width) as usize) {
                            *x += 1.;
                        }
                    }
                }
            }
        }
    }
    let n = s.positions.len() as f64;
    for (i, x) in g.iter_mut().enumerate() {
        let volume = |j| 4. * std::f64::consts::PI * (j as f64 * width).powi(3) / 3.;
        *x /= n * (n - 1.) * (volume(i + 1) - volume(i)) / s.cell.volume();
    }
    g
}

#[test]
fn rdf_matches_explicit_images_and_averages_per_frame() {
    let s = System::new(
        Cell::new([[3., 0., 0.], [1.4, 3.8, 0.], [-0.8, 0.3, 4.]]).unwrap(),
        ["Ar"; 3],
        vec![[0.25, 0.75, 0.5], [2.91, 0.9, 0.2], [6.8, -2.35, 3.2]],
    )
    .unwrap();
    let mut md = gas(s, Backend::Portable);
    let mut rdf = Measurement::new(
        Analysis::Rdf {
            bins: 12,
            cutoff: 6.,
        },
        &md,
    )
    .unwrap();
    let a = rdf_reference(md.system(), 0.5, 12);
    assert!(rdf.reading().is_none());
    for (&x, &y) in rdf.sample(&md).unwrap().values.iter().zip(&a) {
        close(x, y, 1e-13, 1e-13);
    }
    md.advance(2).unwrap();
    md.insert(Atom::new("C", [1.9, 1.3, 1.2]).unwrap()).unwrap();
    let b = rdf_reference(md.system(), 0.5, 12);
    let result = rdf.sample(&md).unwrap();
    assert_eq!(result.samples, 2);
    for (i, &x) in result.values.iter().enumerate() {
        close(x, (a[i] + b[i]) / 2., 1e-13, 1e-13);
    }
}

#[test]
fn ballistic_msd_and_einstein_coefficient_follow_ids_across_faces() {
    let mut s = System::new(
        Cell::orthorhombic([10.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[0.; 3], [9., 2., 0.]],
    )
    .unwrap();
    s.ids = vec![55, -34];
    s.velocities[1] = [3., 4., 0.];
    let mut md = gas(s, Backend::Portable);
    let mut msd = Measurement::new(Analysis::Msd, &md).unwrap();
    let mut diffusion = Measurement::new(Analysis::Diffusion, &md).unwrap();
    md.advance(2).unwrap();
    assert_eq!(msd.sample(&md).unwrap().values, [12.5]);
    close(
        diffusion.sample(&md).unwrap().values[0],
        12.5 / 6.,
        1e-14,
        0.,
    );
    let id = md.insert(Atom::new("Ar", [1., 7., 6.]).unwrap()).unwrap();
    md.delete(55).unwrap();
    md.advance(4).unwrap();
    assert_eq!(md.system().ids, [-34, id]);
    assert_eq!(msd.sample(&md).unwrap().values, [225.]);
    assert_eq!(msd.reading().unwrap().atoms, 1);
    assert_eq!(diffusion.sample(&md).unwrap().values, [12.5]);
    md.delete(-34).unwrap();
    assert_eq!(msd.sample(&md).unwrap().lag, 0.);
    assert_eq!(diffusion.sample(&md).unwrap().values, [0.]);
}

#[test]
fn constant_shear_integrates_exactly_and_membership_breaks_correlation() {
    // A force-free gas with a known kinetic tensor. In SI units Pxy = m vx vy / V.
    for backend in backends() {
        let mut s =
            System::new(Cell::orthorhombic([20.; 3]).unwrap(), ["Ar"], vec![[0.; 3]]).unwrap();
        s.velocities[0] = [0.02, 0.03, 0.];
        let volume = 8e-27;
        let stress = (s.masses[0] * 1.660_539_068_92e-27) * 2000. * 3000. / volume;
        let slope = volume * stress * stress / (3. * 1.380_649e-23 * 200.);
        let mut md = gas(s, backend);
        let mut eta = Measurement::new(Analysis::Viscosity { temperature: 200. }, &md).unwrap();
        for n in [2, 3, 7, 1] {
            md.advance(n).unwrap();
            let x = eta.sample(&md).unwrap();
            close(x.values[0], slope * md.time() * 1e-15, 1e-21, 1e-12);
        }
        let id = md.insert(Atom::new("Ne", [10.; 3]).unwrap()).unwrap();
        md.delete(id).unwrap();
        md.advance(1).unwrap();
        let x = eta.sample(&md).unwrap();
        assert_eq!((x.lag, x.values[0]), (0., 0.));
        md.advance(4).unwrap();
        close(
            eta.sample(&md).unwrap().values[0],
            slope * 2e-15,
            1e-21,
            1e-12,
        );
    }
}

#[test]
fn oblique_dimer_shear_includes_configurational_stress() {
    let s = System::new(
        Cell::orthorhombic([20.; 3]).unwrap(),
        ["Ar"; 2],
        vec![[0.; 3], [3., 2., 0.]],
    )
    .unwrap();
    let [lj, _] = common::laws();
    let mut md = Simulation::new(s, lj, Settings::default()).unwrap();
    let stress = |md: &Simulation| {
        let s = md.system();
        let kinetic = s
            .velocities
            .iter()
            .zip(&s.masses)
            .map(|(v, m)| v[0] * v[1] * m * MASS_VELOCITY_TO_EV)
            .sum::<f64>();
        kinetic + (s.positions[1][0] - s.positions[0][0]) * md.forces()[1][1]
    };
    let first = stress(&md);
    let mut eta = Measurement::new(Analysis::Viscosity { temperature: 25. }, &md).unwrap();
    md.advance(1).unwrap();
    let expected = 0.5 * first * (first + stress(&md)) / (3. * 8000. * KB * 25.) * 1.602_176_634e-4;
    close(eta.sample(&md).unwrap().values[0], expected, 1e-22, 1e-12);
}
