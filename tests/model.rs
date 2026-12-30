mod common;
use rusty_md::Nep4;

#[test]
fn read_supplied_models_and_dimensions() {
    for entry in std::fs::read_dir(common::data("nep")).unwrap() {
        let path = entry.unwrap().path();
        let model = Nep4::read(path.join("nep.txt")).unwrap();
        let d = model.dimensions();
        assert_eq!(d.l_max, 4);
        assert!(d.descriptors() > 0);
        if path.ends_with("YC") {
            assert_eq!(
                model.species().len(),
                if common::supplied() { 89 } else { 10 }
            );
            assert_eq!(model.zbl(), Some([1., 2.]));
            assert_eq!(d.descriptors(), if common::supplied() { 35 } else { 25 });
        }
    }
    let test = Nep4::read("tests/fixtures/angular/nep.txt").unwrap();
    assert_eq!(test.species(), &["O", "Y", "Si", "C"]);
    assert_eq!(test.cutoffs()[2], [5.6, 3.9]);
    assert_eq!(test.dimensions().extra, [true; 6]);
    assert_eq!(test.dimensions().descriptors(), 46);
}
#[test]
fn malformed_or_unsupported_files_are_not_silently_truncated() {
    let source = include_str!("fixtures/angular/nep.txt");
    for (from, to) in [
        ("nep4_zbl", "nep5"),
        ("4 O Y Si C", "4 O Y Si"),
        ("O Y", "O O"),
        ("O Y", "X Y"),
        ("zbl 0.9 1.7", "zbl 0 0"),
        ("zbl 0.9 1.7", "zbl 0 1e-200"),
        ("zbl 0.9 1.7", "zbl 1 1e200"),
        ("zbl 0.9 1.7", "zbl 1 1.7 0.5"),
        ("5.3 4.4", "5.3"),
        ("5.3 4.4", "0 0"),
        ("3 2", "32 2"),
        ("basis_size 5 4", "basis_size -1 4"),
        ("l_max 8", "l_max 9"),
        ("l_max 8", "l_max 3"),
        ("l_max 8 2", "l_max 8 3"),
        ("ANN 11 0", "ANN 0 0"),
        ("ANN 11 0", "ANN 11 2"),
        ("ANN 11 0", "ANN 11 0\ninf"),
    ] {
        let text = source.replacen(from, to, 1);
        assert!(text.parse::<Nep4>().is_err(), "{from} -> {to}");
    }
    for text in [
        "",
        "nep4 1 C",
        &format!("{source}0.0"),
        &source[..source.len() - 50],
    ] {
        assert!(text.parse::<Nep4>().is_err());
    }
}

#[test]
fn setup_rejects_unrepresentable_scaled_weights_without_observations() {
    // All input numbers are finite, but multiplying a network weight by
    // its descriptor scale overflows or rounds to zero. With neither neighbors nor sampling,
    // a check of only computed forces cannot see the invalid coefficient.
    use rusty_md::{Cell, Sampling, Settings, Simulation, System};
    let atom = System::new(Cell::orthorhombic([10.; 3]).unwrap(), ["C"], vec![[0.; 3]]).unwrap();
    let setup = |backend, w: &str, scale: &str| {
        let text = format!(
            "nep4 1 C\ncutoff 2 2 0 0\nn_max 0 0\nbasis_size 0 0\nl_max 1 0 0\nANN 1 0\n{w} 0 0 1 0 1 1 {scale} 1"
        );
        let model: Nep4 = text.parse().unwrap();
        Simulation::new(
            atom.clone(),
            model,
            Settings {
                backend,
                sampling: Sampling::None,
                ..Settings::default()
            },
        )
    };
    for backend in common::backends() {
        for (w, scale) in [("1e308", "3"), ("1e-300", "1e-200")] {
            assert!(
                setup(backend, w, scale)
                    .err()
                    .is_some_and(|e| e.to_string().contains("weight"))
            );
        }
        assert!(setup(backend, "0", "1e308").is_ok());
        assert!(setup(backend, "1e-200", "0").is_ok());
    }
}

#[test]
fn malformed_unused_species_is_rejected_only_when_admitted() {
    use rusty_md::{Atom, Cell, Sampling, Settings, Simulation, System};
    let system = System::new(Cell::orthorhombic([12.; 3]).unwrap(), ["Ar"], vec![[0.; 3]]).unwrap();
    // Two single-neuron networks and a global bias. Radial orders zero
    // and one each give a 2x2 ordered pair table, followed by one angular
    // order and two scales. Neither inserted site has any neighbors.
    let header = "nep4 2 Ar C\ncutoff 2 2 0 0\nn_max 0 0\nbasis_size 1 0\nl_max 1 0 0\nANN 1 0";
    for (index, value, reason) in [
        (4, "1e308", "weight"),
        (14, "5e-324", "coefficient"),
        (15, "5e-324", "coefficient"),
        (16, "5e-324", "coefficient"),
        (11, "1.79e308", "coefficient"),
    ] {
        let mut data = ["1"; 23];
        data[21] = "2";
        data[index] = value;
        if index == 11 {
            data[15] = "1e308";
        }
        let fit: Nep4 = format!("{header}\n{}", data.join(" ")).parse().unwrap();
        for backend in common::backends() {
            let settings = Settings {
                backend,
                sampling: Sampling::None,
                ..Settings::default()
            };
            let mut md = Simulation::new(system.clone(), fit.clone(), settings).unwrap();
            let error = md.insert(Atom::new("C", [4.; 3]).unwrap()).unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
            assert_eq!(md.system(), &system);
            assert_eq!(md.statistics().particle_edits, 0);
            assert_eq!(md.insert(Atom::new("Ar", [4.; 3]).unwrap()).unwrap(), 2);
            md.advance(1).unwrap();
        }
    }
}
