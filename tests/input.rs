mod common;
use rusty_md::{Cell, KB, System, atomic_number};

#[test]
fn supplied_configurations() {
    let mut count = 0;
    for dir in [common::data("models"), common::data("nep")] {
        for entry in std::fs::read_dir(dir).unwrap() {
            for file in std::fs::read_dir(entry.unwrap().path()).unwrap() {
                let path = file.unwrap().path();
                if path.extension().unwrap() == "xyz" {
                    let s = System::read_xyz(&path)
                        .unwrap_or_else(|e| panic!("{} {e}", path.display()));
                    assert!(s.cell.volume() > 0.);
                    assert!(s.masses.iter().all(|&m| m >= 1.));
                    count += 1;
                }
            }
        }
    }
    assert!(count >= if common::supplied() { 37 } else { 11 });
}

#[test]
fn schema_periodicity_and_errors() {
    let xyz = "1\nLattice=\"1 2 0 0 6 0 0 1 4\" Properties=mass:R:1:vel:R:3:pos:R:3:species:S:1 pbc=\"T T T\"\n2 1 2 3 -8 12 4 H";
    let s = System::parse_xyz(xyz).unwrap();
    assert_eq!(s.masses, [2.]);
    assert_eq!(s.positions, [[-8., 12., 4.]]);
    assert_eq!(s.velocities, [[1., 2., 3.]]);
    assert_eq!(s.cell.volume(), 24.);
    let r = s.replicate([2, 3, 1]).unwrap();
    assert_eq!(r.positions.len(), 6);
    assert_eq!(r.positions[5], [-7., 26., 4.]);
    assert_eq!(r.cell.volume(), 144.);
    for bad in [
        "",
        "1\n",
        &xyz.replace("T T T", "T T F"),
        &xyz.replace("vel:R:3", "vel:R:2"),
        &xyz.replace("12", "nan"),
        &xyz.replace("2 1 2 3", "0 1 2 3"),
    ] {
        assert!(System::parse_xyz(bad).is_err(), "{bad}");
    }
    assert!(Cell::new([[1., 0., 0.], [0., 0., 1.], [1., 0., 1.]]).is_err());
    assert_eq!(atomic_number("Pu"), Some(94));
    assert_eq!(atomic_number("Og"), Some(118));
}

#[test]
fn unconstrained_maxwell_draws_and_units() {
    let mut s = System::read_xyz(common::data("models/orthorhombic/Ar_500.xyz"))
        .unwrap()
        .replicate([4, 4, 4])
        .unwrap();
    s.thermalize(100., 912).unwrap();
    let t = s.kinetic_energy() / (1.5 * KB * s.masses.len() as f64);
    assert!((t - 100.).abs() < 1.5, "{t}");
    let old = s.velocities.clone();
    s.thermalize(100., 912).unwrap();
    assert_eq!(s.velocities, old);
}

#[test]
fn xyz_attributes_are_unambiguous() {
    let header = "lattice = '10 0 0 0 10 0 0 0 10' note=\"pbc=F Properties=none\"";
    let xyz = |extra: &str| format!("1\n{header} {extra}\nC 1 2 3 4 5 6\n");
    let s = System::parse_xyz(&xyz(
        "PBC = 'true true true' Properties='species:S:1:pos:R:3:velocity:R:3'",
    ))
    .unwrap();
    assert_eq!(s.velocities, [[4., 5., 6.]]);
    for attr in [
        "pbc=\"F",
        "pbc = F",
        "pbc",
        "pbc=T pbc=F",
        "Properties='species:S:1:pos:R:3",
        "Properties=species:S:1:pos:R:3:pos:R:3",
        "Properties=species:S:1:pos:S:3",
        "Lattice='bad'",
    ] {
        assert!(System::parse_xyz(&xyz(attr)).is_err(), "{attr}");
    }
}

#[test]
fn xyz_snapshots_preserve_unwrapped_state_and_custom_masses() {
    let mut system = System::read_xyz(common::data("models/triclinic/Ar_108.xyz")).unwrap();
    system.masses[2] = 38.96;
    system.thermalize(270., 76).unwrap();
    system.positions[40][2] = -195.121;
    let mut data = Vec::new();
    system.write_xyz(&mut data).unwrap();
    let first = data.len();
    let mut next = system.clone();
    next.positions[0][0] -= 0.00005;
    next.write_xyz(&mut data).unwrap();
    let frames = std::str::from_utf8(&data).unwrap();
    assert_eq!(System::parse_xyz(frames).unwrap(), system);
    assert_eq!(System::parse_xyz(&frames[first..]).unwrap(), next);
    next.species[1] = "Ar Ar".into();
    assert!(next.write_xyz(std::io::sink()).is_err());
}

#[test]
fn xyz_ids_preserve_signed_integers_and_column_order() {
    let header = "Lattice=\"30 0 0 0 30 0 0 0 30\"";
    let xyz = format!(
        "4\n{header} Properties=pos:R:3:id:I:1:species:S:1\n\
         1 2 3 0 C\n4 5 6 -17 O\n7 8 9 9223372036854775807 H\n10 11 12 1 C"
    );
    let s = System::parse_xyz(&xyz).unwrap();
    assert_eq!(s.ids, [0, -17, i64::MAX, 1]);
    let mut buffer = vec![];
    s.write_xyz(&mut buffer).unwrap();
    let text = std::str::from_utf8(&buffer).unwrap();
    assert!(text.lines().nth(1).unwrap().contains(":id:I:1"));
    assert_eq!(s, System::parse_xyz(text).unwrap());
    let mut reordered = s.clone();
    reordered.swap_atoms(1, 2);
    assert_eq!(reordered.ids, [0, i64::MAX, -17, 1]);
    assert_eq!(reordered.species[1], "H");
    assert_eq!(reordered.positions[1], [7., 8., 9.]);
    reordered.swap_atoms(1, 2);
    assert_eq!(s, reordered);
    assert_eq!(
        s.replicate([1, 2, 1]).unwrap().ids,
        [0, -17, i64::MAX, 1, 2, 3, 4, 5]
    );
    let s = System::parse_xyz(&format!("2\n{header}\nO 1 2 3\nC 4 5 6")).unwrap();
    assert_eq!(s.ids, [1, 2]);
}

#[test]
fn declared_ids_are_mandatory_and_unique() {
    let xyz = "2\nLattice=\"10 0 0 0 10 0 0 0 10\" Properties=species:S:1:pos:R:3:id:I:1\nH 0 0 0 -7\nC 1 2 3 19";
    for id in ["", "-7", "-007", "1.5", "1e2", "xyz", "9223372036854775808"] {
        assert!(System::parse_xyz(&xyz.replace("19", id)).is_err(), "{id:?}");
    }
    for field in ["id:I", "id:I:2", "id:R:1", "id:S:1", "id:I:1:id:I:1"] {
        assert!(
            System::parse_xyz(&xyz.replace("id:I:1", field)).is_err(),
            "{field}"
        );
    }
    let mut s = System::parse_xyz(xyz).unwrap();
    s.ids[1] = -7;
    assert!(s.write_xyz(std::io::sink()).is_err());
    s.ids.clear();
    assert!(s.validate().is_err());
}
