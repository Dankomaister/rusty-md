//! Only test binaries select a corpus. The public suite needs no downloads.
//! Set RMD_SUPPLIED=1 to rerun against the original local fits and references.
pub fn supplied() -> bool {
    std::env::var_os("RMD_SUPPLIED").is_some_and(|s| !s.is_empty())
}

pub fn data(path: &str) -> String {
    let root = if supplied() {
        "assets"
    } else {
        "tests/fixtures/synthetic"
    };
    format!("{root}/{path}")
}

fn material(name: &str) -> String {
    if name == "angular" {
        return "tests/fixtures/angular".into();
    }
    let case = if !supplied() && name.starts_with("FeC_set_") {
        "FeC"
    } else {
        name
    };
    data(&format!("nep/{case}"))
}

pub fn model(name: &str) -> String {
    format!("{}/nep.txt", material(name))
}

pub fn xyz(name: &str) -> String {
    format!("{}/model.xyz", material(name))
}
