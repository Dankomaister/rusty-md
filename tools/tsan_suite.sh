#!/bin/sh
# Optional full ThreadSanitizer check on Linux. Avoid libtest's channels
# in the uninstrumented prebuilt standard library. In a disposable copy
# register the same test functions with the nightly custom runner instead.
# This changes only test registration. Each case still runs its own team.
# Run from the repository root with this diagnostic toolchain installed.
set -eu
nightly=nightly-2025-05-01
arch=x86_64-unknown-linux-gnu
rustup toolchain list | grep -q "^$nightly-$arch" || {
    echo "Expected a preinstalled $nightly for the ThreadSanitizer check." >&2
    exit 1
}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp Cargo.toml Cargo.lock build.rs "$dir/"
cp -R src "$dir/"
mkdir "$dir/tests"
cp -R tests/common tests/*.rs "$dir/tests"
ln -s "$PWD/tests/fixtures" "$dir/tests/fixtures"
ln -s "$PWD/assets" "$dir/assets"
ln -s "$PWD/examples" "$dir/examples"
ln -s "$PWD/tools" "$dir/tools"
if test -n "${RMD_EXTRA_REFERENCES:-}"; then
    RMD_EXTRA_REFERENCES=$(realpath "$RMD_EXTRA_REFERENCES")
    export RMD_EXTRA_REFERENCES
fi
export CARGO_TARGET_DIR=$PWD/target/tsan-suite
cd "$dir"
find src tests -type f -name '*.rs' -exec sed -i 's/#\[test\]/#[test_case]/g' {} +
for crate in src/lib.rs tests/*.rs; do
    cat >>"$crate" <<'RS'

#[cfg(test)]
trait SerialCase {
    fn run_case(&self);
}

// Use the same success convention for () and Result as the test harness.
#[cfg(test)]
impl<R: std::process::Termination, F: Fn() -> R> SerialCase for F {
    fn run_case(&self) {
        assert_eq!(self().report(), std::process::ExitCode::SUCCESS);
    }
}

#[cfg(test)]
fn run_serially(tests: &[&dyn SerialCase]) {
    assert!(!tests.is_empty());
    eprintln!("running {} tests", tests.len());
    for test in tests {
        test.run_case();
    }
    eprintln!("passed {} tests", tests.len());
}
RS
done
RUSTFLAGS='-Zsanitizer=thread -Zcrate-attr=feature(stdarch_x86_avx512,avx512_target_feature,custom_test_frameworks) -Zcrate-attr=cfg_attr(test,test_runner(run_serially))' \
   cargo "+$nightly" test --offline --locked --release --ignore-rust-version --target "$arch" --lib --test '*'
