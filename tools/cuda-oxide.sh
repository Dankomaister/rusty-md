#!/usr/bin/env bash
# Build the host and the embedded PTX with one matched, project-local toolchain.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e
url=https://github.com/NVIDIA/cuda-rust.git
export RUSTUP_TOOLCHAIN=1.99.1
export CUDA_TOOLKIT_PATH="${CUDA_TOOLKIT_PATH:-${CUDA_HOME:-/usr/local/cuda}}"
export CUDA_HOME="$CUDA_TOOLKIT_PATH"
root="${RMD_OXIDE_ROOT:-$PWD/target/oxide-$revision}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/cuda}"
export PATH="$root/bin:$CUDA_TOOLKIT_PATH/bin:$PATH"
source_dir="$root/source/cuda-oxide"
export CUDA_OXIDE_BACKEND="$source_dir/crates/rustc-codegen-cuda/target/$(rustc -vV | sed -n 's/^host: //p')/debug/librustc_codegen_cuda.so"
if [[ ${1:-} == setup ]]; then
    mkdir -p "$root"
    if [[ ! -e "$root/source/.git" ]]; then
        git init -q "$root/source"
        git -C "$root/source" fetch --no-tags --depth=1 "$url" "$revision"
        git -C "$root/source" switch --detach "$revision"
    fi
    test "$(git -C "$root/source" rev-parse HEAD)" = "$revision"
    git -C "$root/source" diff --exit-code HEAD
    cargo install --locked --git "$url" --rev "$revision" --root "$root" cargo-oxide
    (
        cd "$source_dir/crates/rustc-codegen-cuda"
        sysroot=$(rustc --print sysroot)
        export LIBRARY_PATH="$sysroot/lib:${LIBRARY_PATH:-}"
        export LD_LIBRARY_PATH="$sysroot/lib:${LD_LIBRARY_PATH:-}"
        CARGO_TARGET_DIR="$PWD/target" RUSTC_BOOTSTRAP=1 cargo build --lib --locked --target host-tuple
    )
    sha256sum "$root/bin/cargo-oxide" "$CUDA_OXIDE_BACKEND" > "$root/$revision.sha256"
    cargo fetch --locked
    set -- doctor
fi
if ! sha256sum --status -c "$root/$revision.sha256"; then
    echo "Missing or changed cuda-oxide tools. Run tools/cuda-oxide.sh setup for $revision." >&2
    exit 1
fi
case "${1:-}" in
    doctor)
        cd "$source_dir"
        exec "$root/bin/cargo-oxide" oxide doctor ;;
    build|test)
        action=$1
        shift
        exec "$root/bin/cargo-oxide" oxide "$action" --arch "${CUDA_OXIDE_DEVICE_ARCH:-sm_80}" --no-fmad \
            --cargo-target-dir "$CARGO_TARGET_DIR" -- --features cuda --locked --offline "$@" ;;
    *)
        echo "Usage: $0 setup|doctor|build|test [Cargo arguments]" >&2
        exit 1 ;;
esac
