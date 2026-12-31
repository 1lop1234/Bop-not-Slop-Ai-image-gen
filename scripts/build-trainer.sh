#!/usr/bin/env bash
# Maintainer build only. End users launch the packaged worker through the app.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
version=7.21.0
sha=549e2c9a7491ccefe92854c0fa1c1e8520e151f32f115fddaa82eb3122b035a9
backend="${1:-cpu}"
target="${2:-$(rustc -vV | sed -n 's/^host: //p')}"
features=()
# Preserve the CPU fallback when also packaging a custom GPU trainer.
name=bop-trainer-v2
case "$backend" in
    cpu) ;;
    cuda|cudnn|metal)
        features=(--features "$backend")
        name="bop-trainer-v2-$backend"
        if [[ "$backend" == cudnn ]]; then name=bop-trainer-v2-cuda-cudnn; fi ;;
    *) echo 'Select cpu, cuda, cudnn or metal.' >&2; exit 2 ;;
esac
case "$backend:$target" in
    metal:*-apple-darwin|cuda:*-linux-*|cudnn:*-linux-*|cuda:*-windows-*|cudnn:*-windows-*|cpu:*) ;;
    *) printf 'Unsupported trainer backend %s for %s\n' "$backend" "$target" >&2; exit 2 ;;
esac
case "$target" in
    *-windows-*) ext=.exe ;;
    *) ext='' ;;
esac
mkdir -p target
temp="$(mktemp -d "$root/target/worker-source.XXXXXXXX")"
# Only patch isolated, checksum-verified copies. Never modify Cargo's registry.
unpack() {
    local package="$1" expected="$2" archive="$root/target/$1.crate" actual
    if [[ ! -f "$archive" ]]; then
        local crate
        for crate in "${CARGO_HOME:-$HOME/.cargo}"/registry/cache/*/"$package.crate"; do
            if [[ -f "$crate" ]]; then archive="$crate"; break; fi
        done
    fi
    if [[ ! -f "$archive" ]]; then
        archive="$temp/$package.crate"
        curl --proto '=https' --fail --location --retry 3 --output "$archive" \
            "https://static.crates.io/crates/${package%-*}/$package.crate"
    fi
    if command -v sha256sum >/dev/null; then
        actual="$(sha256sum "$archive" | cut -d ' ' -f1)"
    else
        actual="$(shasum -a 256 "$archive" | cut -d ' ' -f1)"
    fi
    [[ "$actual" == "$expected" ]] || { echo "Source checksum differs for $package." >&2; exit 1; }
    tar -xzf "$archive" -C "$temp"
}
unpack "plakat-$version" "$sha"
source_dir="$temp/plakat-$version"
(
    cd "$source_dir"
    # Keep the upstream release files independent of the outer Git worktree.
    git init -q
    git apply --check "$root/scripts/plakat-$version.patch"
    git apply "$root/scripts/plakat-$version.patch"
    cp "$root/scripts/worker/studio.rs" src/pipelines/sd_train/studio.rs
)
# Frozen convolution kernels and constant matmul operands have no
# trainable ancestor. Override only Candle 0.10.2 for this worker.
override=()
case "${BNO_SELECTIVE_GRADS:-auto}" in
    auto) selective=0; if [[ "$backend" == cpu ]]; then selective=1; fi ;;
    1|0) selective="$BNO_SELECTIVE_GRADS" ;;
    *) echo 'Select auto, 1 or 0 for BNO_SELECTIVE_GRADS.' >&2; exit 2 ;;
esac
if [[ "$selective" == 1 ]]; then
    unpack "candle-core-0.10.2" 6bd9895436c1ba5dc1037a19935d084b838db066ff4e15ef7dded020b7c12a4a
    (
        cd "$temp/candle-core-0.10.2"
        git init -q
        git apply --check "$root/scripts/candle-core-0.10.2.patch"
        git apply "$root/scripts/candle-core-0.10.2.patch"
    )
    mkdir -p "$source_dir/.cargo"
    printf '%s\n' 'paths = ["../candle-core-0.10.2"]' > "$source_dir/.cargo/bno.toml"
    override=(--config "$source_dir/.cargo/bno.toml")
fi
if [[ "${BOP_PREPARE_ONLY:-0}" == 1 ]]; then
    printf '%s\n' "$source_dir"
    exit 0
fi
if [[ "$backend" == cuda || "$backend" == cudnn ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "A CUDA toolkit with nvcc on PATH is required to build $backend." >&2
        exit 2
    fi
    if [[ "$backend" == cudnn ]]; then
        echo 'This trainer also requires matching cuDNN headers and libraries.'
    fi
fi
if [[ "$target" == *-linux-* ]]; then
    export RUST_FONTCONFIG_DLOPEN=1
fi
out="$root/target/bop-trainer-$backend"
case "${BOP_TRAINER_PROFILE:-release}" in
    release)
        profile=release
        args=(--release)
        export CARGO_PROFILE_RELEASE_LTO=false
        export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
        export CARGO_PROFILE_RELEASE_STRIP=symbols
        ;;
    development)
        profile=debug
        export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
        args=(--config 'profile.dev.package.gemm-f32.opt-level=3'
              --config 'profile.dev.package.gemm-common.opt-level=3'
              --config 'profile.dev.package.candle-core.opt-level=1')
        ;;
    *) echo 'Select release or development for BOP_TRAINER_PROFILE.' >&2; exit 2 ;;
esac
cargo build --locked "${override[@]}" --manifest-path "$source_dir/Cargo.toml" --target "$target" \
    --target-dir "$out" --no-default-features --bin plakat "${features[@]}" "${args[@]}"
mkdir -p dist
cp "$out/$target/$profile/plakat$ext" "dist/$name$ext"
printf 'Built %s\n' "$root/dist/$name$ext"
