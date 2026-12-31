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
case "$backend" in
    cpu) ;;
    cuda|metal) features=(--features "$backend") ;;
    *) echo 'Select cpu, cuda or metal.' >&2; exit 2 ;;
esac
case "$target" in
    *-windows-*) ext=.exe ;;
    *) ext='' ;;
esac
mkdir -p target dist
temp="$(mktemp -d "$root/target/worker-source.XXXXXXXX")"
archive="$root/target/plakat-$version.crate"
if [[ ! -f "$archive" ]]; then
    curl --proto '=https' --fail --location --retry 3 --output "$temp/upstream.crate" \
        "https://static.crates.io/crates/plakat/plakat-$version.crate"
    archive="$temp/upstream.crate"
fi
if command -v sha256sum >/dev/null; then
    actual="$(sha256sum "$archive" | cut -d ' ' -f1)"
else
    actual="$(shasum -a 256 "$archive" | cut -d ' ' -f1)"
fi
[[ "$actual" == "$sha" ]] || { echo "The Plakat source checksum differs from $version." >&2; exit 1; }
tar -xzf "$archive" -C "$temp"
source_dir="$temp/plakat-$version"
(
    cd "$source_dir"
    # Keep the upstream release files independent of the outer Git worktree.
    git init -q
    git apply --check "$root/scripts/plakat-$version.patch"
    git apply "$root/scripts/plakat-$version.patch"
)
if [[ "${BOP_PREPARE_ONLY:-0}" == 1 ]]; then
    printf '%s\n' "$source_dir"
    exit 0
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
cargo build --locked --manifest-path "$source_dir/Cargo.toml" --target "$target" \
    --target-dir "$out" --no-default-features --bin plakat "${features[@]}" "${args[@]}"
cp "$out/$target/$profile/plakat$ext" "dist/bop-trainer$ext"
printf 'Built %s\n' "$root/dist/bop-trainer$ext"
