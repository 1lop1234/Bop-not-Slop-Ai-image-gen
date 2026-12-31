#!/usr/bin/env bash
# One Cargo invocation at a time per target directory. Use the pinned toolchain.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-quick}" in
  quick)
    cargo fmt --all -- --check
    cargo check --locked --all-targets
    ;;
  test)
    cargo clippy --locked --all-targets -- -D warnings
    cargo test --locked
    ;;
  preview)
    cargo build --locked --profile preview --bin bop-not-slop --timings
    ;;
  release)
    cargo fmt --all -- --check
    cargo clippy --locked --release --all-targets -- -D warnings
    cargo test --locked --release
    cargo build --locked --release --bin bop-not-slop --timings
    ;;
  screens)
    unset BOP_SCREEN_ONLINE
    export BOP_SCREEN_DIR="${BOP_SCREEN_DIR:-target/bno-screens}"
    cargo test --locked --release --bin bop-not-slop screens::capture -- --exact --ignored --nocapture
    for page in discover library create train history queue setup; do
      for size in '' -compact; do
        test -s "$BOP_SCREEN_DIR/$page$size.png"
      done
    done
    ;;
  *)
    echo "Usage: bash scripts/check.sh [quick|test|preview|release|screens]" >&2
    exit 2
    ;;
esac
