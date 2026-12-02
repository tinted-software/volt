#!/usr/bin/env bash
set -euo pipefail

TARGET="aarch64-unknown-none"

BAREMETAL_CRATES=(
  "volt-hw"
  "volt-compiler"
  "volt-gpu"
  "volt-emulator"
)

if ! rustup target list --installed | grep -qx "$TARGET"; then
  echo "Target $TARGET not installed. Run: rustup target add aarch64-unknown-none" >&2
  exit 1
fi

for crate in "${BAREMETAL_CRATES[@]}"; do
  echo "==> Checking $crate ($TARGET, --no-default-features)"
  cargo check -p "$crate" --target "$TARGET" --no-default-features
done

echo "==> Checking volt-compiler ($TARGET, --no-default-features --features aarch64)"
cargo check -p volt-compiler --target "$TARGET" --no-default-features --features aarch64

echo "==> Checking volt-gpu ($TARGET, --no-default-features --features gles,virtio)"
cargo check -p volt-gpu --target "$TARGET" --no-default-features --features gles,virtio

echo "==> Building volt-baremetal ($TARGET, release)"
(cd examples/baremetal && cargo build --release)
