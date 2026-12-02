#!/usr/bin/env bash
set -euo pipefail

# Crates that must compile with `--no-default-features` (no_std + alloc).
NO_STD_CRATES=(
  "volt-hw"
  "volt-compiler"
  "volt-gpu"
  "volt-emulator"
)

# Crates that intentionally require std (C ABI cdylib/staticlib shims).
STD_REQUIRED_SKIP_LIST=(
  "volt-gl"
  "volt-vulkan"
)

echo "no_std skip list (std-required): ${STD_REQUIRED_SKIP_LIST[*]}"

for crate in "${NO_STD_CRATES[@]}"; do
  echo "==> Checking $crate (--no-default-features)"
  cargo check -p "$crate" --no-default-features
done

echo "==> Checking volt-compiler (--no-default-features --features aarch64,x86_64)"
cargo check -p volt-compiler --no-default-features --features aarch64,x86_64

echo "==> Checking volt-gpu (--no-default-features --features amdgpu,virtio,gles,drm)"
cargo check -p volt-gpu --no-default-features --features amdgpu,virtio,gles,drm
