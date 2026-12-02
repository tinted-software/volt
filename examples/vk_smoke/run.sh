#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cargo build --manifest-path "$ROOT/Cargo.toml" -p volt-vulkan --features amdgpu

ICD="/tmp/volt_vk_icd.json"
cat > "$ICD" <<EOF
{
  "file_format_version": "1.0.0",
  "ICD": {
    "library_path": "$ROOT/target/debug/libvolt_vk.so",
    "api_version": "1.0.0"
  }
}
EOF

OUT="/tmp/volt_vk_smoke"
cc -O2 -Wall -Wextra "$ROOT/examples/vk_smoke/main.c" -lvulkan -o "$OUT"

VK_ICD_FILENAMES="$ICD" "$OUT"
