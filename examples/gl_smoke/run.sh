#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cargo build --manifest-path "$ROOT/Cargo.toml" -p volt-gl --features amdgpu

OUT="/tmp/volt_gl_smoke"
cc -O2 -Wall -Wextra "$ROOT/examples/gl_smoke/main.c" \
  -L"$ROOT/target/debug" -lvolt_gl -Wl,-rpath,"$ROOT/target/debug" \
  -o "$OUT"

"$OUT"
