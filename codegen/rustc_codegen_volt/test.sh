#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export RUSTC_BOOTSTRAP="${RUSTC_BOOTSTRAP:-1}"

cargo build

backend="$PWD/target/debug/librustc_codegen_volt.so"
out="$PWD/target/nostd_exit"

rustc --edition 2024 \
    -Zcodegen-backend="$backend" \
    -Cpanic=abort \
    -Copt-level=0 \
    -o "$out" \
    tests/nostd_exit.rs

set +e
"$out"
status=$?
set -e

if [ "$status" -ne 42 ]; then
    echo "expected exit status 42, got $status" >&2
    exit 1
fi

echo "ok: no_std binary built and ran (exit 42)"
