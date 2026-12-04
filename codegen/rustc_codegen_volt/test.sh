#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export RUSTC_BOOTSTRAP="${RUSTC_BOOTSTRAP:-1}"

cargo build

backend="$PWD/target/debug/librustc_codegen_volt.so"

run_test() {
    local name="$1" expected="$2"
    local out="$PWD/target/$name"
    rustc --edition 2024 \
        -Zcodegen-backend="$backend" \
        -Cpanic=abort \
        -Copt-level=0 \
        -o "$out" \
        "tests/$name.rs"
    set +e
    "$out"
    local status=$?
    set -e
    if [ "$status" -ne "$expected" ]; then
        echo "$name: expected exit status $expected, got $status" >&2
        exit 1
    fi
    echo "ok: $name (exit $expected)"
}

run_test nostd_exit 42
run_test alloc_raw 7
run_test alloc_box 7
