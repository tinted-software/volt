# rustc_codegen_volt

A rustc codegen backend that lowers MIR to [`volt-compiler`](../../crates/compiler)'s
SSA IR and emits x86_64 ELF objects.

## Requirements

This crate uses `rustc_private`, so it needs a rustc with the compiler libraries
available (the `rustc-dev` component of a nightly/dev toolchain). There is no
pinned toolchain in this repository. Either:

- use a nightly or locally built dev rustc, or
- set `RUSTC_BOOTSTRAP=1` when building.

```sh
RUSTC_BOOTSTRAP=1 cargo build
```

The resulting backend is `target/debug/librustc_codegen_volt.so`.

## Trying it

`test.sh` builds the backend, compiles a minimal `#![no_std]` x86_64 Linux
binary with it, links against libc, and checks that the program exits with
code 42:

```sh
./test.sh
```

Compiling by hand:

```sh
RUSTC_BOOTSTRAP=1 rustc --edition 2024 \
  -Zcodegen-backend="$PWD/target/debug/librustc_codegen_volt.so" \
  -Cpanic=abort -Copt-level=0 \
  -o /tmp/nostd_exit tests/nostd_exit.rs
/tmp/nostd_exit; echo $?   # 42
```

## Current state

The backend is intentionally minimal. It currently supports scalar MIR
operations, direct calls (including `extern "C"` functions), `Goto`,
`SwitchInt`, `Assert`, and `Return`, with `-Cpanic=abort`. Aggregates are
allocated as byte arrays and accessed through pointer arithmetic, but
aggregate-valued operations, statics, unwinding, and debug info are not
implemented yet.

## Layout

- `src/lib.rs` - rustc `CodegenBackend`/`Backend` driver and object emission.
- `src/lower.rs` - MIR to volt IR lowering.
- `tests/nostd_exit.rs` - minimal `#![no_std]` smoke test.
