# Repository Guidelines

## Project Overview

**Volt** is a `#![no_std]`-first, zero-copy, zero-external-dependency Rust systems stack (Rust 2024, MSRV 1.100, 23 workspace crates) unifying four subsystems:

1. **Binary Decoding & Lifting** (`crates/isa/`): x86_64, AArch64, RISC-V, and NVIDIA SM75–SM120 SASS.
2. **Unified CPU + GPU Compiler** (`crates/compiler/`): zero-copy SPIR-V frontend, shared CPU/SIMT SSA IR, tiered power-aware optimizations, and machine/SASS codegen.
3. **System & User-Mode Emulation** (`crates/emu/`): tickless vCPU loop, soft-MMU, virtual devices (including virtual GSP), and zero-copy ELF loader.
4. **NVIDIA GSP-Backed GPU Driver & Graphics ICDs** (`crates/gpu/`, `crates/icd/`): OS-agnostic KMD + Linux `volt_nv.ko` module targeting Turing (`TU10x`) through Blackwell (`GB20x`, e.g., GB207) over GSP-RM (R570/R620) MSGQ v2.0, plus vendor-agnostic Vulkan/GL `cdylib` ICDs.

## Architecture & Data Flow

Strict 6-layer bottom-up dependency hierarchy (never introduce upward or cross-boundary dependencies):

```text
Layer 5: Graphics ICDs         volt-vk, volt-gl (cdylib, std)
   ▲
Layer 4: Multi-GPU Stack       volt-gpu ──► Userspace: volt-nv-umd (std)
                                        └── Kernel:    volt-nv-hw ◄── volt-nv-gsp ◄── volt-nv-kmd ◄── volt-nv-linux
   ▲
Layer 3: Emulation             volt-emu, volt-emu-devices, volt-emu-user
   ▲
Layer 2: Compiler              volt-shader ──► volt-ir ──► volt-opt ──► volt-codegen
   ▲
Layer 1: ISA                   volt-isa, volt-isa-{x86, arm64, riscv, sass}
   ▲
Layer 0: Core & HAL            volt-core, volt-hal
```

### Hard Architectural Boundaries
- **Kernel vs. Userspace Isolation**: `volt-nv-umd` (and `volt-vk`/`volt-gl`) **must never** depend on `volt-nv-kmd` or `volt-nv-linux`. Userspace communicates with the kernel exclusively via `volt_nv_umd::KmdTransport` over `#[repr(C)]` UAPI types in `volt-nv-hw::uapi`.
- **OS-Agnostic KMD**: `volt-nv-kmd::NvDevice<H: PlatformHal>` holds no Linux dependencies; all OS bindings live in `volt-nv-linux` behind `#[cfg(feature = "kbuild")]`.
- **Kbuild-Safe Core**: `volt-core`, `volt-hal`, `volt-gpu`, `volt-nv-hw`, `volt-nv-gsp`, `volt-nv-kmd`, and `volt-nv-linux` compile directly via `rustc` without Cargo, `std`, `alloc`, or proc-macros.

### Key Data Flows
- **GSP Boot & Control (`volt-nv-linux` → `volt-nv-kmd` → `volt-nv-gsp`)**:
  PCI probe (`volt_nv_shim.c`) → `Chipset::from_boot_regs` (`volt-nv-hw/src/chipset.rs`) → zero-copy firmware ELF slicing (`fw.rs`) + Radix-3 SG page tables (`radix3.rs`) → WPR2 & LibOS metadata setup (`wpr.rs`) → FSP MCTP/COT secure boot (`fsp.rs`, Hopper/Blackwell) + FMC RISC-V boot (`fmc.rs`) → MSGQ v2.0 ring init (`msgq.rs`) → wait for `GspInitDone` (`0x1001`) → R620 RM RPC controls (`rmapi.rs`).
- **Userspace Work Submission (`volt-cli` / UMD → `/dev/volt_nv` → `volt-nv-linux`)**:
  `QUERY_DEVICE` → `MEM_ALLOC` + `mmap` → `VM_BIND` (57-bit 6-level MMU V3 in `mmu.rs`) → `CHANNEL_CREATE` (GPFIFO ring + work submit token) → `SUBMIT` (`PushMethodHeader` pushbuffer + BAR1 doorbell) → `WAIT` (fence).
- **Shader Pipeline**:
  SPIR-V slice → `parse_spirv_header` (`volt-shader`) → SSA/CFG IR (`volt-ir`) → `OptLevel::for_power_profile` passes (`volt-opt`) → `volt-codegen` → 128-bit `SassInsn { lo, hi }` (`volt-isa-sass`).

## Key Directories

| Path | Responsibility |
| :--- | :--- |
| `crates/core/` | `volt-core` (zero-alloc `Error`, `ByteView`/`ByteWriter`, `Id<T>`, `PowerProfile`), `volt-hal` (`PlatformHal`, `MmioRegion`, `DmaAllocator`, `Clock`, `PowerDomain`). |
| `crates/isa/` | `volt-isa` traits + zero-copy codecs for `x86`, `arm64`, `riscv`, and NVIDIA `sass` (SM75–SM120). |
| `crates/compiler/` | `volt-shader` (SPIR-V), `volt-ir` (SSA/CFG), `volt-opt` (tiered passes), `volt-codegen`. |
| `crates/emu/` | `volt-emu` (tickless vCPU, soft-MMU), `volt-emu-devices` (`VirtualDevice`), `volt-emu-user` (ELF/syscalls). |
| `crates/gpu/volt-gpu/` | Vendor-agnostic `GpuKmd`, `GpuUmd`, `GpuCaps`, `GpuVendor` traits. |
| `crates/gpu/nvidia/volt-nv-hw/` | Register maps (`regs.rs`), chipset ID (`chipset.rs`), MMU V3 page tables (`mmu.rs`), and `/dev/volt_nv` UAPI ABI (`uapi.rs`). |
| `crates/gpu/nvidia/volt-nv-gsp/` | GSP-RM firmware loader, Radix-3 builder, WPR2 layout, FSP/FMC boot, MSGQ v2.0, R620 RM RPC client, VRAM pool/VAS tracker, Copy Engine, CPU sequencer. |
| `crates/gpu/nvidia/volt-nv-kmd/` | OS-agnostic NVIDIA KMD (`NvDevice<H: PlatformHal>`), GSP lifecycle, power state transitions. |
| `crates/gpu/nvidia/volt-nv-linux/` | Linux Rust FFI adapter (`src/lib.rs`) + out-of-tree kernel module (`kbuild/volt_nv_shim.c`, `Makefile`, `Kbuild`, `compiler_builtins.rs`). |
| `crates/gpu/nvidia/volt-nv-umd/` | Userspace mode driver (`UmdDevice<T: KmdTransport>`). |
| `crates/icd/` | Vulkan (`volt-vk`, ICD interface v5) and OpenGL/GLES (`volt-gl`) `cdylib` shared libraries. |
| `tools/volt-cli/` | Userspace diagnostic CLI (`volt info`, `telemetry`, `memtest`, `chantest`, `version`) talking directly to `/dev/volt_nv`. |
| `docs/` | `architecture.md` — canonical layer rules and power/zero-copy design principles. |

## Development Commands

```bash
# Typecheck & build (userspace; no kernel headers or GPU hardware needed)
cargo check --workspace --all-targets
cargo build --workspace
cargo build --workspace --release               # opt-level=3, thin LTO, panic=abort
cargo build --workspace --profile release-size  # opt-level="s", fat LTO, stripped

# Lint & format
cargo clippy --workspace --all-targets
cargo fmt --all -- --check
cargo fmt --all

# Tests
cargo test --workspace
cargo test -p volt-nv-gsp
cargo test -p volt-nv-gsp msgq::tests
cargo test -p volt-nv-kmd kmd_probe_gsp_boot_rpc_and_d3cold

# Developer CLI (requires loaded volt_nv.ko and /dev/volt_nv)
cargo run -p volt-cli -- info
cargo run -p volt-cli -- telemetry
cargo run -p volt-cli -- memtest 4096
cargo run -p volt-cli -- chantest 65536 16

# Linux kernel module (volt_nv.ko)
make -C crates/gpu/nvidia/volt-nv-linux/kbuild modules  # builds rust object + volt_nv.ko
make -C crates/gpu/nvidia/volt-nv-linux/kbuild rust     # builds volt_nv_rust.o_shipped only
make -C crates/gpu/nvidia/volt-nv-linux/kbuild clean
```

## Code Conventions & Common Patterns

- **Formatting (`rustfmt.toml`)**: Edition 2024, `max_width = 100`, 4-space indent, Unix newlines, `use_field_init_shorthand = true`, `use_try_shorthand = true`.
- **Workspace Lints (`Cargo.toml`)**: Keep zero warnings under `unsafe_op_in_unsafe_fn`, `missing_debug_implementations` (all public types must implement `Debug`), `rust_2018_idioms`, `clippy::all`, and `clippy::no_effect_underscore_binding`.
- **Feature Flags**: Layer 0–4 crates default to `default = []` (`#![no_std]`); `alloc` and `std` are opt-in and propagate downward. Only `volt-nv-umd`, `volt-vk`, `volt-gl`, and `volt-cli` enable `std` by default.
- **Error Handling**: Use `volt_core::Result<T>` (`core::result::Result<T, volt_core::Error>`). `Error` is a flat, zero-allocation enum (`UnexpectedEof`, `BufferTooSmall`, `Misaligned`, `InvalidEncoding`, `Unsupported`, `DeviceError(u32)`, `TimedOut`, `WouldBlock`, `OutOfMemory`).
- **Zero-Copy Serialization & Arenas**: Parse/emit binary protocols with `ByteView<'a>` and `ByteWriter<'a>` over borrowed slices or fixed stack arrays (`[0u8; N]`). Use 32-bit `Id<T>` (`NonZeroU32` + `PhantomData`) for pointer-free SoA tables.
- **Dependency Injection**: Parameterize driver/hardware components over traits (`PlatformHal`, `MmioRegion`, `DmaAllocator`, `Clock`, `PowerDomain`, `MsgqRegs`, `MsgqMem`, `KmdTransport`) rather than globals or concrete OS types.
- **Polling, Power & Idle State**: Never busy-spin indefinitely. Use `volt_hal::Clock` with exponential backoff transitioning from `delay_us` (short spin) to `sleep_us` (low-power yield). Respect `PowerProfile` (`BatterySaver` / `Balanced` / `Performance`) and `VcpuExit::Halted` for tickless emulation.
- **ABI & Layout Safety**:
  - Every `#[repr(C)]` struct in `crates/gpu/nvidia/volt-nv-hw/src/uapi.rs` must have a compile-time `const _: () = assert!(core::mem::size_of::<T>() == N);` and stay byte-exact with `crates/gpu/nvidia/volt-nv-linux/kbuild/volt_nv_shim.c`.
  - Any new FFI function exported from `volt-nv-linux/src/lib.rs` to `volt_nv_shim.c` **must** be added as `-u <symbol>` in `crates/gpu/nvidia/volt-nv-linux/kbuild/Makefile` (the linker runs `ld -r --gc-sections`).
- **Hardware Gotchas**:
  - **Chipset detection** (`chipset.rs`): Turing/Ampere read `NV_PMC_BOOT_0` (`0x0`); Ada/Hopper/Blackwell zero `BOOT_0` arch bits and require `NV_PMC_BOOT_42` (`0xA00`). Treat `0x0`, `0xFFFF_FFFF`, and `0xBADF_xxxx` MMIO reads as bus errors.
  - **User GPU VA range** (`uapi.rs`): `VM_BIND` addresses must stay within `VOLT_USER_VA_MIN..VOLT_USER_VA_MAX` (`0x0000_0010_0000_0000..0x0000_00FF_FFFF_F000`) to avoid GSP-RM split-VAS and kernel channel apertures.
  - **MMU V3 dual PDE0** (`mmu.rs`): 64K big-page half shifts right by 8 bits; 4K small-page half shifts right by 12 bits.
  - **MSGQ v2.0 sizing** (`rmapi.rs`): Max element size is 64 KiB (`65536`), max single RPC payload is `65480` bytes; larger payloads require `RpcFunction::ContinuationRecord` chaining.
- **Commits**: Subsystem-prefixed imperative style, e.g. `nv-gsp: fix MSGQ wrap checksum`, `nv-uapi: add VM_BIND flags`. (Repo uses Git + Jujutsu `.jj/`.)

## Important Files

- `Cargo.toml` — 23-crate workspace manifest, resolver v3, shared lints, zero external dependencies, dev/release/release-size profiles.
- `rustfmt.toml` — Formatting rules.
- `docs/architecture.md` — Layering, kernel/userspace separation, and energy/performance invariants.
- `crates/core/volt-core/src/lib.rs` — `Error`, `Result`, `Id<T>`, `ByteView`, `ByteWriter`, `PowerProfile`.
- `crates/core/volt-hal/src/lib.rs` — Core HAL traits (`PlatformHal`, `MmioRegion`, `DmaAllocator`, `Clock`, `PowerDomain`).
- `crates/gpu/nvidia/volt-nv-hw/src/{uapi,regs,mmu,chipset}.rs` — Shared hardware & `/dev/volt_nv` UAPI v1.1 ABI contract.
- `crates/gpu/nvidia/volt-nv-gsp/src/{lib,msgq,rmapi,wpr,radix3,fsp,fmc,vram,ce,sequencer}.rs` — GSP-RM runtime, VRAM/VAS allocator, Copy Engine.
- `crates/gpu/nvidia/volt-nv-kmd/src/lib.rs` — OS-agnostic `NvDevice<H>` KMD state machine.
- `crates/gpu/nvidia/volt-nv-linux/src/lib.rs` & `kbuild/{volt_nv_shim.c,Makefile,Kbuild}` — Linux kernel driver FFI bridge and module build.
- `tools/volt-cli/src/main.rs` — Userspace ioctl CLI and live DMA/channel stress tests.

## Runtime/Tooling Preferences

- **Toolchain**: Rust Edition `2024`, MSRV `1.85`, Cargo workspace `resolver = "3"`.
- **Zero External Dependencies**: Do **not** add crates.io dependencies or proc-macros to `[dependencies]` or `[dev-dependencies]`. All dependencies must be internal `{ workspace = true }` crates.
- **No Codegen**: No `build.rs`, `bindgen`, or proc-macros; wire/register structs are hand-written zero-copy Rust.
- **Kernel Module (`kbuild`) Requirements**: Building `volt_nv.ko` requires Linux kernel headers (`/lib/modules/$(uname -r)/build`), `x86_64-unknown-none` target, `rust-src` component (compiles `core` from sysroot), and a `rustc` supporting `-Z` kernel mitigation flags (`-Z plt=yes`, `-Z retpoline`, `-Z retpoline-external-thunk`, `-Z cf-protection=branch`, `-Z function-return=thunk-extern`).
- **Live Silicon Module Params** (`volt_nv_shim.c`): `boot_gsp` (default `false`), `probe_controls` (`true`), `test_ce_dma` (`true`), `diag_mode` (`0`), and firmware paths (`gsp_fw_path`, `bl_fw_path`, `fmc_fw_path`).

## Testing & QA

- **Framework**: Built-in Rust test harness (`cargo test`) with zero external test/mock crates (`[dev-dependencies]` is empty across all crates).
- **Layout & Placement**: All tests live inline at the bottom of source modules in `#[cfg(test)] mod tests { use super::*; ... }` (no `tests/` or `benches/` directories). Crates are `#![no_std]`, so test modules needing heap buffers pull in `extern crate std;`.
- **In-Memory Mocks**: Tests are 100% deterministic, fast (<1s workspace-wide), and require no GPU hardware, kernel headers, files, network, or env vars. Mock HAL/MMIO traits locally using `core::cell::Cell` / `RefCell`:
  - `MockHal`, `MockMmio`, `MockClock` (virtual nanosecond stepping — never sleep host threads), `DummyDma` (`crates/gpu/nvidia/volt-nv-kmd/src/lib.rs`).
  - `MockRegs`/`LoopbackRegs`, `MockMem`/`LoopbackMem` (`volt-nv-gsp/src/{msgq,rmapi}.rs`).
  - `MockBlackwellMmio` with BAR0 window/PRAMIN emulation (`volt-nv-gsp/src/vram.rs`).
- **Required Test Patterns**:
  - **Wire/protocol roundtrips**: Encode via `ByteWriter` into a fixed stack buffer, assert exact byte count, decode via `ByteView`, assert structural equality.
  - **Bit-exact vectors**: Assert exact hex constants for MMU V3 PTEs/PDEs, pushbuffers, and Linux ioctl encodings (`volt-nv-hw/src/{mmu,uapi}.rs`).
  - **Ring wrap & corruption**: Cover wrap-around across ring boundaries and corrupted checksum/header rejection (`volt-nv-gsp/src/{queue,msgq}.rs`).
  - **Zero-leak teardown**: Allocator/page-table tests must assert `used_pages == 0` / `active == 0` after cleanup (`volt-nv-gsp/src/vram.rs`).
- **Verification Baseline** (no hosted CI workflows or git hooks are configured; run manually before finalizing):
  1. `cargo fmt --all -- --check`
  2. `cargo clippy --workspace --all-targets`
  3. `cargo check --workspace --all-targets`
  4. `cargo test --workspace`
- **Live Hardware QA**: Kernel CE DMA self-test (`test_ce_dma=true` on module load) and userspace `volt memtest` / `volt chantest` against `/dev/volt_nv`.
