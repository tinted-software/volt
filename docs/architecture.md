# Volt Architecture & Workspace Plan

Volt is a `#![no_std]`-first, zero-copy, zero-external-dependency Rust systems stack designed to unify:

1. **Binary Decoding & Lifting** (Capstone replacement)
2. **CPU + GPU Compiler & SASS Codegen** (LLVM + Mesa compiler replacement)
3. **System & User-Mode Emulation** (QEMU replacement)
4. **GPU Drivers & Graphics APIs** (NVIDIA GSP kernel driver, Intel Gen9 OpenGL/EGL, Vulkan ICD)

## Crate Layers & Dependency Graph

| Layer | Directory | Crates | `no_std` Default | `kbuild`-Safe | Purpose |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **0. Core & HAL** | `crates/core/` | `volt-core`, `volt-hal` | Yes | Yes | Zero-copy `ByteView`/`ByteWriter`, typed `Id<T>`, `PowerProfile`, OS-agnostic MMIO/DMA/Clock/Power traits |
| **1. ISA** | `crates/isa/` | `volt-isa`, `volt-isa-x86`, `volt-isa-arm64`, `volt-isa-riscv`, `volt-isa-sass` | Yes | Yes | Zero-copy instruction decoding, encoding, and lifting for CPU ISAs + NVIDIA SM75+ SASS |
| **2. Compiler** | `crates/compiler/` | `volt-ir`, `volt-opt`, `volt-codegen`, `volt-shader` | Yes | Yes* | Unified SSA/CFG IR (CPU + SIMT), tiered optimization passes, CPU/SASS codegen, SPIR-V frontend, GLSL to Gen9 EU |
| **3. Emulation** | `crates/emu/` | `volt-emu`, `volt-emu-devices`, `volt-emu-user` | Yes | Yes* | vCPU, soft-MMU, DBT/JIT dispatch, virtual devices (including virtual GSP for driver testing), user-mode ELF/syscall emulation |
| **4. Multi-GPU Drivers** | `crates/gpu/` | `volt-gpu` (shared), `nvidia/volt-nv-{hw,gsp,kmd,linux,umd}`, `intel/volt-intel-gen9` | Yes except userspace backends | `volt-gpu`, `hw`, `gsp`, `kmd`, `linux` | Vendor-agnostic KMD/UMD traits + per-vendor backends with strict kernel vs. userspace separation |
| **5. Graphics ICDs** | `crates/icd/` | `volt-vk`, `volt-gl` | `std` default | No | Vulkan ICD and Intel Gen9 OpenGL/EGL shared library |
| **Tools** | `tools/` | `volt-cli` | No (`std`) | No | Developer CLI for disassembly, shader compilation, emulation, and diagnostics |

*\*When compiled without `alloc`/`std` features.*

## Kernel vs. Userspace Separation

- **Shared Wire/HW Contract (`volt-nv-hw`)**: Pure `#![no_std]`, zero-copy register offsets, pushbuffer/GPFIFO encoders, and `#[repr(C)]` UAPI structs (`DeviceInfo`, `SubmitDesc`).
- **Kernel Space (`volt-nv-gsp` -> `volt-nv-kmd` -> `volt-nv-linux`)**:
  - `volt-nv-kmd` is completely OS-agnostic and parameterized over `volt_hal::PlatformHal`.
  - The exact same KMD core runs inside a Linux kernel module (`volt-nv-linux`), a custom OSDev kernel, or a userspace mock/emulated GSP test harness.
- **NVIDIA userspace (`volt-nv-umd`, `volt-vk`)**:
  - Never depends on `volt-nv-kmd` or `volt-nv-linux`.
  - Communicates with the kernel strictly through `KmdTransport` using `volt-nv-hw::uapi` types (Linux ioctls, custom OSDev IPC, or in-process test transport).
- **Intel userspace (`volt-intel-gen9`, `volt-gl`)**: Uses the existing Linux i915 kernel driver through DRM render-node ioctls.

## Intel Gen9 OpenGL

`volt-gl` exports EGL and OpenGL entry points from `libvolt_gl.so` on Linux x86.
Set `VOLT_DRM_DEVICE` to select an i915 render node (default `/dev/dri/renderD128`).
Bind `EGL_OPENGL_API` and choose `EGL_PBUFFER_BIT` and `EGL_OPENGL_BIT` for a
linear RGBA8 pbuffer. The driver submits clear and draw batches directly to i915.

The programmable path compiles a GLSL 1.20 subset to Gen9 SIMD8 vertex and
fragment kernels, including scalar Boolean expressions, `if`/`else`, `for`,
`while` and `do`/`while`. It supports triangle lists with up to two client vertex
attributes and one interpolated `vec4` varying. It is not an OpenGL conformance
implementation: window surfaces, GLX, textures, depth/stencil, and multisampling
are not supported by this path.

### Installing the userspace libraries

With `cargo-c` installed, stage the Linux shared libraries and their pkg-config
files without modifying the host:

```sh
cargo cinstall -p volt-gl -p volt-vk --library-type cdylib \
  --prefix=/usr --libdir=/usr/lib --destdir=/tmp/volt-stage
```

`volt-gl.pc` links directly to `libvolt_gl`; use the system Khronos EGL and GL
headers. For GLVND dispatch, the install also supplies
`share/glvnd/egl_vendor.d/60_volt.json`. Leave applications linked to the system
`libEGL` and `libGL`; Volt does not replace either library. To select Volt from
the staging directory when testing a headless EGL application, set:

```sh
export LD_LIBRARY_PATH=/tmp/volt-stage/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export __EGL_VENDOR_LIBRARY_FILENAMES=/tmp/volt-stage/usr/share/glvnd/egl_vendor.d/60_volt.json
```

Select `EGL_PLATFORM_SURFACELESS_MESA` with `EGL_DEFAULT_DISPLAY`, then create
an RGBA8 pbuffer. The Vulkan shared library and `volt-vk.pc` are staged too,
but `volt-vk` is not registered with the Vulkan loader: it does not yet export
the Vulkan loader ABI.

## Zero External Dependencies & `kbuild` Strategy

- The workspace intentionally has **zero crates.io dependencies** and **no proc-macro requirements** in kernel-facing crates.
- All `kbuild`-safe crates (`volt-core`, `volt-hal`, `volt-nv-hw`, `volt-nv-gsp`, `volt-nv-kmd`, `volt-nv-linux`) can be compiled directly by Linux `kbuild` using the kernel's `rustc` invocation without Cargo or vendoring external crates.
- Linux-specific `kernel::module!` bindings live solely behind `#[cfg(feature = "kbuild")]` in `volt-nv-linux`, allowing `cargo check --workspace` and `cargo test --workspace` to run cleanly in standard userspace CI.

## Battery Efficiency & Performance Principles

1. **Zero-Copy & Cache-Dense SoA**: Borrowed `ByteView`/`ByteWriter` slices and 32-bit `Id<T>` handles minimize heap churn, pointer chasing, and DRAM bandwidth (lower energy per operation + higher throughput).
2. **Power-Aware Driver Primitives**: `volt-hal::PowerDomain` and `volt-nv-kmd` model `Active`, `Idle`, `D3Hot`, and `D3Cold` transitions, P-state policies, and energy-efficient sleeping (`Clock::sleep_us`) instead of busy-waiting.
3. **Tiered Compilation**: `volt-opt::OptLevel` maps directly from `volt_core::PowerProfile`, enabling fast, low-CPU-energy compilation in `BatterySaver` mode and aggressive register-pressure/occupancy tuning for SASS in `Performance` mode.
4. **Tickless Emulation**: `volt-emu::VcpuExit::Halted` explicitly yields on guest `HLT`/`WFI` rather than spinning host CPU cores.
