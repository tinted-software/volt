#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod aarch64;
pub mod devices;
pub mod memory;
pub mod platform;
pub mod system;

#[cfg(feature = "std")]
pub mod host;
#[cfg(feature = "std")]
pub use host::{DumpSurface, FileBackend, MmapRam, StdClock, StdoutConsole, WindowSurface};

#[cfg(all(target_os = "linux", feature = "std", feature = "user"))]
pub mod user;

pub use aarch64::cpu::Cpu;
pub use platform::{BlockBackend, Clock, Console, NullClock, NullConsole, PhysMap, Timer};
#[cfg(all(target_os = "linux", feature = "std", feature = "user"))]
pub use user::Error;
pub use volt_compiler::target::{ExecImage, ExecMemory};
pub use volt_gpu::hal::{NullSurface, PixelFormat, Surface};
