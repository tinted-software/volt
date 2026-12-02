//! Host OS implementations of emulator platform traits (`std`, Unix).

pub mod block;
pub mod clock;
pub mod console;
pub mod ram;
pub mod surface;

pub use block::FileBackend;
pub use clock::StdClock;
pub use console::StdoutConsole;
pub use ram::MmapRam;
pub use surface::{DumpSurface, WindowSurface};
