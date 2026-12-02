//! Executable memory abstraction traits (`no_std`) and host OS W^X backend (`std`).

#[cfg(feature = "std")]
mod host;
#[cfg(feature = "std")]
pub use host::{
    ExecError, HostExecImage, HostExecMemory, instruction_barrier, map_code, resolve_host_symbol,
    sync_icache,
};

/// An owned, immutable executable memory region produced by [`ExecMemory`].
///
/// Implementations must guarantee that `as_ptr()` points to `len()` readable,
/// executable bytes for the lifetime of `self`, and that W^X is upheld (never
/// simultaneously writable and executable).
pub trait ExecImage: Send + Sync {
    fn as_ptr(&self) -> *const u8;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn code(&self) -> &[u8] {
        // SAFETY: implementations guarantee `as_ptr()` is valid for `len()` readable bytes.
        unsafe { core::slice::from_raw_parts(self.as_ptr(), self.len()) }
    }
}

pub trait ExecMemory: Send + Sync {
    type Image: ExecImage;
    type Error: core::error::Error + Send + Sync + 'static;

    fn map_code(&self, code: &[u8]) -> Result<Self::Image, Self::Error>;

    /// Synchronize the calling thread's instruction fetch pipeline with code
    /// mapped on another thread.
    fn instruction_barrier(&self) {}
}
