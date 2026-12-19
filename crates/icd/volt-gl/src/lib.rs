//! EGL pbuffer contexts and programmable OpenGL on Intel Gen9.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(all(
    feature = "intel",
    target_os = "linux",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod egl;
#[cfg(all(
    feature = "intel",
    target_os = "linux",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod gl;
#[cfg(all(
    feature = "capi",
    feature = "intel",
    target_os = "linux",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod glvnd;

/// Supported OpenGL / GLES API profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlProfile {
    Core { major: u8, minor: u8 },
    Es { major: u8, minor: u8 },
}
