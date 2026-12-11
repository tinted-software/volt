//! OpenGL / OpenGL ES ICD built on `volt-nv-umd` and `volt-shader`.

#![cfg_attr(not(feature = "std"), no_std)]

/// Supported OpenGL / GLES API profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlProfile {
    Core { major: u8, minor: u8 },
    Es { major: u8, minor: u8 },
}
