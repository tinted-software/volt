//! Zero-dependency, `#![no_std]`, allocation-free, float-free GPU hardware definitions.
//!
//! Shared across:
//! - Userspace drivers (`volt-gpu`)
//! - Device emulation (`volt-emulator`)
//! - Bare-metal targets (`volt-baremetal`)
//! - Future OS kernel drivers (Linux DRM / FreeBSD / XNU kexts)

#![no_std]

pub mod amdgpu;
pub mod virtio_gpu;
