//! Vulkan Installable Client Driver (ICD) built on `volt-nv-umd` and `volt-shader`.

#![cfg_attr(not(feature = "std"), no_std)]

/// Vulkan ICD loader interface version supported by `volt-vk`.
pub const VK_ICD_INTERFACE_VERSION: u32 = 5;
