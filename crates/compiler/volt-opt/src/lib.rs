//! `#![no_std]` optimization pass pipeline for `volt-ir`.
//!
//! Supports tiered optimization levels so JIT emulation and shader compilation can
//! trade compile-time CPU energy against runtime throughput.

#![no_std]

use volt_core::PowerProfile;

/// Optimization tier balancing compile-time CPU/battery cost vs. generated code quality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptLevel {
    /// Minimal compile latency & CPU energy (baseline JIT / rapid shader warm-up).
    Fast,
    /// Standard optimizations (DCE, CSE, algebraic simplification, copy propagation).
    #[default]
    Standard,
    /// Aggressive optimizations (GVN, LICM, register-pressure/occupancy tuning for SASS).
    Aggressive,
}

impl OptLevel {
    /// Selects a default optimization tier for a given system `PowerProfile`.
    #[inline]
    pub const fn for_power_profile(profile: PowerProfile) -> Self {
        match profile {
            PowerProfile::BatterySaver => Self::Fast,
            PowerProfile::Balanced => Self::Standard,
            PowerProfile::Performance => Self::Aggressive,
        }
    }
}
