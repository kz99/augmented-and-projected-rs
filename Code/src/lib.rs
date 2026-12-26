//! Scalar and interleaved linear codes over GF(2^128).
//!
//! Start with [`CodeSpec`] to describe a map and [`CodeSetup`] to fix its public
//! weights. Call [`CodeSetup::prepare`] once, then [`Code::encode`] for each
//! message. [`codes`] also describes the interleaved layout used by the PCS.
//!
//! Each Cargo package selects one family. The public API is shared by
//! `pcs_rs`, `pcs_elliptic` and `pcs_projected`. The default `pcs` feature adds
//! polynomial commitments, verification and the benchmark wire format.
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod codes;
mod execution;
#[cfg(any(feature = "pcs", backend = "elliptic"))]
mod multilinear;
#[cfg(any(feature = "pcs", not(backend = "elliptic")))]
mod native;
mod options;
#[cfg(feature = "pcs")]
mod pcs;

pub use codes::{Code, CodeConfig, CodeSetup, CodeSpec, FAMILY, SetupPhase, WeightSource};
use execution::Execution;
pub use execution::worker_activity;
pub use options::{OptimizationConfig, Workers};
pub use p3_binary_field::{Ghash128 as E, TowerLevel};
#[cfg(feature = "pcs")]
pub use pcs::*;
