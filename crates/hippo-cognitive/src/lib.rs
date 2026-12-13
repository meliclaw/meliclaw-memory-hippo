//! Stateless cognitive scoring engine.
//!
//! The formulas that decide how strongly something should be remembered,
//! trusted or reinforced, with no storage behind them: callers pass evidence
//! in and get scores, explanations and signals back. `shodh-memory` uses the
//! decay and Hebbian functions on its own graph; an external orchestrator can
//! score items it stores elsewhere with [`confidence`] and [`signals`] without
//! running the memory server.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod confidence;
pub mod constants;
pub mod decay;
pub mod hebbian;
pub mod reliability;
pub mod signals;
