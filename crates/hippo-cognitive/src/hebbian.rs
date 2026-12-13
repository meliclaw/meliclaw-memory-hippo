//! Hebbian reinforcement: "neurons that fire together, wire together".
//!
//! Tiers use the same index convention as [`crate::decay::tier_decay_factor`]:
//! `0` working, `1` episodic, `2+` semantic.

use crate::constants::{LTP_LEARNING_RATE, TIER_CO_ACCESS_BOOST};

/// Co-access boost for a tier. Consolidated tiers gain less per co-activation:
/// episodic edges get 80 % of the working-tier boost, semantic edges 50 %.
#[inline]
pub fn tier_co_access_boost(tier: u8) -> f32 {
    match tier {
        0 => TIER_CO_ACCESS_BOOST,
        1 => TIER_CO_ACCESS_BOOST * 0.8,
        _ => TIER_CO_ACCESS_BOOST * 0.5,
    }
}

/// Strength after one co-activation.
///
/// `boost = (η + tier_boost) · (1 − strength) · boost_scale`, capped at `1.0`.
/// The `(1 − strength)` term makes the gain saturating: a strong edge moves
/// little, a weak one moves a lot. `boost_scale` lets callers weight the
/// update (for example by the importance of the source memory); `1.0` is the
/// unweighted rule.
#[inline]
pub fn strengthen(strength: f32, tier: u8, boost_scale: f32) -> f32 {
    let boost = (LTP_LEARNING_RATE + tier_co_access_boost(tier)) * (1.0 - strength) * boost_scale;
    (strength + boost).min(1.0)
}
