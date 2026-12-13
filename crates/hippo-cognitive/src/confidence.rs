//! Confidence = reliability × freshness.
//!
//! *Reliability* is the Bayesian lower bound of the success rate
//! ([`crate::reliability`]); *freshness* is the hybrid decay curve
//! ([`crate::decay`]) evaluated on the time since the last verified success.
//! Confidence is the only quantity meant to be compared against an acceptance
//! threshold. Hebbian strength measures use, not correctness, and never enters
//! it.

use std::fmt;

use jiff::Timestamp;
use serde::{Deserialize, Serialize};

use crate::decay::hybrid_decay_factor_scaled;
use crate::reliability::{lower_bound, BetaPrior};

/// Name reported in every explanation.
pub const ENGINE: &str = "hippo-cognitive";
/// Crate version reported in every explanation, so a stored score can be
/// traced to the formula that produced it.
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Identifier of the confidence model; changes whenever the formula does.
pub const MODEL: &str = "reliability_x_freshness/v1";

/// How confidence is computed. There is no default: credibility and the
/// freshness time scale are policy decisions of the caller.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConfidencePolicy {
    /// Probability that the true success rate exceeds the reported
    /// reliability, in `(0, 1)`.
    pub credibility: f64,
    /// Prior over the success rate; [`BetaPrior::JEFFREYS`] is the neutral
    /// choice.
    pub prior: BetaPrior,
    /// Speed of time on the decay curve, `> 0`. `1.0` is the episodic
    /// reference curve (half-life ≈ 1 day);
    /// [`crate::decay::L3_TIME_SCALE_VS_L2`] is the semantic tier (≈46×
    /// slower). Smaller values keep verified items fresh for longer.
    pub freshness_time_scale: f64,
}

impl ConfidencePolicy {
    /// Check every field, reporting the first invalid one.
    pub fn validate(&self) -> Result<(), ScoreError> {
        if !(self.credibility > 0.0 && self.credibility < 1.0) {
            return Err(ScoreError::InvalidCredibility(self.credibility));
        }
        if !self.prior.is_valid() {
            return Err(ScoreError::InvalidPrior(self.prior));
        }
        if !(self.freshness_time_scale.is_finite() && self.freshness_time_scale > 0.0) {
            return Err(ScoreError::InvalidTimeScale(self.freshness_time_scale));
        }
        Ok(())
    }
}

/// Outcome evidence for one scored item.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OutcomeEvidence {
    /// Verified successful executions.
    pub successes: u64,
    /// Failed executions.
    pub failures: u64,
    /// When the most recent verified success happened; `None` if there has
    /// never been one.
    pub last_verified_success: Option<Timestamp>,
}

/// A computed confidence with its components.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfidenceScore {
    /// `reliability × freshness`, in `[0, 1]`.
    pub confidence: f64,
    /// Lower credible bound of the success rate, in `[0, 1]`.
    pub reliability: f64,
    /// Decay factor since the last verified success, in `[0, 1]`.
    pub freshness: f64,
    /// Everything needed to reproduce the score.
    pub explain: ConfidenceExplain,
}

/// Reproducibility record stored next to a confidence value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfidenceExplain {
    /// Always [`ENGINE`].
    pub engine: String,
    /// Always [`ENGINE_VERSION`].
    pub engine_version: String,
    /// Always [`MODEL`].
    pub model: String,
    /// Verified successes counted.
    pub successes: u64,
    /// Failed executions counted.
    pub failures: u64,
    /// Credibility of the reliability bound.
    pub credibility: f64,
    /// Prior used for the reliability bound.
    pub prior: BetaPrior,
    /// Time scale used for freshness.
    pub freshness_time_scale: f64,
    /// Days between the last verified success and `computed_at`; `None` when
    /// there has been no verified success.
    pub days_since_verified_success: Option<f64>,
    /// Evaluation instant. Serialized as RFC 3339 in UTC; also reads the
    /// `+00:00` form written by 0.1.
    pub computed_at: Timestamp,
}

/// Invalid scoring input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScoreError {
    /// Credibility outside `(0, 1)`.
    InvalidCredibility(f64),
    /// Prior pseudo-counts not finite and positive.
    InvalidPrior(BetaPrior),
    /// Freshness time scale not finite and positive.
    InvalidTimeScale(f64),
}

impl fmt::Display for ScoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCredibility(v) => write!(f, "credibility must be in (0, 1), got {v}"),
            Self::InvalidPrior(p) => write!(
                f,
                "prior pseudo-counts must be finite and positive, got alpha={} beta={}",
                p.alpha, p.beta
            ),
            Self::InvalidTimeScale(v) => {
                write!(
                    f,
                    "freshness time scale must be finite and positive, got {v}"
                )
            }
        }
    }
}

impl std::error::Error for ScoreError {}

/// Score one item as of `now`.
///
/// An item with no verified success has freshness `0` and therefore confidence
/// `0`: failures alone can never make something trustworthy. A last success
/// timestamped after `now` (clock skew) counts as zero elapsed time.
pub fn score(
    evidence: &OutcomeEvidence,
    policy: &ConfidencePolicy,
    now: Timestamp,
) -> Result<ConfidenceScore, ScoreError> {
    policy.validate()?;
    let reliability = lower_bound(
        evidence.successes,
        evidence.failures,
        policy.prior,
        policy.credibility,
    )
    .ok_or(ScoreError::InvalidPrior(policy.prior))?;

    let days_since = evidence
        .last_verified_success
        // Whole milliseconds, as in 0.1, so scores stay bit-identical.
        .map(|at| (now.duration_since(at).as_millis() as f64 / 86_400_000.0).max(0.0));
    let freshness = match days_since {
        Some(days) => f64::from(hybrid_decay_factor_scaled(
            days,
            false,
            policy.freshness_time_scale,
        )),
        None => 0.0,
    };

    Ok(ConfidenceScore {
        confidence: (reliability * freshness).clamp(0.0, 1.0),
        reliability,
        freshness,
        explain: ConfidenceExplain {
            engine: ENGINE.to_owned(),
            engine_version: ENGINE_VERSION.to_owned(),
            model: MODEL.to_owned(),
            successes: evidence.successes,
            failures: evidence.failures,
            credibility: policy.credibility,
            prior: policy.prior,
            freshness_time_scale: policy.freshness_time_scale,
            days_since_verified_success: days_since,
            computed_at: now,
        },
    })
}
