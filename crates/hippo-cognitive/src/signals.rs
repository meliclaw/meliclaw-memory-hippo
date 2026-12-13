//! Signals for a governance layer to act on.
//!
//! The engine never promotes or pauses anything itself. It reports
//! *candidates*; whoever owns the item decides (for example through a
//! maker-checker review).

use serde::{Deserialize, Serialize};

use crate::confidence::ConfidenceScore;

/// Outcomes inside the observation window the caller chose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowOutcomes {
    /// Successes in the window.
    pub successes: u64,
    /// Failures in the window.
    pub failures: u64,
}

impl WindowOutcomes {
    /// Share of failures, `0.0` for an empty window.
    pub fn failure_rate(&self) -> f64 {
        let total = self.successes + self.failures;
        if total == 0 {
            0.0
        } else {
            self.failures as f64 / total as f64
        }
    }
}

/// When repeated failures become a contradiction candidate. Both conditions
/// must hold, so a single failure on a rarely used item and a low rate on a
/// heavily used one are both ignored. No default: the values are policy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FailurePolicy {
    /// Minimum failures in the window.
    pub min_failures: u64,
    /// Minimum failure rate in the window, in `[0, 1]`.
    pub min_failure_rate: f64,
}

impl FailurePolicy {
    /// Whether the rate is a valid probability.
    pub fn is_valid(&self) -> bool {
        (0.0..=1.0).contains(&self.min_failure_rate)
    }
}

/// A candidate for the owner of the item to review.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "signal", rename_all = "snake_case")]
pub enum Signal {
    /// Repeated failures suggest the item no longer holds.
    ContradictionCandidate {
        /// Failures in the window.
        failures: u64,
        /// Failure rate in the window.
        failure_rate: f64,
    },
    /// Confidence reached the promotion threshold.
    PromotionCandidate {
        /// Confidence that reached it.
        confidence: f64,
        /// Threshold that was applied.
        threshold: f64,
    },
}

/// Evaluate the signals for one item.
///
/// A contradiction candidate suppresses the promotion candidate: nothing with
/// unresolved failures is proposed for promotion. Without a
/// `promotion_threshold` only contradictions are evaluated. Returns `None`
/// when `failure_policy` is invalid.
pub fn evaluate(
    window: &WindowOutcomes,
    failure_policy: &FailurePolicy,
    score: &ConfidenceScore,
    promotion_threshold: Option<f64>,
) -> Option<Vec<Signal>> {
    if !failure_policy.is_valid() {
        return None;
    }
    let rate = window.failure_rate();
    if window.failures >= failure_policy.min_failures
        && window.failures > 0
        && rate >= failure_policy.min_failure_rate
    {
        return Some(vec![Signal::ContradictionCandidate {
            failures: window.failures,
            failure_rate: rate,
        }]);
    }
    let mut signals = Vec::new();
    if let Some(threshold) = promotion_threshold {
        if score.confidence >= threshold {
            signals.push(Signal::PromotionCandidate {
                confidence: score.confidence,
                threshold,
            });
        }
    }
    Some(signals)
}
