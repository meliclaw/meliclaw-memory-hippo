"""Stateless cognitive scoring (decay, Hebbian, reliability, confidence, signals).

The formulas live in the Rust crate ``hippo-cognitive``; this package only
exposes them, so Python callers and Rust callers always compute the same value.
"""

from hippo_cognitive._native import (
    ENGINE,
    ENGINE_VERSION,
    L3_TIME_SCALE_VS_L2,
    MODEL,
    ConfidenceScore,
    evaluate_signals,
    hebbian_strengthen,
    hybrid_decay_factor,
    reliability_lower_bound,
    score_confidence,
)

__all__ = [
    "ENGINE",
    "ENGINE_VERSION",
    "L3_TIME_SCALE_VS_L2",
    "MODEL",
    "ConfidenceScore",
    "evaluate_signals",
    "hebbian_strengthen",
    "hybrid_decay_factor",
    "reliability_lower_bound",
    "score_confidence",
]
