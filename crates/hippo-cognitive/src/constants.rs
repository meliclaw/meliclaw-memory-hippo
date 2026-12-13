//! Scoring constants of the cognitive engine.
//!
//! Single owner of the decay and Hebbian parameters; `shodh-memory` re-exports
//! them from its own `constants` module.

// =============================================================================
// HYBRID DECAY MODEL (SHO-103)
// Wixted & Ebbesen (1991): exponential for consolidation, power-law for
// long-term retention.
// =============================================================================

/// Crossover point in days from exponential to power-law decay
///
/// Below this threshold: exponential decay (fast consolidation)
/// Above this threshold: power-law decay (slow long-term forgetting)
///
/// Justification:
/// - 3 days matches memory consolidation window in neuroscience
/// - Hippocampal-cortical transfer takes ~72 hours
/// - Short-term plasticity is exponential, long-term follows power-law
///
/// Reference: Wixted (2004) "The psychology and neuroscience of forgetting"
pub const DECAY_CROSSOVER_DAYS: f64 = 3.0;

/// Power-law exponent (β) for long-term forgetting
///
/// Formula: A(t) = A_cross × (t / t_cross)^(-β)
///
/// Justification:
/// - β = 0.5 produces moderate long-term retention
/// - Lower β (0.3) = slower forgetting, heavier tail
/// - Higher β (0.7) = faster forgetting, lighter tail
/// - 0.5 matches empirical human forgetting curves
///
/// Reference: Wixted & Ebbesen (1991), Anderson & Schooler (1991)
pub const POWERLAW_BETA: f64 = 0.5;

/// Power-law exponent for potentiated/important memories
///
/// Potentiated synapses and high-importance memories use lower β
/// for even slower forgetting (heavier tail).
///
/// Justification:
/// - 0.3 exponent means 50% retention at ~11 days vs ~4 days for β=0.5
/// - Matches LTP protection ratio (10x slower decay)
pub const POWERLAW_BETA_POTENTIATED: f64 = 0.3;

/// Exponential decay rate (λ) for consolidation phase
///
/// Used during t < DECAY_CROSSOVER_DAYS.
/// λ = ln(2) / half_life, where half_life ≈ 1 day for consolidation.
///
/// Justification:
/// - Fast initial decay clears noise and weak associations
/// - Matches short-term synaptic depression rates
/// - After 3 days at this rate: ~12.5% retention → power-law takes over
pub const DECAY_LAMBDA_CONSOLIDATION: f64 = 0.693; // ln(2) / 1.0 day

// =============================================================================
// TIERED EDGE DECAY
// Per-tier exponential rates, maximum ages and prune floors.
// =============================================================================

/// Decay rate per hour for unused L1 edges
///
/// Calibrated so edges reach L1_PRUNE_THRESHOLD (0.1) at 48 hours:
/// 0.4 × e^(-0.029 × 48) ≈ 0.1
pub const L1_DECAY_PER_HOUR: f32 = 0.029;

/// Maximum age in hours before L1 edge must promote or die
///
/// 48-hour window gives edges time to accumulate co-activations before pruning.
pub const L1_MAX_AGE_HOURS: u32 = 48;

/// Minimum weight threshold for L1 edges
///
/// Edges below this are immediately pruned.
pub const L1_PRUNE_THRESHOLD: f32 = 0.1;

/// Decay rate per day for unused L2 edges
///
/// Calibrated so edges reach L2_PRUNE_THRESHOLD (0.2) at 30 days:
/// 0.5 × e^(-0.031 × 30) ≈ 0.2
pub const L2_DECAY_PER_DAY: f32 = 0.031;

/// Maximum age in days before L2 edge must promote or die
///
/// 30-day window gives episodic associations a full month to consolidate to L3.
pub const L2_MAX_AGE_DAYS: u32 = 30;

/// Minimum weight threshold for L2 edges
///
/// Higher bar than L1 - weak edges don't survive episodic tier.
pub const L2_PRUNE_THRESHOLD: f32 = 0.2;

/// Decay rate per month for unused L3 edges
///
/// Very slow decay: 2% per month. Near-permanent.
pub const L3_DECAY_PER_MONTH: f32 = 0.02;

/// Minimum weight threshold for L3 edges
///
/// Highest bar - only strongest associations remain.
pub const L3_PRUNE_THRESHOLD: f32 = 0.3;

// =============================================================================
// HEBBIAN STRENGTHENING
// =============================================================================

/// Learning rate for Hebbian edge strengthening
///
/// How much edge strength increases per co-activation.
///
/// Justification:
/// - 0.1 (10%) is moderate - requires ~10 co-activations to saturate
/// - Matches empirical synaptic LTP rates
///
/// Reference: Bi & Poo (1998), Hebbian learning
pub const LTP_LEARNING_RATE: f32 = 0.1;

/// Weight boost per co-access event
///
/// When two memories are retrieved together, their edge strengthens by 15%.
pub const TIER_CO_ACCESS_BOOST: f32 = 0.15;
