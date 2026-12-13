use hippo_cognitive::confidence::{score, ConfidencePolicy, ConfidenceScore, OutcomeEvidence};
use hippo_cognitive::decay::L3_TIME_SCALE_VS_L2;
use hippo_cognitive::reliability::BetaPrior;
use hippo_cognitive::signals::{evaluate, FailurePolicy, Signal, WindowOutcomes};
use jiff::Timestamp;

fn scored(successes: u64) -> ConfidenceScore {
    let now = Timestamp::now();
    score(
        &OutcomeEvidence {
            successes,
            failures: 0,
            last_verified_success: Some(now),
        },
        &ConfidencePolicy {
            credibility: 0.95,
            prior: BetaPrior::JEFFREYS,
            freshness_time_scale: L3_TIME_SCALE_VS_L2,
        },
        now,
    )
    .unwrap()
}

const POLICY: FailurePolicy = FailurePolicy {
    min_failures: 3,
    min_failure_rate: 0.2,
};

#[test]
fn contradiction_needs_count_and_rate() {
    let s = scored(10);
    let hit = WindowOutcomes {
        successes: 8,
        failures: 3,
    };
    assert_eq!(
        evaluate(&hit, &POLICY, &s, None).unwrap(),
        vec![Signal::ContradictionCandidate {
            failures: 3,
            failure_rate: 3.0 / 11.0
        }]
    );
    let few = WindowOutcomes {
        successes: 1,
        failures: 2,
    };
    assert!(evaluate(&few, &POLICY, &s, None).unwrap().is_empty());
    let diluted = WindowOutcomes {
        successes: 100,
        failures: 5,
    };
    assert!(evaluate(&diluted, &POLICY, &s, None).unwrap().is_empty());
}

#[test]
fn zero_minimums_never_flag_an_empty_window() {
    let lax = FailurePolicy {
        min_failures: 0,
        min_failure_rate: 0.0,
    };
    let empty = WindowOutcomes {
        successes: 0,
        failures: 0,
    };
    assert!(evaluate(&empty, &lax, &scored(5), None).unwrap().is_empty());
}

#[test]
fn promotion_is_a_candidate_and_yields_to_contradictions() {
    let strong = scored(200);
    let clean = WindowOutcomes {
        successes: 20,
        failures: 0,
    };
    let signals = evaluate(&clean, &POLICY, &strong, Some(0.98)).unwrap();
    assert!(
        matches!(signals.as_slice(), [Signal::PromotionCandidate { threshold, .. }] if *threshold == 0.98)
    );
    let failing = WindowOutcomes {
        successes: 5,
        failures: 4,
    };
    let signals = evaluate(&failing, &POLICY, &strong, Some(0.98)).unwrap();
    assert!(matches!(
        signals.as_slice(),
        [Signal::ContradictionCandidate { .. }]
    ));
    assert!(evaluate(&clean, &POLICY, &scored(10), Some(0.98))
        .unwrap()
        .is_empty());
}

#[test]
fn signals_serialize_with_a_tag() {
    let json = serde_json::to_value(Signal::ContradictionCandidate {
        failures: 3,
        failure_rate: 0.5,
    })
    .unwrap();
    assert_eq!(json["signal"], "contradiction_candidate");
}

#[test]
fn invalid_failure_policy_is_rejected() {
    let bad = FailurePolicy {
        min_failures: 1,
        min_failure_rate: 1.5,
    };
    let w = WindowOutcomes {
        successes: 1,
        failures: 1,
    };
    assert_eq!(evaluate(&w, &bad, &scored(1), None), None);
}
