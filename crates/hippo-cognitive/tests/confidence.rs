use hippo_cognitive::confidence::{
    score, ConfidencePolicy, OutcomeEvidence, ScoreError, ENGINE, ENGINE_VERSION, MODEL,
};
use hippo_cognitive::decay::{hybrid_decay_factor_scaled, L3_TIME_SCALE_VS_L2};
use hippo_cognitive::reliability::{lower_bound, BetaPrior};
use jiff::{SignedDuration, Timestamp};

fn policy() -> ConfidencePolicy {
    ConfidencePolicy {
        credibility: 0.95,
        prior: BetaPrior::JEFFREYS,
        freshness_time_scale: L3_TIME_SCALE_VS_L2,
    }
}

#[test]
fn confidence_is_reliability_times_freshness() {
    let now = "2026-12-13T12:00:00Z".parse::<Timestamp>().unwrap();
    let evidence = OutcomeEvidence {
        successes: 120,
        failures: 1,
        last_verified_success: Some(now - SignedDuration::from_hours(240)),
    };
    let s = score(&evidence, &policy(), now).unwrap();
    let reliability = lower_bound(120, 1, BetaPrior::JEFFREYS, 0.95).unwrap();
    let freshness = f64::from(hybrid_decay_factor_scaled(10.0, false, L3_TIME_SCALE_VS_L2));
    assert_eq!(s.reliability, reliability);
    assert_eq!(s.freshness, freshness);
    assert_eq!(s.confidence, reliability * freshness);
    assert!(s.confidence < s.reliability);
}

#[test]
fn explain_records_engine_policy_and_inputs() {
    let now = "2026-12-13T12:00:00Z".parse::<Timestamp>().unwrap();
    let evidence = OutcomeEvidence {
        successes: 3,
        failures: 0,
        last_verified_success: Some(now - SignedDuration::from_hours(36)),
    };
    let s = score(&evidence, &policy(), now).unwrap();
    assert_eq!(s.explain.engine, ENGINE);
    assert_eq!(s.explain.engine_version, ENGINE_VERSION);
    assert_eq!(s.explain.model, MODEL);
    assert_eq!(s.explain.days_since_verified_success, Some(1.5));
    assert_eq!(s.explain.computed_at, now);
    let json = serde_json::to_value(&s.explain).unwrap();
    assert_eq!(json["prior"]["alpha"], 0.5);
    assert_eq!(json["credibility"], 0.95);
}

#[test]
fn never_verified_means_zero_confidence() {
    let now = Timestamp::now();
    let evidence = OutcomeEvidence {
        successes: 0,
        failures: 7,
        last_verified_success: None,
    };
    let s = score(&evidence, &policy(), now).unwrap();
    assert_eq!(s.freshness, 0.0);
    assert_eq!(s.confidence, 0.0);
    assert_eq!(s.explain.days_since_verified_success, None);
}

#[test]
fn future_success_counts_as_now() {
    let now = Timestamp::now();
    let evidence = OutcomeEvidence {
        successes: 50,
        failures: 0,
        last_verified_success: Some(now + SignedDuration::from_mins(5)),
    };
    let s = score(&evidence, &policy(), now).unwrap();
    assert_eq!(s.freshness, 1.0);
    assert_eq!(s.confidence, s.reliability);
}

#[test]
fn hebbian_use_cannot_raise_confidence() {
    // Confidence depends only on outcomes and time: the same evidence gives
    // the same score however often the item was retrieved.
    let now = Timestamp::now();
    let evidence = OutcomeEvidence {
        successes: 20,
        failures: 0,
        last_verified_success: Some(now),
    };
    let a = score(&evidence, &policy(), now).unwrap();
    let b = score(&evidence, &policy(), now).unwrap();
    assert_eq!(a, b);
    assert!(a.confidence < 0.98);
}

#[test]
fn invalid_policy_is_rejected() {
    let now = Timestamp::now();
    let evidence = OutcomeEvidence {
        successes: 1,
        failures: 0,
        last_verified_success: Some(now),
    };
    let mut p = policy();
    p.credibility = 1.0;
    assert_eq!(
        score(&evidence, &p, now),
        Err(ScoreError::InvalidCredibility(1.0))
    );
    let mut p = policy();
    p.prior = BetaPrior {
        alpha: -1.0,
        beta: 1.0,
    };
    assert!(matches!(
        score(&evidence, &p, now),
        Err(ScoreError::InvalidPrior(_))
    ));
    let mut p = policy();
    p.freshness_time_scale = 0.0;
    assert_eq!(
        score(&evidence, &p, now),
        Err(ScoreError::InvalidTimeScale(0.0))
    );
}

#[test]
fn explain_serializes_computed_at_as_rfc3339_utc() {
    let now: Timestamp = "2026-12-13T12:00:00Z".parse().unwrap();
    let evidence = OutcomeEvidence {
        successes: 3,
        failures: 0,
        last_verified_success: Some(now - SignedDuration::from_hours(36)),
    };
    let s = score(&evidence, &policy(), now).unwrap();
    let json = serde_json::to_value(&s.explain).unwrap();
    assert_eq!(json["computed_at"], "2026-12-13T12:00:00Z");
    assert_eq!(json["days_since_verified_success"], 1.5);
    let back: hippo_cognitive::confidence::ConfidenceExplain =
        serde_json::from_value(json).unwrap();
    assert_eq!(back, s.explain);
}

#[test]
fn explain_written_by_0_1_still_deserializes() {
    // 0.1 serialized timestamps with chrono, which may use a `+00:00` offset
    // and fixed-width fractions; stored explanations must stay readable.
    let mut json = serde_json::to_value(
        score(
            &OutcomeEvidence {
                successes: 1,
                failures: 0,
                last_verified_success: None,
            },
            &policy(),
            "2026-12-13T12:00:00Z".parse().unwrap(),
        )
        .unwrap()
        .explain,
    )
    .unwrap();
    json["computed_at"] = "2026-12-13T12:00:00.500+00:00".into();
    let back: hippo_cognitive::confidence::ConfidenceExplain =
        serde_json::from_value(json).unwrap();
    assert_eq!(
        back.computed_at,
        "2026-12-13T12:00:00.5Z".parse::<Timestamp>().unwrap()
    );
}
