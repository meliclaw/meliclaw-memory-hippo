//! Python bindings for `hippo-cognitive`.
//!
//! Thin wrappers only: every number is computed by the Rust crate, so a score
//! produced from Python is bit-for-bit the score a Rust caller would get.

#![forbid(unsafe_code)]

use jiff::tz::Offset;
use jiff::Timestamp;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use hippo_cognitive::confidence::{self, ConfidencePolicy, OutcomeEvidence};
use hippo_cognitive::decay::{hybrid_decay_factor_scaled, L3_TIME_SCALE_VS_L2};
use hippo_cognitive::hebbian;
use hippo_cognitive::reliability::{self, BetaPrior};
use hippo_cognitive::signals::{self, FailurePolicy, Signal, WindowOutcomes};

/// Result of `score_confidence`.
#[pyclass(frozen, module = "hippo_cognitive")]
pub struct ConfidenceScore {
    inner: confidence::ConfidenceScore,
}

#[pymethods]
impl ConfidenceScore {
    /// `reliability × freshness`, in `[0, 1]`.
    #[getter]
    fn confidence(&self) -> f64 {
        self.inner.confidence
    }

    /// Lower credible bound of the success rate.
    #[getter]
    fn reliability(&self) -> f64 {
        self.inner.reliability
    }

    /// Decay factor since the last verified success.
    #[getter]
    fn freshness(&self) -> f64 {
        self.inner.freshness
    }

    /// Reproducibility record, as a plain dict ready to be stored as JSON.
    fn explain<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let e = &self.inner.explain;
        let d = PyDict::new(py);
        d.set_item("engine", &e.engine)?;
        d.set_item("engine_version", &e.engine_version)?;
        d.set_item("model", &e.model)?;
        d.set_item("successes", e.successes)?;
        d.set_item("failures", e.failures)?;
        d.set_item("credibility", e.credibility)?;
        d.set_item("prior_alpha", e.prior.alpha)?;
        d.set_item("prior_beta", e.prior.beta)?;
        d.set_item("freshness_time_scale", e.freshness_time_scale)?;
        d.set_item("days_since_verified_success", e.days_since_verified_success)?;
        // `+00:00`, as in 0.1, so stored explanations keep one format.
        d.set_item(
            "computed_at",
            e.computed_at.display_with_offset(Offset::UTC).to_string(),
        )?;
        d.set_item("reliability", self.inner.reliability)?;
        d.set_item("freshness", self.inner.freshness)?;
        d.set_item("confidence", self.inner.confidence)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "ConfidenceScore(confidence={:.6}, reliability={:.6}, freshness={:.6})",
            self.inner.confidence, self.inner.reliability, self.inner.freshness
        )
    }
}

/// Score one item. `last_verified_success` and `now` must be timezone-aware.
#[pyfunction]
#[pyo3(signature = (
    *, successes, failures, last_verified_success, now,
    credibility, freshness_time_scale, prior_alpha = 0.5, prior_beta = 0.5
))]
#[allow(clippy::too_many_arguments)]
fn score_confidence(
    successes: u64,
    failures: u64,
    last_verified_success: Option<Timestamp>,
    now: Timestamp,
    credibility: f64,
    freshness_time_scale: f64,
    prior_alpha: f64,
    prior_beta: f64,
) -> PyResult<ConfidenceScore> {
    let evidence = OutcomeEvidence {
        successes,
        failures,
        last_verified_success,
    };
    let policy = ConfidencePolicy {
        credibility,
        prior: BetaPrior {
            alpha: prior_alpha,
            beta: prior_beta,
        },
        freshness_time_scale,
    };
    confidence::score(&evidence, &policy, now)
        .map(|inner| ConfidenceScore { inner })
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Contradiction / promotion candidates for one item, as a list of dicts
/// tagged by `signal`.
#[pyfunction]
#[pyo3(signature = (
    *, window_successes, window_failures, min_failures, min_failure_rate,
    score, promotion_threshold = None
))]
fn evaluate_signals<'py>(
    py: Python<'py>,
    window_successes: u64,
    window_failures: u64,
    min_failures: u64,
    min_failure_rate: f64,
    score: &ConfidenceScore,
    promotion_threshold: Option<f64>,
) -> PyResult<Bound<'py, PyList>> {
    let window = WindowOutcomes {
        successes: window_successes,
        failures: window_failures,
    };
    let policy = FailurePolicy {
        min_failures,
        min_failure_rate,
    };
    let found = signals::evaluate(&window, &policy, &score.inner, promotion_threshold)
        .ok_or_else(|| PyValueError::new_err("min_failure_rate must be in [0, 1]"))?;
    let out = PyList::empty(py);
    for signal in found {
        let d = PyDict::new(py);
        match signal {
            Signal::ContradictionCandidate {
                failures,
                failure_rate,
            } => {
                d.set_item("signal", "contradiction_candidate")?;
                d.set_item("failures", failures)?;
                d.set_item("failure_rate", failure_rate)?;
            }
            Signal::PromotionCandidate {
                confidence,
                threshold,
            } => {
                d.set_item("signal", "promotion_candidate")?;
                d.set_item("confidence", confidence)?;
                d.set_item("threshold", threshold)?;
            }
        }
        out.append(d)?;
    }
    Ok(out)
}

/// Bayesian lower bound of the success rate.
#[pyfunction]
#[pyo3(signature = (*, successes, failures, credibility, prior_alpha = 0.5, prior_beta = 0.5))]
fn reliability_lower_bound(
    successes: u64,
    failures: u64,
    credibility: f64,
    prior_alpha: f64,
    prior_beta: f64,
) -> PyResult<f64> {
    let prior = BetaPrior {
        alpha: prior_alpha,
        beta: prior_beta,
    };
    reliability::lower_bound(successes, failures, prior, credibility).ok_or_else(|| {
        PyValueError::new_err("credibility must be in (0, 1) and prior pseudo-counts positive")
    })
}

/// Hybrid exponential → power-law retention after `days_elapsed`.
#[pyfunction]
#[pyo3(signature = (days_elapsed, *, potentiated = false, time_scale = 1.0))]
fn hybrid_decay_factor(days_elapsed: f64, potentiated: bool, time_scale: f64) -> f64 {
    f64::from(hybrid_decay_factor_scaled(
        days_elapsed,
        potentiated,
        time_scale,
    ))
}

/// Strength after one co-activation (tier 0 working, 1 episodic, 2+ semantic).
#[pyfunction]
#[pyo3(signature = (strength, *, tier, boost_scale = 1.0))]
fn hebbian_strengthen(strength: f32, tier: u8, boost_scale: f32) -> f32 {
    hebbian::strengthen(strength, tier, boost_scale)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ENGINE", confidence::ENGINE)?;
    m.add("ENGINE_VERSION", confidence::ENGINE_VERSION)?;
    m.add("MODEL", confidence::MODEL)?;
    m.add("L3_TIME_SCALE_VS_L2", L3_TIME_SCALE_VS_L2)?;
    m.add_class::<ConfidenceScore>()?;
    m.add_function(wrap_pyfunction!(score_confidence, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_signals, m)?)?;
    m.add_function(wrap_pyfunction!(reliability_lower_bound, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_decay_factor, m)?)?;
    m.add_function(wrap_pyfunction!(hebbian_strengthen, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;

    use pyo3::prelude::*;
    use pyo3::types::PyDict;
    use pyo3::wrap_pymodule;

    /// Runs `code` with the module bound to `h` and `datetime` imported as
    /// `dt`; assertion failures in Python surface as test failures.
    fn run(code: &str) {
        Python::attach(|py| {
            let globals = PyDict::new(py);
            globals
                .set_item("h", wrap_pymodule!(super::_native)(py))
                .unwrap();
            let prelude = CString::new("import datetime as dt\nUTC = dt.timezone.utc\n").unwrap();
            py.run(&prelude, Some(&globals), None).unwrap();
            let code = CString::new(code).unwrap();
            if let Err(e) = py.run(&code, Some(&globals), None) {
                e.print(py);
                panic!("python assertion failed");
            }
        });
    }

    #[test]
    fn score_matches_the_rust_engine() {
        run(r#"
now = dt.datetime(2026, 12, 13, 12, tzinfo=UTC)
s = h.score_confidence(successes=120, failures=1, last_verified_success=now - dt.timedelta(days=10),
                       now=now, credibility=0.95, freshness_time_scale=h.L3_TIME_SCALE_VS_L2)
r = h.reliability_lower_bound(successes=120, failures=1, credibility=0.95)
f = h.hybrid_decay_factor(10.0, time_scale=h.L3_TIME_SCALE_VS_L2)
assert s.reliability == r, (s.reliability, r)
assert s.freshness == f, (s.freshness, f)
assert s.confidence == r * f
e = s.explain()
assert e["engine"] == h.ENGINE and e["engine_version"] == h.ENGINE_VERSION and e["model"] == h.MODEL
assert e["days_since_verified_success"] == 10.0 and e["prior_alpha"] == 0.5
assert e["computed_at"] == "2026-12-13T12:00:00+00:00", e["computed_at"]
# Any aware datetime is the same instant: +02:00 is two hours ahead of UTC.
cet = dt.timezone(dt.timedelta(hours=2))
s2 = h.score_confidence(successes=120, failures=1,
                        last_verified_success=dt.datetime(2026, 12, 3, 14, tzinfo=cet),
                        now=now, credibility=0.95, freshness_time_scale=h.L3_TIME_SCALE_VS_L2)
assert s2.explain()["days_since_verified_success"] == 10.0
"#);
    }

    #[test]
    fn never_verified_scores_zero() {
        run(r#"
now = dt.datetime.now(UTC)
s = h.score_confidence(successes=0, failures=4, last_verified_success=None, now=now,
                       credibility=0.95, freshness_time_scale=1.0)
assert s.confidence == 0.0 and s.freshness == 0.0
assert s.explain()["days_since_verified_success"] is None
"#);
    }

    #[test]
    fn signals_are_tagged_dicts() {
        run(r#"
now = dt.datetime.now(UTC)
strong = h.score_confidence(successes=200, failures=0, last_verified_success=now, now=now,
                            credibility=0.95, freshness_time_scale=1.0)
out = h.evaluate_signals(window_successes=20, window_failures=0, min_failures=3,
                         min_failure_rate=0.2, score=strong, promotion_threshold=0.98)
assert out == [{"signal": "promotion_candidate", "confidence": strong.confidence, "threshold": 0.98}], out
out = h.evaluate_signals(window_successes=5, window_failures=4, min_failures=3,
                         min_failure_rate=0.2, score=strong, promotion_threshold=0.98)
assert out[0]["signal"] == "contradiction_candidate" and out[0]["failures"] == 4, out
"#);
    }

    #[test]
    fn invalid_input_raises_value_error() {
        run(r#"
now = dt.datetime.now(UTC)
for kwargs in ({"credibility": 1.0, "freshness_time_scale": 1.0},
               {"credibility": 0.9, "freshness_time_scale": 0.0}):
    try:
        h.score_confidence(successes=1, failures=0, last_verified_success=now, now=now, **kwargs)
    except ValueError:
        pass
    else:
        raise AssertionError(kwargs)
s = h.score_confidence(successes=1, failures=0, last_verified_success=now, now=now,
                       credibility=0.9, freshness_time_scale=1.0)
try:
    h.evaluate_signals(window_successes=1, window_failures=1, min_failures=1,
                       min_failure_rate=1.5, score=s)
except ValueError:
    pass
else:
    raise AssertionError("rate")
try:
    h.score_confidence(successes=1, failures=0, last_verified_success=dt.datetime(2026, 1, 1),
                       now=now, credibility=0.9, freshness_time_scale=1.0)
except (TypeError, ValueError):
    pass
else:
    raise AssertionError("naive datetime accepted")
"#);
    }

    #[test]
    fn hebbian_matches_the_rust_rule() {
        run(r#"
# f32 in Rust, f64 in Python: compare within f32 precision.
assert abs(h.hebbian_strengthen(0.3, tier=1) - (0.3 + (0.1 + 0.15 * 0.8) * 0.7)) < 1e-6
assert h.hebbian_strengthen(0.99, tier=0, boost_scale=50.0) == 1.0
"#);
    }
}
