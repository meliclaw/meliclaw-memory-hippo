use hippo_cognitive::reliability::{
    beta_quantile, ln_gamma, lower_bound, regularized_incomplete_beta, BetaPrior,
};

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn ln_gamma_matches_factorials() {
    let mut factorial = 1.0_f64;
    for n in 1..20u32 {
        factorial *= f64::from(n);
        assert!(
            close(ln_gamma(f64::from(n) + 1.0), factorial.ln(), 1e-10),
            "n={n}"
        );
    }
    assert!(close(
        ln_gamma(0.5),
        std::f64::consts::PI.sqrt().ln(),
        1e-12
    ));
}

#[test]
fn incomplete_beta_matches_closed_forms() {
    for &x in &[0.01, 0.1, 0.3, 0.5, 0.77, 0.99] {
        // I_x(a, 1) = x^a and I_x(1, b) = 1 - (1 - x)^b.
        assert!(close(
            regularized_incomplete_beta(x, 3.0, 1.0),
            x.powi(3),
            1e-12
        ));
        assert!(close(
            regularized_incomplete_beta(x, 1.0, 4.0),
            1.0 - (1.0 - x).powi(4),
            1e-12
        ));
        // I_x(1/2, 1/2) = (2/π)·asin(√x) (arcsine distribution).
        let arcsine = 2.0 / std::f64::consts::PI * x.sqrt().asin();
        assert!(
            close(regularized_incomplete_beta(x, 0.5, 0.5), arcsine, 1e-10),
            "x={x}"
        );
    }
    assert_eq!(regularized_incomplete_beta(0.0, 2.0, 3.0), 0.0);
    assert_eq!(regularized_incomplete_beta(1.0, 2.0, 3.0), 1.0);
}

#[test]
fn quantile_inverts_the_cdf() {
    for &p in &[0.001, 0.05, 0.5, 0.95, 0.999] {
        assert!(close(beta_quantile(p, 4.0, 1.0), p.powf(0.25), 1e-12));
        for &(a, b) in &[(0.5, 0.5), (10.5, 0.5), (3.5, 7.5), (150.5, 2.5)] {
            let x = beta_quantile(p, a, b);
            assert!(
                close(regularized_incomplete_beta(x, a, b), p, 1e-9),
                "p={p} a={a} b={b}"
            );
        }
    }
}

#[test]
fn lower_bound_is_conservative_and_monotone() {
    let jeffreys = BetaPrior::JEFFREYS;
    let ten = lower_bound(10, 0, jeffreys, 0.95).unwrap();
    assert!(close(ten, 0.8292, 5e-4), "{ten}");
    // Below the posterior mean, more successes raise it, failures lower it,
    // higher credibility makes it stricter.
    assert!(ten < 10.5 / 11.0);
    assert!(lower_bound(11, 0, jeffreys, 0.95).unwrap() > ten);
    assert!(lower_bound(10, 1, jeffreys, 0.95).unwrap() < ten);
    assert!(lower_bound(10, 0, jeffreys, 0.99).unwrap() < ten);
    // Unbroken successes needed for the clinical and finance thresholds.
    let needed = |threshold: f64| {
        (1..)
            .find(|&n| lower_bound(n, 0, jeffreys, 0.95).unwrap() >= threshold)
            .unwrap()
    };
    assert_eq!(needed(0.95), 38);
    assert_eq!(needed(0.98), 95);
}

#[test]
fn invalid_inputs_are_rejected() {
    assert_eq!(
        lower_bound(
            1,
            1,
            BetaPrior {
                alpha: 0.0,
                beta: 1.0
            },
            0.9
        ),
        None
    );
    assert_eq!(
        lower_bound(
            1,
            1,
            BetaPrior {
                alpha: f64::NAN,
                beta: 1.0
            },
            0.9
        ),
        None
    );
    assert_eq!(lower_bound(1, 1, BetaPrior::JEFFREYS, 1.0), None);
    assert_eq!(lower_bound(1, 1, BetaPrior::JEFFREYS, 0.0), None);
}
