use hippo_cognitive::constants::{LTP_LEARNING_RATE, TIER_CO_ACCESS_BOOST};
use hippo_cognitive::hebbian::{strengthen, tier_co_access_boost};

#[test]
fn boost_shrinks_with_consolidation() {
    assert_eq!(tier_co_access_boost(0), TIER_CO_ACCESS_BOOST);
    assert_eq!(tier_co_access_boost(1), TIER_CO_ACCESS_BOOST * 0.8);
    assert_eq!(tier_co_access_boost(2), TIER_CO_ACCESS_BOOST * 0.5);
    assert_eq!(tier_co_access_boost(9), TIER_CO_ACCESS_BOOST * 0.5);
}

#[test]
fn strengthen_is_the_saturating_rule() {
    let expected = 0.3 + (LTP_LEARNING_RATE + TIER_CO_ACCESS_BOOST * 0.8) * 0.7;
    assert_eq!(strengthen(0.3, 1, 1.0), expected);
    assert_eq!(strengthen(0.99, 0, 50.0), 1.0);
    assert_eq!(strengthen(0.4, 0, 0.0), 0.4);
    let mut s = 0.1;
    for _ in 0..200 {
        let next = strengthen(s, 2, 1.0);
        assert!(next >= s && next <= 1.0);
        s = next;
    }
    assert!(s > 0.99);
}
