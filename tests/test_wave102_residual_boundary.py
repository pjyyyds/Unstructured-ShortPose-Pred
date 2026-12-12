import numpy as np

from scripts.run_wave102_residual_boundary import (
    bins, error_classes, fixed_rules, motion_features, within_clip_difference,
)


def test_strict_improvement_and_worsening_thresholds():
    value = np.array([-.011, -.01, 0, .01, .011])
    groups = error_classes(value)
    np.testing.assert_array_equal(groups['improved'], [True, False, False, False, False])
    np.testing.assert_array_equal(groups['worsened'], [False, False, False, False, True])
    np.testing.assert_array_equal(groups['neutral'], [False, True, True, True, False])


def test_motion_reads_observed_intervals_and_rejects_stationary_heading():
    xy = np.array([
        [[0., 0.], [.1, 0.], [.2, 0.], [.2, .2], [.2, .4]],
        [[0., 0.], [0., 0.], [0., 0.], [.1, 0.], [.2, 0.]],
    ])
    f = motion_features(xy, np.full((2, 4), .1))
    np.testing.assert_allclose(f['speed_mps'], [2, 1])
    np.testing.assert_allclose(f['speed_change_mps2'], [5, 5])
    np.testing.assert_allclose(f['net_displacement_m'], [np.sqrt(.2), .2])
    np.testing.assert_allclose(f['turn_degrees'], [90, np.nan])


def test_bins_route_boundaries_and_leave_missing_for_a_separate_group():
    values = np.array([0., .25, .75, np.nan, np.inf])
    rows = dict(bins(values, [.25, .75]))
    np.testing.assert_array_equal(rows['[0.25,0.75)'], [False, True, False, False, False])
    np.testing.assert_array_equal(rows['[0.75,inf)'], [False, False, True, False, False])
    np.testing.assert_array_equal(np.stack(list(rows.values())).sum(0), [1, 1, 1, 0, 0])


def test_fixed_rules_use_each_seeds_own_proposed_change():
    features = dict(speed_mps=np.array([.1, 1]), joint_fraction=np.array([.5, .49]))
    size = np.array([[.30, .01], [.301, .009]])
    basis = np.ones_like(size, dtype=bool)
    rules = fixed_rules(features, size, basis)
    np.testing.assert_array_equal(rules['skip_large_change_above_0p30m'], [[True, True], [False, True]])
    np.testing.assert_array_equal(rules['skip_tiny_change_below_0p01m'], [[True, True], [True, False]])
    np.testing.assert_array_equal(rules['skip_slow_below_0p25mps'], [[False, True], [False, True]])
    np.testing.assert_array_equal(rules['skip_low_pose_below_0p5'], [[True, False], [True, False]])


def test_within_clip_contrast_only_uses_shared_clips():
    site = np.array(['a', 'a', 'a', 'a', 'b', 'b', 'b'])
    clip = np.array(['a/1', 'a/1', 'a/2', 'a/2', 'b/1', 'b/1', 'b/2'])
    first = np.array([True, False, True, False, True, False, True])
    delta = np.array([2., 1., 3., 0., 2., 3., 99.]) / 100
    result = within_clip_difference(delta, first, ~first, site, clip)
    assert result['shared_clips'] == 3
    assert result['n_a'] == result['n_b'] == 3
    assert result['sites']['a']['delta_cm'] == 2
    assert result['sites']['b']['delta_cm'] == -1
    assert result['delta_a_minus_delta_b_cm'] == .5
