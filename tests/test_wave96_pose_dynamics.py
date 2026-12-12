import numpy as np
import torch

from scripts.run_wave96_pose_dynamics import fit_residual, freeze, no_pose_axis, static_dynamic


def test_freeze_and_dynamic_exclude_unpaired_geometry():
    x = np.array([[[[1., 2.]], [[9., 10.]], [[3., 5.]]]])
    valid = np.array([[[True], [False], [True]]])
    visibility, static, dynamic = static_dynamic(x, valid)
    np.testing.assert_array_equal(visibility, [[1., 0., 1.]])
    np.testing.assert_array_equal(static, [[3., 5.]])
    np.testing.assert_array_equal(dynamic, [[-2., -3., 0., 0.]])
    repeated = freeze(torch.from_numpy(x)).numpy()
    np.testing.assert_array_equal(static_dynamic(repeated, valid)[2], np.zeros_like(dynamic))


def test_residual_fit_uses_held_covariates_only():
    x = np.arange(6, dtype=float).reshape(-1, 1)
    y = np.arange(12, dtype=float).reshape(6, 2)
    train, test = np.arange(4), np.arange(4, 6)
    before = fit_residual(x, train, test, y)
    y[test] = 1234.
    np.testing.assert_array_equal(fit_residual(x, train, test, y), before)


def test_pose_axis_is_ignored_even_for_zero_displacement():
    h = torch.tensor([[[0., 0.], [0., 0.]], [[0., 0.], [.2, .1]]], dtype=torch.float64)
    pose = torch.ones((2, 2, 2, 2), dtype=h.dtype)
    expected = no_pose_axis(h)
    actual = no_pose_axis(h, pose, True)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)
    assert actual[2].tolist() == [False, True]


def test_cohort_comparison_preserves_sites_and_delta_sign():
    from scripts.run_wave96_pose_dynamics import COHORTS, report_cohorts

    labels = np.array(["a", "a", "b"])
    units = np.array(["a1", "a2", "b1"])
    mask = np.ones(len(labels), dtype=bool)
    b = {"grp": labels, "unit": units, "masks": {name: mask for name in COHORTS}}
    gd = {"history": torch.tensor([[[0., 0.], [1., 0.]]] * len(labels))}
    observed = np.array([[[.01, .02], [.01, .02], [.05, .06]]])
    pred = {"first": observed, "second": np.zeros_like(observed)}
    results = report_cohorts(b, gd, pred, [("first", "second")])
    contrast = results["all_1482"]["paired"]["first__minus__second"]
    assert contrast["ade_cm"] == 3
    assert contrast["pooled_cm"] == 2.3333
    assert contrast["by_site"]["b"]["clip_n"] == 1
