import unittest

import numpy as np
import torch

from scripts.run_wave17_ppt_ext_baselines_loso_5seed import rotate_local_to_world
from scripts.run_wave94_matched_history import (
    bootstrap_delta, displacement_errors, position_inputs, site_mean,
)
from src.models.observation_boundary import linear_controls


class MatchedHistoryTest(unittest.TestCase):
    def test_native_suffix_and_same_future(self):
        history = np.zeros((2, 20, 2))
        history[0, :, 0] = np.arange(-19, 1) * .1
        history[1, :, 1] = np.arange(-19, 1) * .2
        truth = history[:, -1:] + np.arange(1, 31)[None, :, None] * (
            history[:, -1:] - history[:, -2:-1]
        )
        for length in (2, 3, 5, 8, 10, 20):
            visible = history[:, -length:]
            gd, official, rot = position_inputs(visible, truth, torch.device("cpu"))
            assert official["ego"].shape == (2, length, 37, 4)
            assert official["nbr_tok"] is None
            assert torch.count_nonzero(official["ego"][:, :, 1:]) == 0
            assert not gd["valid_act"].any()
            np.testing.assert_array_equal(gd["history"], visible)
            np.testing.assert_array_equal(gd["truth"], truth)
            np.testing.assert_allclose(rotate_local_to_world(official["ego"][:, :, 0, :2], rot), visible,
                                       atol=1e-7)
            np.testing.assert_allclose(rotate_local_to_world(official["y_loc"], rot), truth, atol=1e-6)
            assert gd["fut_s"][0, -1] == 3.
            ctl = linear_controls(visible)
            np.testing.assert_allclose(ctl["cv"], truth, atol=1e-13)
            np.testing.assert_allclose(ctl["ols"], truth, atol=1e-13)


    def test_errors_and_site_equal_clip_bootstrap(self):
        future = np.zeros((3, 30, 2))
        prediction = future.copy()
        prediction[:, :, 0] = np.array([1., 1., 3.])[:, None]
        errors = displacement_errors(prediction, future)
        sites = np.array(["a", "a", "b"])
        clips = np.array(["clip1", "clip2", "clip3"])
        np.testing.assert_array_equal(site_mean(errors, sites), [2., 2.])
        ci = bootstrap_delta(errors, sites, clips, draws=100)
        np.testing.assert_array_equal(ci["site_equal_ade_fde_ci95_m"], [[2., 2.], [2., 2.]])
        np.testing.assert_allclose(ci["pooled_ade_fde_ci95_m"], np.full((2, 2), 5. / 3.))
