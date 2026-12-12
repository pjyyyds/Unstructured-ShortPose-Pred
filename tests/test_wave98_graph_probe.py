import unittest

import numpy as np

from scripts.run_o2_hetero_graph_pinns_and_dut import _pinns_window_edges
from scripts.run_wave98_graph_probe import edge_blocks, probe


EGO = ("Person", 1)
PED = ("Person", 2)
CAR = ("Car", 2)


def observed():
    return [{EGO: np.array([i * .1, 0.0]), PED: np.array([1., 1. + i * .1]),
             CAR: np.array([1.9 + i * .2, 1.])} for i in range(5)]


def blocks(snaps, basis=np.eye(2)):
    return edge_blocks(snaps, EGO, basis, *_pinns_window_edges(snaps, EGO[1]))


class GraphProbeTests(unittest.TestCase):
    def test_time_order_changes_temporal_only(self):
        snaps = observed()
        changed = [snaps[1], snaps[0], *snaps[2:]]
        before, connected = blocks(snaps)
        after, connected_after = blocks(changed)
        assert connected and connected_after
        for index in (0, 2):
            for x, y in zip(before[index], after[index]):
                np.testing.assert_array_equal(x, y)
        assert any(not np.array_equal(x, y) for x, y in zip(before[1], after[1]))


    def test_future_and_absent_pairs_do_not_enter_features(self):
        snaps = observed()
        with self.assertRaisesRegex(ValueError, "five observed frames"):
            blocks([*snaps, snaps[-1]])
        single = [{key: val for key, val in snap.items() if key != CAR} for snap in snaps]
        features, connected = blocks(single)
        assert not connected
        for col in features[2]:
            assert not col.any()


    def test_edge_summaries_preserve_reflection_parity(self):
        snaps = observed()
        reflect = np.array([1., -1.])
        flipped = [{key: loc * reflect for key, loc in snap.items()} for snap in snaps]
        before, _ = blocks(snaps)
        after, _ = blocks(flipped)
        for (scalar, along, lateral), (scalar2, along2, lateral2) in zip(before, after):
            np.testing.assert_allclose(scalar, scalar2)
            np.testing.assert_allclose(along, along2)
            np.testing.assert_allclose(lateral, -lateral2)


    def test_ridge_cannot_use_test_responses_and_lateral_has_no_intercept(self):
        data = np.array([[1.], [2.], [2.], [0.]])
        source = np.array([0, 1])
        held = np.array([2, 3])
        weights = np.array([.5, .5])
        response = np.column_stack((data[:, 0], 2 * data[:, 0]))
        original = probe(data, response, source, held, weights, odd=True)
        response[held] = 1000.
        np.testing.assert_allclose(original, probe(data, response, source, held, weights, odd=True))
        assert not original[1].any()
