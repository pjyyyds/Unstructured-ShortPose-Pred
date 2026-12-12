import unittest
import numpy as np
from scripts.run_wave114_supported_boundaries import jackknife, cluster_test, holm, controlled, metrics, ttc
import torch


class PairedChecks(unittest.TestCase):
    def test_truth_scored_after_prediction(self):
        hist = np.zeros((2,5,2))
        hist[0,-1,0] = 0.5
        paths = controlled(hist,1.5,1.)
        self.assertAlmostEqual(paths[0,-1,0],5.)
        self.assertAlmostEqual(paths[0,0,0],.65)
        self.assertTrue((paths[1] == 0.).all())
        self.assertEqual(metrics(paths,paths).shape,(2,3,2))
        np.testing.assert_allclose(metrics(paths,paths),0.)

    def test_deletion_preserves_contributing_sites(self):
        diff = np.array([2.,4.,8.,1.,1.,1.])
        s,u = np.array(list("AABAAB")),np.array(list("abcdef"))
        a = np.arange(6)<3
        r = jackknife(diff,s,u,a,~a)
        self.assertAlmostEqual(r["difference_cm"],4.5)
        self.assertEqual(r["lost_support"],2)
        self.assertEqual(r["omit_condition"]["n"],4)
        self.assertEqual(r["omit_site"]["rng_cm"],[2.,7.])
        self.assertAlmostEqual(cluster_test(diff,s,u,a,~a)["delta_cm"],4.5)
        self.assertAlmostEqual(cluster_test(-diff,s,u,a,~a)["delta_cm"],-4.5)

    def test_clusters_not_windows(self):
        s = np.array(["A"]*10)
        u = np.array(list("aaaaabbbbb"))
        d = np.ones(10)
        a = d>0
        self.assertEqual(cluster_test(d,s,u,a)["sign_p"],.5)
        self.assertEqual(cluster_test(d*0,s,u,a)["sign_p"],1.)
        r = {i:{"sign_p":p} for i,p in enumerate([.04,.01,.012])}
        holm(r)
        np.testing.assert_allclose([v["holm_in_this_family"] for v in r.values()],[.04,.03,.03])

    def test_only_approaching_visible_cars(self):
        e = torch.zeros((4,1,9))
        e[:,:,0] = 4.
        e[:,:,2] = -2.
        e[1,0,2] = 1.
        gd = dict(edges=e,nbr_mask=torch.tensor([[1],[1],[1],[0]]),
                  is_car=torch.tensor([[1],[1],[0],[1]]))
        np.testing.assert_array_equal(ttc(gd), [2.,np.inf,np.inf,np.inf])
