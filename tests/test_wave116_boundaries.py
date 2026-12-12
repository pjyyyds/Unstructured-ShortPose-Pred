"""Synthetic and artifact invariance tests, no training data required."""
import unittest
import numpy as np
from scripts.wave116_report import KEYS, comparisons, sample, label, load_errors
from scripts.run_wave116_full_factorial import short_edges
from scripts.run_wave92_unseen_intersection_blind_emergence_20seed import observed_kitti_graph
from scripts.run_wave120_factorial_occlusion import summarize, CASES


class TestFactorial(unittest.TestCase):
    def test_measured_car_velocity_only_from_seen_frames(self):
        ego=("Person",2)
        car=("Car",3)
        frames=[{ego:np.array([.1*i,0.])} for i in range(5)]
        frames[0][car]=np.ones(2)
        frames[-1][car]=np.ones(2)*2
        edge,_,_=short_edges(frames[-2:],2)
        self.assertEqual(edge[0,6],0.)
        self.assertAlmostEqual(edge[0,7],.5)
        edge,_,_=short_edges(frames,2)
        self.assertEqual(edge[0,6],1.)
        self.assertAlmostEqual(edge[0,7],.4)

    def test_kitti_future_motion_invariant(self):
        snaps={i:{("Person",1):np.array([3.,0.])} for i in range(10)}
        poses=np.tile(np.eye(4),(10,1,1))
        frames=list(range(5))
        a=observed_kitti_graph(snaps,poses,frames,1)
        poses[5:,:2,3]=np.arange(5)[:,None]*5000
        b=observed_kitti_graph(snaps,poses,frames,1)
        for x,y in zip(a,b): np.testing.assert_array_equal(x,y)
        self.assertEqual(a[2].sum(),0)
        poses[:5,0,3]=np.arange(5)*.2
        c=observed_kitti_graph(snaps,poses,frames,1)
        self.assertEqual(c[2].sum(),1)
        self.assertTrue(all(len(s)==1 for s in snaps.values()))

    def test_factorial_contrasts_sign_and_cell_weights(self):
        self.assertEqual(len(KEYS),32)
        self.assertEqual(len(set(map(label,KEYS))),32)
        pairs=comparisons(KEYS)
        self.assertEqual(len(pairs),72)
        for a,b,n in pairs:
            self.assertEqual(np.abs(np.subtract(KEYS[a],KEYS[b])).sum(),1)
        g=np.array(list("AABBBB"))
        u=np.array(list("abcdef"))
        v=np.zeros((5,6,32,3,2))
        v[:,2:]=10.
        v+=np.arange(32)[None,None,:,None,None]
        ctrl=np.ones((6,3,2))*7.
        row=sample(v,ctrl,g,u,pairs,KEYS,True)
        self.assertEqual(row["models"][0]["d"],-2.)
        self.assertEqual(row["models"][0]["seed_wins"],5)
        self.assertEqual(row["models"][0]["site_wins"],1)
        for i,(a,b,k) in enumerate(pairs):
            self.assertAlmostEqual(row["changes"][i]["d"],a-b)
            self.assertIsNone(row["changes"][i]["point95"])

    def test_singleton_is_not_an_independent_interval(self):
        x=np.zeros((5,1,32,3,2))
        row=sample(x,np.ones((1,3,2)),np.array(["a"]),np.array(["u"]),comparisons(KEYS),KEYS)
        self.assertIsNone(row["models"][0]["family95"])
        self.assertIsNone(row["models"][0]["omit_one"])
        self.assertEqual(sample(x[:,:0],None,[],[],None,None)["n"],0)

    def test_mask_retention_counts_per_window(self):
        n=len(CASES)
        x=np.full((3,8,n,2),50.)
        x[1,:,:,:]=60.
        x[0,:,1:,0]=51.
        x[1,:,1:,0]=18.
        x[2,:,1:,0]=90.
        row=summarize(x,np.ones((3,n)),np.zeros((3,8,n),bool),np.array(["a"]*3),
                      np.array(list("xyz")),np.ones(3),2)["models"][0]
        self.assertEqual(row["n_good"],2)
        self.assertEqual(row["kept"][-1],0)
        self.assertEqual(row["better5"][-1],1)
        self.assertEqual(row["became_good"][-1],1)
        self.assertEqual(row["worse20"][-1],1)
