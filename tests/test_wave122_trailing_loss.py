"""Causality and clock checks for rolling the prediction back to last contact."""
import unittest
import numpy as np
import torch
from scripts.run_wave122_trailing_loss import align, predict_controls, prefix_graph, geometry, scores


class TrailingLossTests(unittest.TestCase):
    def test_clock_native_part_and_tail(self):
        x=np.arange(1.,31.)[None,:,None]
        path=np.concatenate((x,x**2),axis=2)
        for lost in range(4):
            forecast=align(path,lost)
            np.testing.assert_array_equal(forecast[:,:30-lost],path[:,lost:])
            np.testing.assert_array_equal(forecast[:,:27],path[:,lost:lost+27])
            np.testing.assert_array_equal(forecast[0,-1],np.array([30+lost,900+59*lost]))
            target=forecast.copy()
            target[:,27:,0]+=1.
            np.testing.assert_allclose(scores(forecast,target),[[0,0,10,100]])

    def test_constant_velocity_and_return_policy(self):
        path=np.arange(35,dtype=float)[None,:,None]*np.array([[[.1,.2]]])
        for t in range(2,6):
            h=path[:,:t]-path[:,t-1:t]
            y=path[:,5:]-path[:,t-1:t]
            arms=predict_controls(h,np.array(["test"]),{"test":(None,1.)})
            for arr in arms.values():
                np.testing.assert_allclose(arr,y,atol=1e-10)
        for arr in predict_controls(path[:,:1]+4.,np.array(["test"]),{}).values():
            np.testing.assert_array_equal(arr,np.full((1,30,2),4.))
        self.assertEqual(predict_controls(path[:,:0],np.array(["test"]),{}),{})

    def test_graph_visible_prefix_only(self):
        target=("Person",6)
        snapshots=[{target:np.array([r,0.]),("Car",4):np.array([r+4.,0.])} for r in range(5)]
        for t in range(2,5):
            base=prefix_graph(snapshots,6,t)
            alt=prefix_graph(snapshots[:t]+[{}]*(5-t),6,t)
            for x,y in zip(base,alt):
                np.testing.assert_array_equal(x,y)
            edges,cars,valid=base
            self.assertEqual(edges[0,0],4.)
            self.assertEqual(cars.sum(),1.)
            self.assertEqual(valid.sum(),1.)
            np.testing.assert_array_equal(edges[0,7:],[1.,1.])

    def test_hidden_pose_box_coordinates_do_not_leak(self):
        rng=np.random.default_rng(122)
        xy=rng.normal(size=(2,5,2))
        kp=rng.normal(size=(2,5,17,3)).astype(np.float32)
        kp[...,2]=.9
        bb=np.tile(np.array([10.,10.,15.,40.],np.float32),(2,5,1))
        heights=np.array([600,720])
        h=np.tile(np.eye(3),(2,1,1))
        y=np.zeros(2)
        for t in range(2,5):
            base=geometry(xy,kp,bb,heights,h,y,t)
            x1,k1,b1=xy.copy(),kp.copy(),bb.copy()
            for a in x1,k1,b1:
                a[:,t:]=np.nan
            changed=geometry(x1,k1,b1,heights,h,y,t)
            for before,after in zip(base,changed):
                torch.testing.assert_close(before,after,atol=0,rtol=0)
            gd,_,jac=base
            self.assertNotIn("truth",gd)
            self.assertEqual(jac.shape[1],t)
            np.testing.assert_array_equal(gd["history"].numpy(),xy[:,:t]-xy[:,t-1:t])

if __name__=="__main__":
    unittest.main()
