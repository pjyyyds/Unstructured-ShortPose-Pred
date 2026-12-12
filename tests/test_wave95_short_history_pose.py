"""Checks for matched trajectory/pose inputs and the two nested comparisons."""
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from scripts.run_wave95_short_history_pose import contrast, short_inputs, build_hip_aligned_pinns_pose_tensors
from tests.test_wave90_skeleton_vs_trajectory_isolation import _synthetic_pinns_batch

ROOT = Path(__file__).resolve().parents[1]

class TestShortPose(unittest.TestCase):
    def test_pose_and_position_cut_at_same_frame(self):
        hist, kp, boxes, h, y = _synthetic_pinns_batch(6)
        for n in (2,3,4,5):
            def features(x,k,b):
                gd = short_inputs(dict(history=x,obs_dt=torch.full((6,4),.1)), n)
                pack = build_hip_aligned_pinns_pose_tensors(gd["history"],k[:,-n:],b[:,-n:],h,y)
                self.assertEqual(pack["pose_vec_world"].shape[1],n)
                return gd,pack
            gd,pack = features(hist,kp,boxes)
            h2,k2,b2=hist.clone(),kp.clone(),boxes.clone()
            h2[:,:-n]=90
            k2[:,:-n]=0
            b2[:,:-n]=100
            gd2,pack2 = features(h2,k2,b2)
            torch.testing.assert_close(gd,gd2)
            torch.testing.assert_close(pack,pack2)

    def test_weights_and_contrast_sign(self):
        diff = np.zeros((5,4,2))
        diff[:,0,0] = .01
        diff[:,1:,0] = -.02
        row = contrast(diff, np.ones(4,bool),np.array([0,1,1,1]),np.arange(4))
        self.assertAlmostEqual(row["ade_cm"],-.5)
        self.assertAlmostEqual(row["pooled_cm"],-1.25)
        self.assertEqual(row["seed_site_equal_delta_cm"],[-.5]*5)

    def test_paired_endpoints(self):
        d=json.loads((ROOT/'results/wave95_short_history_pose.json').read_text())
        self.assertEqual(set(d['lengths']),set('2345'))
        self.assertEqual(len(d['seeds']),5)
        for n,groups in d['lengths'].items():
            for name,r in groups.items():
                for k,ref in [('joint_minus_motion','motion'),('joint_minus_off','joint_pose_off')]:
                    self.assertLess(abs(r['joint']['ade_cm']-r[ref]['ade_cm']-r[k]['ade_cm']),.0002)
                if n!='5':
                    a=d['interactions'][f'pose_delta_{n}f_minus_5f'][name]['ade_cm']
                    z=d['lengths']['5'][name]['joint_minus_motion']['ade_cm']
                    self.assertLess(abs(a-r['joint_minus_motion']['ade_cm']+z),.0002)

    def test_direction_threshold_and_pose_backup(self):
        from scripts.run_wave95_short_history_pose import disable_pose_basis, local_frenet_with_pose
        x = torch.tensor([[[0.,0.],[.049,0.]],[[0.,0.],[.050,0.]]],dtype=torch.float64)
        pose = torch.zeros(2,2,2,2,dtype=torch.float64)
        pose[:,:,0,1] = 1
        _,axes,valid = local_frenet_with_pose(x,pose,True)
        _,blocked,available = disable_pose_basis(x,pose,True)
        self.assertEqual(available.tolist(),[False,True])
        self.assertEqual(valid.tolist(),[True,True])
        torch.testing.assert_close(axes[1],blocked[1])
        self.assertEqual(float(axes[0,1,0]),1.)

    def test_site_sums_recover_reported_averages(self):
        report=json.loads((ROOT/'results/wave95_short_history_pose.json').read_text())
        for t,groups in report['lengths'].items():
            for r in groups.values():
                sites=list(r['by_site'].values())
                self.assertEqual(sum(x['n'] for x in sites),r["joint"]["n"])
                self.assertEqual(sum(x['no_motion_axis'] for x in sites),r['motion_axis_unavailable_n'])
                self.assertAlmostEqual(np.mean([x['joint_minus_motion_cm'] for x in sites]),
                                      r['joint_minus_motion']['ade_cm'],delta=.0002)
                if not r['motion_axis_unavailable_n']:
                    self.assertEqual(r['joint_no_pose_axis']['ade_cm'],r['joint']['ade_cm'])
