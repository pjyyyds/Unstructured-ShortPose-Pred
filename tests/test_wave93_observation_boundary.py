import json
from pathlib import Path
import unittest

import numpy as np
import torch

from src.models.observation_boundary import (
    spatial_mask, masked_quality, visible_tracks, linear_controls, blend_by_count,
)
from scripts.run_wave93_native_lengths import short_inputs

ROOT = Path(__file__).resolve().parents[1]


class TestObservationBoundary(unittest.TestCase):
    def test_nested_missing_joints_and_confidence(self):
        box = torch.tensor([[[4.,5.,8.,10.]]])
        kp = torch.tensor([[[[1.,1.,.9],[4.,5.,.8],[7.,9.,.7]]]])
        q = torch.tensor([[1.,.8,.3,.7]])
        for axis in ('left','bottom'):
            last = kp
            for pct in range(0,101,10):
                cur = spatial_mask(kp,box,axis,pct/100)
                self.assertTrue((cur[...,2] <= last[...,2]).all())
                self.assertTrue((cur[cur[...,2]==0] == 0).all())
                quality = masked_quality(cur,box,q)
                torch.testing.assert_close(quality[:,2:],q[:,2:])
                self.assertAlmostEqual(quality[0,0].item(),(cur[...,2]>.2).float().mean().item())
                last = cur
            self.assertEqual(last.abs().sum().item(),0.)
        self.assertAlmostEqual(kp[...,2].sum().item(),2.4,places=5)

    def test_hidden_history_cannot_affect_any_visible_control(self):
        x = np.arange(20).reshape(2,5,2).astype(float)
        for n in range(1,5):
            alt = x.copy()
            alt[:,:-n] = -12345.
            a,p = visible_tracks(x,n)
            b,q = visible_tracks(alt,n)
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(p,q)
            for key,path in linear_controls(a).items():
                np.testing.assert_array_equal(path,linear_controls(b)[key])
        with self.assertRaises(ValueError):
            visible_tracks(x,0)

    def test_native_no_padding(self):
        raw = dict(history=torch.arange(10).view(1,5,2),obs_dt=torch.arange(4).view(1,4))
        for n in range(2,6):
            cut = short_inputs(raw,n)
            self.assertEqual(cut['history'].shape[1],n)
            self.assertEqual(cut['obs_dt'].shape[1],n-1)
            self.assertEqual(cut['history'][0,0,0].item(),10-2*n)
            self.assertEqual(cut['obs_dt'][0,0].item(),5-n)
        with self.assertRaises(ValueError):
            short_inputs(raw,1)

    def test_controls_on_a_line(self):
        v = np.array([[[1.2,-.15]]])
        h = np.arange(-4,1)[None,:,None]*v/10
        for n in range(2,6):
            paths = linear_controls(h[:,-n:])
            truth = np.arange(1,31)[None,:,None]*v/10
            for k in ('cv','ols','theil_sen'):
                np.testing.assert_allclose(paths[k],truth,atol=1e-12)
            self.assertTrue(np.isfinite(paths['kalman']).all())
        self.assertEqual(set(linear_controls(h[:,-1:])),{'hold'})

    def test_mixture_endpoints(self):
        x,y = np.zeros((5,1,30,2)),np.ones((1,30,2))
        np.testing.assert_allclose(blend_by_count(x,y,5),x)
        np.testing.assert_allclose(blend_by_count(x,y,2),np.ones_like(x))
        np.testing.assert_allclose(blend_by_count(x,y,1),y)

    def test_logged_matched_endpoints(self):
        a,b,c = [json.loads((ROOT/'results'/f'wave93_{name}.json').read_text())
                 for name in ('observation_boundary','native_lengths','recheck_wave38_cpu')]
        for axis in ('bottom','left'):
            row = a['spatial'][axis]['100']['explicit_118']
            self.assertEqual(row['active_windows'],0)
            self.assertEqual(row['with_pose']['ade_cm'],row['pose_off']['ade_cm'])
        for domain in ('pinns','vrut'):
            for name,x in b[domain]['5'].items():
                self.assertEqual(x['native'],a['temporal_'+domain]['5'][name]['motion'])
        self.assertEqual(c['explicit_118']['cv']['ade_cm'],a['temporal_pinns']['5']['explicit_118']['cv']['ade_cm'])
        self.assertEqual(sum(c['explicit_118']['n_by_site'].values()),118)
        self.assertEqual(b['vrut']['5']['all']['native']['n'],988)
