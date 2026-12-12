import json
from pathlib import Path
import unittest
import numpy as np
import torch
from scripts.run_wave97_context_boundaries import strata, group_difference
from src.models.cephalocaudal_and_car_gaze import mask_neighbors_by_type


class ContextGroups(unittest.TestCase):
    def test_approach_bins_and_type_filter(self):
        edges = torch.zeros((6,2,9))
        edges[:,:,0]=4
        edges[:,0,2]=torch.tensor([-2.,-1.,-.9,1.,-1.,-1.])
        gd=dict(edges=edges,nbr_mask=torch.ones(6,2),is_car=torch.zeros(6,2))
        gd['is_car'][:,0]=1
        gd['nbr_mask'][4,0]=0
        gd['nbr_mask'][5,:]=0
        s=strata(gd)
        for i,key in enumerate(['car_0_to_2','car_2_to_4','car_over_4_closing',
                                'car_no_observed_closing','people_only','none']):
            self.assertEqual(list(np.flatnonzero(s[key])),[i])
        p=mask_neighbors_by_type(gd,'ped_only')
        c=mask_neighbors_by_type(gd,'vehicle_only')
        torch.testing.assert_close(p['nbr_mask']+c['nbr_mask'],gd['nbr_mask'])
        self.assertFalse(p['edges'][:,0].any())
        self.assertFalse(c['edges'][:,1].any())

    def test_shared_clip_effect(self):
        d=np.zeros((5,4,2))
        d[:,:,0]=[-.08,-.04,-.02,.02]
        a=np.array([True,False,True,False])
        r=group_difference(d,a,~a,np.array(['a','a','b','b']))
        self.assertEqual(r['ci95_cm'],[-4.,-4.])
        with self.assertRaises(ValueError):
            group_difference(d,a,a,np.array(['a','a','b','b']))

    def test_real_data_partitions_and_no_neighbor_invariance(self):
        root=Path(__file__).resolve().parents[1]
        d=json.loads((root/'results/wave97_context_boundaries.json').read_text())
        g=d['groups']
        self.assertEqual(sum(g[k]['n'] for k in ('none','both','people_only','car_only')),1482)
        self.assertEqual(g['car_0_to_2']['n']+g['car_2_to_4']['n'],g['car_99']['n'])
        self.assertEqual(g['car_99_with_people']['n'],96)
        self.assertEqual(g['turn_55']['n']+g['emergence_without_turn']['n'],118)
        self.assertEqual(g['none']['models']['none'],g['none']['models']['all'])
        self.assertEqual(g['emergence_no_cars']['models']['ped_only'],g['emergence_no_cars']['models']['all'])
        def net(k):
            return g[k]['n']*g[k]['contrasts']['all_minus_none']['pooled_ade_cm']
        self.assertAlmostEqual(net('turn_55')+net('emergence_without_turn'),net('explicit_118'),delta=.015)
        self.assertAlmostEqual(100*net('turn_55')/net('explicit_118'),
                 d['pooled_diagnostics']['turn_share_of_emergence_net_reduction_pct'],delta=.005)
