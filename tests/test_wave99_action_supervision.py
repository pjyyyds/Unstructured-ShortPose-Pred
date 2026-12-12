import json
import unittest
import numpy as np
import torch
from scripts.run_wave99_action_supervision import ROOT, average_precision, without_action_labels, direction_known_turns

class ActionChecks(unittest.TestCase):
    def test_remove_labels_only(self):
        x=dict(y_act=torch.ones((3,5),dtype=torch.bool), valid_act=torch.ones((3,5),dtype=torch.bool),
               history=torch.arange(30),truth=torch.arange(180))
        y=without_action_labels(x)
        for k in ('y_act','valid_act'):
            self.assertTrue(x[k].all())
            self.assertFalse(y[k].any())
        for k in ('history','truth'):
            self.assertIs(x[k],y[k])

    def test_tied_scores(self):
        self.assertEqual(average_precision([1,0],[.5,.5]),.5)
        self.assertEqual(average_precision([0,1],[0,1]),1.)
        self.assertIsNone(average_precision([0,0],[1,0]))

    def test_direction_excludes_non_turns(self):
        scores=np.zeros((1,4,5))
        scores[0,0,2]=1.
        scores[0,1,3]=1.
        d=direction_known_turns(np.array([1,0,0,0],bool),np.array([0,1,0,0],bool),scores,np.ones(4,bool))
        self.assertEqual((d['n'],d['accuracy']),(2,1.))

    def test_same_original_and_contrasts(self):
        report=json.loads((ROOT/'results/wave99_action_supervision.json').read_text())
        before=json.loads((ROOT/'results/wave97_context_boundaries.json').read_text())
        self.assertEqual(report['max_inference_change_m'],0.)
        self.assertEqual(report['seeds'],before['seeds'])
        for k,g in report['groups'].items():
            if k in before['groups']:
                self.assertEqual(g['models']['full'],before['groups'][k]['models']['all'])
            d=g['contrasts']
            for metric in ['ade_cm','fde_cm']:
                self.assertAlmostEqual(d['full_minus_no_labels'][metric],
                    d['full_minus_slots_only'][metric]+d['slots_only_minus_no_labels'][metric],delta=.0002)
        diag=report['action_diagnostics']
        self.assertEqual(diag['known_turn_direction']['all_1482']['full']['n'],diag['turn_detection']['all_1482']['positive'])
        self.assertEqual(diag['turn_detection']['explicit_118']['positive'],report['groups']['turn_55']['n'])
