import json
import unittest
import torch
from scripts.run_wave103_mirror_readout import DirectReadout, ROOT, O2_TRANSFORMS
from src.models.rimm_ah_scpa import O2RIMMAdaptiveHorizonSCPA6SlotNet


class TestMirrorReadout(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(103)
        self.base=O2RIMMAdaptiveHorizonSCPA6SlotNet()
        self.direct=DirectReadout()
        with torch.no_grad():
            for layer in [self.base.slot0_dx,self.base.slot0_dy]:
                layer.weight.normal_(std=.1)
        self.direct.load_state_dict(self.base.state_dict(), strict=True)
        self.h=torch.tensor([[[0.,0.],[.1,.02],[.21,.04],[.33,.09],[.46,.16]]],dtype=torch.float64)

    def test_only_slot0_changes_for_fixed_weights(self):
        baseline,unconstrained=self.base(self.h),self.direct(self.h)
        for field in ['logits','act_logits','valid','gate_upper','gate_lower']:
            torch.testing.assert_close(baseline[field],unconstrained[field])
        torch.testing.assert_close(baseline['paths'][:,1:],unconstrained['paths'][:,1:])
        self.assertGreater(float((baseline['paths'][:,0]-unconstrained['paths'][:,0]).abs().max().detach()),.0001)
        unconstrained['paths'][:,0].sum().backward()
        self.assertGreater(float(self.direct.motion.weight_ih_l0.grad.abs().sum()),0.)
        self.assertFalse(self.direct.slot0_dx._forward_pre_hooks)

    @torch.inference_mode()
    def test_same_rotation_and_different_reflection(self):
        for label,q in O2_TRANSFORMS.items():
            q=torch.from_numpy(q)
            for net in (self.base,self.direct):
                p=net(self.h)['paths'][:,0]
                inv=net(self.h@q.T)['paths'][:,0]@q
                err=float((inv-p).abs().max())
                if net is self.base or torch.det(q)>0:
                    self.assertLess(err,1e-5,label)
                else:
                    self.assertGreater(err,1e-4,label)

    def test_result_reconciliation(self):
        report=json.loads((ROOT/'results/wave103_mirror_readout.json').read_text())
        prev=json.loads((ROOT/'results/wave100_inference_switches.json').read_text())
        self.assertEqual(report['seeds'],prev['seeds'])
        self.assertEqual(report['parameters_per_arm'],sum(p.numel() for p in self.base.parameters()))
        for k,r in report['groups'].items():
            a,b=r['models']['mirror_readout'],r['models']['direct_readout']
            if k in prev['groups']:
                self.assertEqual(a,prev['groups'][k]['models']['full'])
            self.assertAlmostEqual(a['ade_cm']-b['ade_cm'],r['mirror_minus_direct']['ade_cm'],delta=.0002)
