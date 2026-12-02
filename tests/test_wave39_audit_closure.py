"""Unit tests for Wave 39 audit closure: strict LOVO, causal 5-frame stream, video sign-flip, & ID redaction."""
from __future__ import annotations

import json
import unittest

import numpy as np

from scripts.run_wave39_dashcam_strict_lovo_and_online import (
    collect_causal_5f_stream_specs,
    materialize_causal_5f_stream,
    strip_public_events,
)
from src.models.dashcam_unlabeled_stream_and_fisheye import (
    calibrate_causal_online_past5f_thresholds,
    calibrate_unlabeled_camera_stream_thresholds,
    exact_video_signflip_two_sided_p,
)


class TestWave39AuditClosure(unittest.TestCase):
    def test_strict_lovo_zero_heldout_video_leakage(self) -> None:
        rng = np.random.default_rng(20261202)
        z_src = rng.normal(0.0, 1.0, size=(120, 3))
        kin_src = rng.uniform(0.0, 0.8, size=(120, 5, 5))
        vis_src = np.ones(120, dtype=bool)
        thr_src = np.array([1.65, 1.70, 1.60])

        z_tgt = rng.normal(0.2, 1.1, size=(180, 3))
        kin_tgt = rng.uniform(0.0, 0.9, size=(180, 5, 5))
        vis_tgt = rng.uniform(size=180) > 0.1
        vids = np.array(["vid_A"] * 60 + ["vid_B"] * 60 + ["vid_C"] * 60)

        t_base = calibrate_unlabeled_camera_stream_thresholds(z_src, thr_src, kin_src, vis_src, z_tgt, kin_tgt, vis_tgt, vids)
        z_adv, kin_adv, vis_adv = z_tgt.copy(), kin_tgt.copy(), vis_tgt.copy()
        m_a = vids == "vid_A"
        z_adv[m_a] = 1e6
        kin_adv[m_a, :, 4] = np.linspace(0.0, 1e5, 5)  # The exact audit counterexample path!
        vis_adv[m_a] = True
        t_adv = calibrate_unlabeled_camera_stream_thresholds(z_src, thr_src, kin_src, vis_src, z_adv, kin_adv, vis_adv, vids)
        np.testing.assert_array_equal(t_base[m_a], t_adv[m_a])

    def test_causal_online_past5f_zero_future_or_cross_video_leakage(self) -> None:
        rng = np.random.default_rng(39)
        z_src, kin_src, vis_src = rng.normal(size=(80, 3)), rng.uniform(0.0, 0.6, size=(80, 5, 5)), np.ones(80, bool)
        thr_src = np.array([1.5, 1.5, 1.5])
        z_st, kin_st = rng.normal(0.3, 1.2, size=(100, 3)), rng.uniform(0.0, 0.7, size=(100, 5, 5))
        vis_st = np.ones(100, bool)
        vid_st = np.array(["v1"] * 60 + ["v2"] * 40)
        t0_st = np.concatenate([np.arange(60) * 30, np.arange(40) * 30])
        vid_ev, t0_ev = np.array(["v1", "v1"]), np.array([750, 900])

        on_base = calibrate_causal_online_past5f_thresholds(z_src, thr_src, kin_src, vis_src, z_st, kin_st, vis_st, vid_st, t0_st, vid_ev, t0_ev)
        z_mut, kin_mut = z_st.copy(), kin_st.copy()
        fut_or_oth = (vid_st != "v1") | (t0_st > 900)
        z_mut[fut_or_oth] = -99999.0
        kin_mut[fut_or_oth] = 99999.0
        on_mut = calibrate_causal_online_past5f_thresholds(z_src, thr_src, kin_src, vis_src, z_mut, kin_mut, vis_st, vid_st, t0_st, vid_ev, t0_ev)
        np.testing.assert_array_equal(on_base, on_mut)

    def test_causal_5f_stream_independent_of_future_boxes(self) -> None:
        boxes_full = {f: {"fcx": 500.0 + f, "cy": 400.0, "fby": 520.0, "w": 55.0, "h": 140.0, "occ": "none", "walk": 1, "cross": 0.0} for f in range(10, 42)}
        boxes_trunc = {f: b for f, b in boxes_full.items() if f <= 22}  # Short track < 48 & < 75 frames, truncated right at t0=22!
        sp_full = [s for s in collect_causal_5f_stream_specs([("v1", "test", "0:p1", "p1", boxes_full, {})], 12, {}) if s[6] <= 22]
        sp_trunc = collect_causal_5f_stream_specs([("v1", "test", "0:p1", "p1", boxes_trunc, {})], 12, {})
        self.assertEqual(len(sp_full), 1)
        self.assertEqual(len(sp_trunc), 1)
        d_full = materialize_causal_5f_stream(sp_full, {}, "u_test")
        d_trunc = materialize_causal_5f_stream(sp_trunc, {}, "u_test")
        np.testing.assert_allclose(d_full["kin"], d_trunc["kin"], atol=0.0, rtol=0.0)

    def test_video_signflip_and_public_id_redaction(self) -> None:
        vids = np.array(["v1"] * 5 + ["v2"] * 5 + ["v3"] * 5)
        hb = np.zeros(15, dtype=bool)
        ha = np.array([True] * 5 + [False] * 10)  # All 5 gains clustered in a single video v1!
        res = exact_video_signflip_two_sided_p(vids, hb, ha)
        self.assertEqual(res["n_nonzero_videos"], 1)
        self.assertAlmostEqual(float(res["video_signflip_two_sided_p"]), 1.0, places=9)
        clean = strip_public_events({"Cross": {"hits": 12, "events": [{"event_id": 1, "video_id": "video_0001", "ped_id": "1_2_3"}]}})
        dumped = json.dumps(clean)
        for forbidden in ("video_id", "ped_id", "video_0001", "1_2_3"):
            self.assertNotIn(forbidden, dumped)

    def test_all_audit_corrections_and_public_json_hygiene(self) -> None:
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        for p in sorted((root / "results").glob("*.json")):
            raw = p.read_text(encoding="utf-8")
            for k in ("ped_id", "video_id", "event_id"):
                self.assertNotIn(k, raw, f"Dataset ID field {k!r} leaked in public {p.name}")

        docs = [
            "paper/IEEE_TITS_ShortPose_Manuscript.md",
            "paper/ieee_tits_latex/main.tex",
            "paper/ShortPose_Unstructured_Pedestrian_Paper.md",
            "paper/thuthesis_latex/main.tex",
            "paper/PPT_20Slides_Defense_Evidence_Map.md",
            "reviews/PROJECT_REVIEW_SUMMARY.md",
        ]
        retracted = ("首次破", "首破", "首次压破", "首次突破 1.0", "breaks 1.00", "彻底消除广角鱼眼", "完全消除 `PIE` 广角鱼眼", "eliminates wide-angle fisheye", "严格按留一视频")
        for rel in docs:
            txt = (root / rel).read_text(encoding="utf-8")
            for bad in retracted:
                self.assertNotIn(bad, txt, f"Retracted overclaim {bad!r} still in {rel}")
            for req in ("0.9720", "0.2656", "bbox-H", "0.0062"):
                self.assertIn(req, txt, f"Required audit correction {req!r} missing in {rel}")


if __name__ == "__main__":
    unittest.main()
