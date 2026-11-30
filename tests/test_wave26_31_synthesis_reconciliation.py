"""Strict cross-file SHA-256 provenance and numerical reconciliation tests for Waves 26-31."""
from __future__ import annotations

import json
from pathlib import Path
import re
import unittest


class TestWave26To31SynthesisReconciliation(unittest.TestCase):
    def test_all_11_wave26_31_archives_have_sha256_provenance_and_fig23(self) -> None:
        root = Path(__file__).resolve().parents[1]
        res = root / "results"
        archives = (
            "wave26_pinns_jrdb_ekr6_emergence_5seed_verified.json",
            "wave26_jaad_full17_reappear_and_conformal_fpr_5seed_verified.json",
            "wave27_pinns_pj_iakf_emergence_5seed_verified.json",
            "wave27_jaad_cusum_and_ray_traj_5seed_verified.json",
            "wave28_pinns_tm_rkr6_and_conformal_5seed_verified.json",
            "wave28_jaad_scale_ray_neural_5seed_verified.json",
            "wave29_pinns_pcr6_emergence_5seed_verified.json",
            "wave29_hardware_latency_and_jrdb_conformal_5seed_verified.json",
            "wave30_multidur_and_imptc_pcr6_5seed_verified.json",
            "wave30_jta228_and_eth_ucy_pcr6_5seed_verified.json",
            "wave31_pinns_cpa_tube_pcr6_5seed_verified.json",
            "wave32_jaad_passivity_aid_and_dut_5seed_verified.json",
            "wave33_pinns_aid_vccpa_diag_conformal_5seed_verified.json",
            "wave34_pinns_aid_scpa_5seed_verified.json",
            "wave35_pinns_deocc_usable_scpa_5seed_verified.json",
            "wave35_jaad_auto_occ_and_fpr_5seed_verified.json",
        )
        for fn in archives:
            doc = json.loads((res / fn).read_text(encoding="utf-8"))
            prov = doc.get("provenance") or doc.get("verification")
            self.assertIsNotNone(prov, f"Missing provenance in {fn}")
            for hk in ("inner_zip_sha256", "summary_json_sha256", "summary_sha256", "inner_summary_sha256", "outer_zip_sha256"):
                if hk in prov:
                    self.assertEqual(len(prov[hk]), 64, f"Invalid {hk} in {fn}")

        fig23 = root / "docs" / "figures" / "fig23_wave26_31_ray_cpa_and_deocclusion.png"
        self.assertTrue(fig23.is_file())
        self.assertGreater(fig23.stat().st_size, 300_000)

    def test_exact_wave26_34_metrics_and_candid_ci_across_all_documents(self) -> None:
        root = Path(__file__).resolve().parents[1]
        res = root / "results"
        w26a = json.loads((res / "wave26_pinns_jrdb_ekr6_emergence_5seed_verified.json").read_text())
        w26b = json.loads((res / "wave26_jaad_full17_reappear_and_conformal_fpr_5seed_verified.json").read_text())
        w27b = json.loads((res / "wave27_jaad_cusum_and_ray_traj_5seed_verified.json").read_text())
        w28a = json.loads((res / "wave28_pinns_tm_rkr6_and_conformal_5seed_verified.json").read_text())["pinns_4site_loso"]
        w28b = json.loads((res / "wave28_jaad_scale_ray_neural_5seed_verified.json").read_text())["jaad2_scale_ray_neural_5seed"]
        w29a = json.loads((res / "wave29_pinns_pcr6_emergence_5seed_verified.json").read_text())["pinns_4site_loso"]
        w30b = json.loads((res / "wave30_jta228_and_eth_ucy_pcr6_5seed_verified.json").read_text())
        w32b = json.loads((res / "wave32_jaad_passivity_aid_and_dut_5seed_verified.json").read_text())
        w34 = json.loads((res / "wave34_pinns_aid_scpa_5seed_verified.json").read_text())["pinns_4site_loso"]
        w35a = json.loads((res / "wave35_pinns_deocc_usable_scpa_5seed_verified.json").read_text())["pinns_4site_loso"]
        w35b = json.loads((res / "wave35_jaad_auto_occ_and_fpr_5seed_verified.json").read_text())

        req_tokens = (
            f"{w29a['strata']['all_1482']['models_group_equal']['PCR6_Full_Slot0']['ade1_full_m']:.4f}",
            f"{w28a['strata']['first_short_323']['models_group_equal']['TMR6_Full_OOFRegime']['ade1_full_m']:.4f}",
            f"{w29a['strata']['core_explicit_short_phys_lt0p5m']['models_pooled_window_weighted']['PCR6_Full_Slot0']['ade1_full_m']:.4f}",
            f"{w34['strata']['explicit_phys_emergence_118']['models_group_equal']['AID_SCPA_Full_OOFRegime']['ade1_full_m']:.4f}",
            f"{w35a['strata']['explicit_phys_emergence_118']['models_group_equal']['UD_SCPA_Full_OOFRegime']['ade1_full_m']:.4f}",
            f"{w35a['strata']['all_1482']['models_group_equal']['UD_SCPA_Usable50_Slot0']['ade1_full_m']:.4f}",
            f"{w34['strata']['all_1482']['models_group_equal']['AID_SCPA_Full_Slot0']['ade1_full_m']:.4f}",
            f"{w34['strata']['core_wave24_short_phys_86']['models_group_equal']['AID_SCPA_Full_OOFRegime']['ade1_full_m']:.4f}",
            f"{w34['strata']['core_explicit_short_phys_lt0p5m']['models_group_equal']['Last2_CV']['ade1_full_m']:.4f}",
            f"{w34['strata']['core_explicit_short_phys_lt0p5m']['models_group_equal']['AID_SCPA_Full_Slot0']['ade1_full_m']:.4f}",
            f"{w34['strata']['core_explicit_short_phys_lt0p5m']['models_group_equal']['AID_SCPA_Full_OOFRegime']['ade1_full_m']:.4f}",
            f"{w34['strata']['core_explicit_short_phys_lt0p5m']['models_pooled_window_weighted']['AID_SCPA_Full_Slot0']['ade1_full_m']:.4f}",
            f"{w35a['strata']['core_explicit_short_phys_lt0p5m']['models_pooled_window_weighted']['UD_SCPA_Full_Slot0']['ade1_full_m']:.4f}",
            f"{w35a['strata']['core_explicit_short_phys_lt0p5m']['models_group_equal']['UD_SCPA_Full_Slot0']['ade1_full_m']:.4f}",
            f"{w32b['dut_3066_zeroshot_aid_vccpa_5seed']['strata']['lowdisp_lt0p5m']['PCR6_M2b_Radial_ZeroShot']['ade_m']:.4f}",
            f"{w26a['jrdb_9loc_lolo']['strata']['all_5836']['models_group_equal']['EKR6_M2b_nopose_conflict']['ade1_full_m']:.4f}",
            f"{w26a['jrdb_9loc_lolo']['strata']['true_deocc_lowdisp_lt0p5m']['models_pooled_window_weighted']['EKR6_M2b_nopose_conflict']['ade1_full_m']:.4f}",
            f"{w28b['test_strata']['all_locked_test_953']['models']['J28_AutoPose17_ScaleRay_Veh']['ade_2s']:.4f}",
            f"{w28b['test_strata']['strict_5frame_deoccluded_168']['models']['J28_AutoPose17_ScaleRay_Veh']['ade_2s']:.4f}",
            f"{w30b['eth_ucy_5scene_lodo']['strata']['all_5scenes']['models']['PCR6_M2b_Conflict_ZeroPose']['ade_5scene_m']:.4f}",
            f"{w30b['jta228_native_emergence']['strata']['official_locked_test_all']['models']['PCR6_NoRayGain']['ade_m']:.4f}",
            f"{w26b['jaad2_conformal_np_fpr_stability_audit']['models']['Lead_AutoPose_rtmpose17']['Start']['conformal_np_test_fpr']*100:.2f}%",
            f"{w26b['jaad2_conformal_np_fpr_stability_audit']['models']['Lead_AutoPose_rtmpose17']['Stop']['conformal_np_test_fpr']*100:.2f}%",
            f"{w35b['sprt_visibility_gates_comparison']['train_fitted_camera_only_occ_gate']['conformal_np_protocols']['val_only_legacy_speed_z']['Lead_AutoPose_OccAware24']['Start']['conformal_np_test_fpr']*100:.2f}%",
            f"{w35b['sprt_visibility_gates_comparison']['train_fitted_camera_only_occ_gate']['conformal_np_protocols']['val_only_legacy_speed_z']['Lead_AutoPose_OccAware24']['Stop']['conformal_np_test_fpr']*100:.2f}%",
            f"{w35b['sprt_visibility_gates_comparison']['train_fitted_camera_only_occ_gate']['conformal_np_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Start']['conformal_np_test_fpr']*100:.2f}%",
            f"{w35b['sprt_visibility_gates_comparison']['train_fitted_camera_only_occ_gate']['conformal_np_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Stop']['conformal_np_test_fpr']*100:.2f}%",
            f"{w35b['sprt_visibility_gates_comparison']['train_fitted_camera_only_occ_gate']['conformal_np_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Cross']['conformal_np_test_fpr']*100:.2f}%",
            f"{w35b['conformal_np_fpr_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Start']['conformal_np_test_fpr']*100:.2f}%",
            f"{w35b['conformal_np_fpr_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Stop']['conformal_np_test_fpr']*100:.2f}%",
            f"{w35b['conformal_np_fpr_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Cross']['conformal_np_test_fpr']*100:.2f}%",
            f"{w27b['strict_t0_visible_gated_intra5f_sprt']['event_audit']['strict_recovered_summary_by_class']['Stop']['mcnemar_iso_unrestricted']['autopose_vs_kin']['exact_two_sided_p']:.5f}",
            "5/12",
            "6/12",
            "8/12",
            "3/10",
            "4/10",
            "6/10",
            "6/29",
            "4/29",
            "0.25",
            "0.50",
            "0.92",
            "0.76",
            "0.62",
            "+2.14",
            "9.83",
            "fig23_wave26_31_ray_cpa_and_deocclusion.png",
        )
        for rel in (
            "paper/ShortPose_Unstructured_Pedestrian_Paper.md",
            "paper/IEEE_TITS_ShortPose_Manuscript.md",
            "paper/ieee_tits_latex/main.tex",
            "paper/thuthesis_latex/main.tex",
            "reviews/PROJECT_REVIEW_SUMMARY.md",
        ):
            txt = (root / rel).read_text(encoding="utf-8")
            self.assertNotIn("0.3536", txt, f"Misstated core_74 4-site CV 0.3536 found in {rel}")
            self.assertIsNone(
                re.search(r"(?<![0-9])(?:6|4|1)/30\b", txt),
                f"Misstated Cross denominator /30 found in {rel}",
            )
            for tok in req_tokens:
                tok_tex = tok.replace("%", "\\%") if rel.endswith(".tex") else tok
                self.assertIn(tok_tex, txt, f"Missing {tok_tex!r} in {rel}")

        ev_map = (root / "paper/PPT_20Slides_Defense_Evidence_Map.md").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"(?<![0-9])(?:6|4|1)/30\b", ev_map))
        for tok in ("3/10", "6/10", "6/29", "4/29", "0.5369", "0.3725", "9.05%", "7.19%"):
            self.assertIn(tok, ev_map)


if __name__ == "__main__":
    unittest.main()
