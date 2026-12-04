"""Automated verification that both Chinese and IEEE English manuscripts match SHA-256 verified JSONs."""
from __future__ import annotations

import json
from pathlib import Path
import re
import unittest


class TestManuscriptJsonConsistency(unittest.TestCase):
    def test_both_manuscripts_match_verified_jsons_and_links(self) -> None:
        root = Path(__file__).resolve().parents[1]
        res = root / "results"
        zh = (root / "paper/ShortPose_Unstructured_Pedestrian_Paper.md").read_text(encoding="utf-8")
        en = (root / "paper/IEEE_TITS_ShortPose_Manuscript.md").read_text(encoding="utf-8")
        ppt_map = (root / "paper/PPT_20Slides_Defense_Evidence_Map.md").read_text(encoding="utf-8")

        for fn, txt, rel in (
            ("zh", zh, "paper/ShortPose_Unstructured_Pedestrian_Paper.md"),
            ("en", en, "paper/IEEE_TITS_ShortPose_Manuscript.md"),
            ("ppt_map", ppt_map, "paper/PPT_20Slides_Defense_Evidence_Map.md"),
        ):
            p = root / rel
            links = re.findall(r"\]\((?!https?://|#|file://)([^)]+)\)", txt)
            missing = [lk for lk in links if not (p.parent / lk.split("#")[0]).exists()]
            self.assertEqual(missing, [], f"Broken links in {fn}: {missing}")
            self.assertNotIn("0.26%", txt, f"Retracted mis-centered polyline rate found in {fn}")

        anch_raw = json.loads((res / "pinns_short_disp_hardq_anchor_corrected_v2_5seed_verified.json").read_text())
        anch = anch_raw.get("report", anch_raw)
        m0a_all = anch["strata"]["all_1482"]["models"]["M0_anchor"]["site_equal"]
        cv_323 = anch["strata"]["first_short_323"]["models"]["CV"]["site_equal"]
        for txt in (zh, en):
            self.assertIn(f"{m0a_all['ade1_m']:.4f} / {m0a_all['fde1_m']:.4f}", txt)
            self.assertIn(f"{cv_323['ade1_m']:.4f} / {cv_323['fde1_m']:.4f}", txt)

        m03_raw = json.loads((res / "ppt_mainline_o2_m0_m3_corrected_v3_5seed_verified.json").read_text())
        m03 = m03_raw.get("report", m03_raw)
        c_ws = m03["fixed_predictor_split_conformal"]["within_site_clip_split_fixed_3site_predictor"]
        c_12 = m03["fixed_predictor_split_conformal"]["cross_site_12pair_fixed_2site_predictor_no_retrain"]
        for txt in (zh, en):
            self.assertIn(f"{c_ws['90']['u6_cov'] * 100:.2f}%", txt)
            self.assertIn(f"{c_ws['95']['u6_cov'] * 100:.2f}%", txt)
            self.assertIn(f"{c_12['90']['u6_cov'] * 100:.2f}%", txt)
            self.assertIn(f"{c_12['95']['u6_cov'] * 100:.2f}%", txt)

        w17_1 = json.loads((res / "wave17_rc1_2x2_factorial_and_lowdisp_regime_5seed_verified.json").read_text())
        rg_g = w17_1["pinns_lowdisp_regime_loso"]["first_short_323"]["models"]["Regime_M1_ground"]["site_equal"]
        w17_3 = json.loads((res / "wave17_rc3_clean_chain_and_jrdb_conformal_5seed_verified.json").read_text())
        jc_ws = w17_3["jrdb_fixed_predictor_split_conformal"]["within_scene_temporal_split_9loc_lolo"]["M2b"]
        jc_72 = w17_3["jrdb_fixed_predictor_split_conformal"]["cross_location_72pair_fixed_7loc_predictor_no_retrain"]
        s5 = json.loads((res / "wave17_slide5_pose_noise_and_gate_response_5seed_verified.json").read_text())
        rho_p = abs(s5["pinns_4site_loso_1482"]["gate_response_audit"]["VarQTrain"]["natural_strata_M1"]["spearman_gate_vs_q1_valid_joint_ratio"])
        rho_j = abs(s5["jrdb_9location_lolo_5836"]["gate_response_audit"]["VarQTrain"]["natural_strata_M1"]["spearman_gate_vs_q1_valid_joint_ratio"])
        for txt in (zh, en):
            self.assertIn(f"{rg_g['ade1_m']:.4f} / {rg_g['fde1_m']:.4f}", txt)
            self.assertIn(f"{jc_ws['90']['cov_u6'] * 100:.2f}%", txt)
            self.assertIn(f"{jc_ws['95']['cov_u6'] * 100:.2f}%", txt)
            self.assertIn(f"{jc_72['90']['cov_u6'] * 100:.2f}%", txt)
            self.assertIn(f"{jc_72['95']['cov_u6'] * 100:.2f}%", txt)
            self.assertIn(f"{rho_p:.4f}", txt)
            self.assertIn(f"{rho_j:.4f}", txt)

        w18_cg = json.loads((res / "wave18_conflict_gated_interaction_5seed_verified.json").read_text())
        cg_p = w18_cg["pinns_4site_loso_1482"]["strata"]["all"]["models"]["M2b_ttc_conflict_gate"]["group_equal"]
        w18_ac = json.loads((res / "wave18_action_calibration_and_rerank_5seed_verified.json").read_text())
        ece_p = w18_ac["pinns_4site_loso_1482"]["action_metrics_platt_inner_opt_thr"]["group_equal"]["mean_ece"]
        f1_p = w18_ac["pinns_4site_loso_1482"]["action_metrics_platt_inner_opt_thr"]["group_equal"]["macro_f1"]
        for txt in (zh, en):
            self.assertIn(f"{cg_p['ade1_m']:.4f} / {cg_p['fde1_m']:.4f}", txt)
            self.assertIn(f"{ece_p:.4f}", txt)
            self.assertIn(f"{f1_p:.4f}", txt)

        ext = json.loads((res / "wave17_ppt_ext_baselines_loso_5seed_verified.json").read_text())
        pm = ext["pinns_4site_loso_1482"]["strata"]["all_1482"]
        jm = ext["jrdb_9location_lolo_5836"]["strata"]["all_10scenes"]
        t4 = json.loads((res / "wave18_t4_latency_and_monotonic_gate_5seed_verified.json").read_text())
        b12 = t4["hardware_profile"]["batch_sizes"]["B12"]
        rho_mp = t4["pinns_monotonic_gate_1482"]["gate_audit"]["M1_mono_q"]["spearman_gate_vs_q1_valid_joint_ratio"]
        rho_mj = t4["jrdb_monotonic_gate_5836"]["gate_audit"]["M1_mono_q"]["spearman_gate_vs_q1_valid_joint_ratio"]
        mono_p = t4["pinns_monotonic_gate_1482"]["test_conditions"]["Test_Natural"]["M1_mono_q"]
        for txt in (zh, en):
            for k in ("Ext1_MCENET", "Ext1_MCENET_Frenet", "Ext2_HST", "Ext2_HST_Frenet", "Ext3_SocialTransmotion", "Ext3_SocialTransmotion_Frenet"):
                self.assertIn(f"{pm[k]['group_equal']['ade1_m']:.4f} / {pm[k]['group_equal']['fde1_m']:.4f}", txt)
                self.assertIn(f"{jm[k]['group_equal']['ade1_m']:.4f} / {jm[k]['group_equal']['fde1_m']:.4f}", txt)
            self.assertIn(f"+{rho_mp:.4f}", txt)
            self.assertIn(f"+{rho_mj:.4f}", txt)
            self.assertIn(f"{mono_p['group_equal_ade1_m']:.4f} / {mono_p['group_equal_fde1_m']:.4f}", txt)
            self.assertIn(f"{b12['O2_M2b_conflict_gate']['p50_ms']:.3f} / {b12['O2_M2b_conflict_gate']['p95_ms']:.3f}", txt)
            self.assertIn("fig19_wave18_conflict_rerank_ext_and_t4_pareto.png", txt)

        w19_ext = json.loads((res / "wave19_dut_imptc_conflict_and_conformal_5seed_verified.json").read_text())
        dut_cg = w19_ext["dut_3066_zero_shot"]["strata"]["all"]["models"]["M2b_ttc_conflict_gate"]["group_equal"]
        dut_cf = w19_ext["dut_3066_zero_shot"]["zero_retrain_split_conformal"]["cross_group_ordered_pairs_no_retrain"]["M2b_ttc_conflict_gate"]
        imp_cg = w19_ext["imptc_564_zero_shot"]["strata"]["all"]["models"]["M2b_ttc_conflict_gate"]["group_equal"]
        imp_cf = w19_ext["imptc_564_zero_shot"]["zero_retrain_split_conformal"]["cross_group_ordered_pairs_no_retrain"]["M2b_ttc_conflict_gate"]
        w19_uni = json.loads((res / "wave19_unified_clean_m0_to_m3_5seed_verified.json").read_text())
        uni_p = w19_uni["pinns_4site_loso_1482"]["strata"]["all_1482"]["models"]["U_M2b_mono_conflict"]["group_equal"]
        uni_j = w19_uni["jrdb_9location_lolo_5836"]["strata"]["all_10scenes"]["models"]["U_M3_mono_conflict_rerank"]["group_equal"]
        for txt in (zh, en):
            self.assertIn(f"{uni_p['ade1_m']:.4f} / {uni_p['fde1_m']:.4f}", txt)
            self.assertIn(f"{uni_j['ade1_m']:.4f} / {uni_j['fde1_m']:.4f}", txt)
            self.assertIn(f"{dut_cg['ade1_m']:.4f} / {dut_cg['fde1_m']:.4f}", txt)
            self.assertIn(f"{imp_cg['ade1_m']:.4f} / {imp_cg['fde1_m']:.4f}", txt)
            self.assertIn(f"{dut_cf['90']['cov_u6'] * 100:.2f}% / {dut_cf['95']['cov_u6'] * 100:.2f}%", txt)
            self.assertIn(f"{imp_cf['90']['cov_u6'] * 100:.2f}% / {imp_cf['95']['cov_u6'] * 100:.2f}%", txt)

        w19_b = json.loads((res / "wave19_usable_pose_boundary_audit_5seed_verified.json").read_text())
        b0_m1a = w19_b["pinns_4site_loso_1482"]["strata"]["B0_tiny_lt50px"]["paired_top1_ci"]["M1a_minus_M0"]["mean"]["ade_m"] * 100
        w19_ac = json.loads((res / "wave19_adaptive_conformal_12_and_72pair_5seed_verified.json").read_text())
        jc_hyb = w19_ac["jrdb_72pair_adaptive_conformal"]["cross_group_ordered_pairs_fixed_predictor_no_retrain"]
        w20_d = json.loads((res / "wave20_decoupled_m2b_m3_synergy_5seed_verified.json").read_text())
        dec_p = w20_d["pinns_4site_loso_1482"]["strata"]["all_1482"]["models"]["U_M3_decoupled_platt_rerank"]
        dec_ap = w20_d["pinns_4site_loso_1482"]["decoupled_action_platt_inner_opt_thr"]["group_equal"]["macro_ap"]
        w20_m = json.loads((res / "wave20_true20f_mono_3x3_matrix_5seed_verified.json").read_text())
        r20 = w20_m["durations"]["T20"]["gate_audit"]["M1_mono_q"]["spearman_gate_vs_q1"]
        for txt in (zh, en):
            self.assertIn(f"+{b0_m1a:.2f}", txt)
            self.assertIn(f"{dec_p['group_equal_ade1_m']:.4f} / {dec_p['group_equal_fde1_m']:.4f}", txt)
            self.assertIn(f"{dec_ap:.4f}", txt)
            self.assertIn(f"+{r20:.4f}", txt)
            self.assertIn(f"{jc_hyb['90']['M3_speed_spread_scaled']['u6_cov'] * 100:.2f}% / {jc_hyb['95']['M3_speed_spread_scaled']['u6_cov'] * 100:.2f}%", txt)
            self.assertIn("fig20_wave19_20_unified_dut_boundary_and_adaptive_conformal.png", txt)

        w21_p = json.loads((res / "wave21_pinns_true_emergence_and_6slot_diag_5seed_verified.json").read_text())
        s6p = w21_p["pinns_4site_loso"]["strata"]["all_1482"]["models"]["S6_Full_pose_nbr"]
        c_323_st = w21_p["blind_emergence_census"]["first_short_323"]["clip_start_frame0_artifact"]
        w21_b = json.loads((res / "wave21_polyline_crop_fix_and_dual_boundary_5seed_verified.json").read_text())
        kap = w21_b["map_and_rater_diagnostics"]["dual_rater_cohen_kappa"]
        w21_j = json.loads((res / "wave21_jrdb_and_jta_emergence_maneuvers_5seed_verified.json").read_text())
        s6j = w21_j["jrdb_9location_lolo"]["strata"]["all_5836"]["models"]["S6_M2b_nopose_nbr"]
        w23_p = json.loads((res / "wave23_pinns_video_audit_and_6slot_ranker_5seed_verified.json").read_text())
        cm_p = w23_p["pinns_4site_loso"]["strata"]["all_1482"]["models"]["S6_Full_CondMedoid"]
        w23_j = json.loads((res / "wave23_jaad_autopose_and_isofpr_leadtime_5seed_verified.json").read_text())
        j_auto = w23_j["jaad2_trajectory_autopose_vs_human_5seed"]["test_strata"]["strict_5frame_deoccluded_168"]["models"]["J_AutoPose_veh"]
        com_st = w23_j["jaad2_sliding_isofpr_leadtime_5seed"]["iso_test_fpr"]["fpr_0p050"]["locked_test_all_events"]["apple_to_apple_pairs"]["autopose_vs_kin_only"]["Start"]["common_hit_lead_diff_ms_mean"]
        w22_jr = json.loads((res / "wave22_jrdb_delayed_apa_upgrade_5seed_verified.json").read_text())
        self.assertTrue(w22_jr["verification"]["dual_sha256_verified"])

        for txt in (zh, en):
            self.assertIn(f"{s6p['ade1_full_m']:.4f} / {s6p['fde1_full_m']:.4f}", txt)
            self.assertIn(f"{cm_p['ade1_full_m']:.4f} / {cm_p['fde1_full_m']:.4f}", txt)
            self.assertIn(f"{c_323_st}", txt)
            self.assertIn(f"{kap:.4f}", txt)
            self.assertIn(f"{s6j['ade1_full_m']:.4f} / {s6j['fde1_full_m']:.4f}", txt)
            self.assertIn(f"{j_auto['ade_2p0s_bbox_h']:.4f} / {j_auto['fde_2p0s_bbox_h']:.4f}", txt)
            self.assertIn(f"+{com_st:.1f} ms", txt)
            self.assertIn("fig21_wave21_true_emergence_6slot_and_7dataset_precursors.png", txt)
            self.assertIn("fig22_wave22_apa_leadtime_and_delayed_onset.png", txt)

    def test_wave40_41_post_audit_candor_and_json_alignment(self) -> None:
        root = Path(__file__).resolve().parents[1]
        res = root / "results"
        zh = (root / "paper/ShortPose_Unstructured_Pedestrian_Paper.md").read_text(encoding="utf-8")
        en = (root / "paper/IEEE_TITS_ShortPose_Manuscript.md").read_text(encoding="utf-8")
        ieee_tex = (root / "paper/ieee_tits_latex/main.tex").read_text(encoding="utf-8")
        thu_tex = (root / "paper/thuthesis_latex/main.tex").read_text(encoding="utf-8")
        ppt_map = (root / "paper/PPT_20Slides_Defense_Evidence_Map.md").read_text(encoding="utf-8")
        rev = (root / "reviews/PROJECT_REVIEW_SUMMARY.md").read_text(encoding="utf-8")

        w40 = json.loads((res / "wave40_single_version_master_and_cv_selector_5seed_verified.json").read_text())
        w41 = json.loads((res / "wave41_eb_consensus_and_dual_cv_5seed_verified.json").read_text())
        ns = json.loads((res / "wave40_new_site_preonset_screening_verified.json").read_text())

        audit = ns["jrdb_eye_level_3d_pose_new_sites"]["location_overlap_and_proxy_audit"]
        self.assertEqual(audit["strict_20_proxy_enrollment_breakdown"]["from_overlapping_train_locations"], 16)
        self.assertEqual(audit["strict_20_proxy_enrollment_breakdown"]["from_distinct_location_gates_ai_lab"], 4)
        self.assertFalse(audit["strict_20_proxy_enrollment_breakdown"]["human_verified_physical_occlusion"])

        p40 = w40["pinns_4site_loso_single_version_and_selector"]["strata"]
        self.assertEqual(p40["true_car_ttc_le4s"]["n_windows"], 99)
        self.assertEqual(p40["composite_neighbor_closing_ge0p08"]["n_windows"], 644)
        pose_pen_mm = p40["explicit_phys_emergence_118"]["paired_ci"]["primary_top1_minus_sameweight_poseoff"]["group_equal"]["mean"]["ade_m"] * 1000.0
        self.assertAlmostEqual(pose_pen_mm, 2.321, places=2)

        j41 = w41["jrdb_untouched_blind_eb_shrinkage"]["strata"]
        w_st = j41["blind_true_standing_gt_lt0p25m"]["mean_eb_dualcv_neural_weight"]
        w_76 = j41["blind_deocc_lowdisp_lt0p5m"]["mean_eb_dualcv_neural_weight"]
        w_47 = j41["blind_turn_active_maneuvers"]["mean_eb_dualcv_neural_weight"]
        self.assertAlmostEqual(w_st, 0.5278, places=3)

        for label, doc in (("zh", zh), ("en", en), ("ieee_tex", ieee_tex), ("thu_tex", thu_tex), ("ppt_map", ppt_map), ("rev", rev)):
            for banned in ("three brand-new", "3 new JRDB sites", "3 blind new JRDB", "三个全新地点", "3 新地点", "3 新景"):
                self.assertNotIn(banned, doc, f"Banned overclaim {banned!r} found in {label}")
            self.assertIsNone(re.search(r"(?<!并非)全线改善", doc), f"Positive overclaim 全线改善 found in {label}")
            for req in ("2.32", "0.5605", "3.54", f"{w_st:.3f}", f"{w_76:.3f}", f"{w_47:.3f}", "70.8"):
                self.assertIn(req, doc, f"Missing post-audit metric {req!r} in {label}")

    def test_wave42_json_and_candor_consistency(self) -> None:
        root = Path(__file__).resolve().parents[1]
        res = root / "results"
        zh = (root / "paper/ShortPose_Unstructured_Pedestrian_Paper.md").read_text(encoding="utf-8")
        en = (root / "paper/IEEE_TITS_ShortPose_Manuscript.md").read_text(encoding="utf-8")
        ieee_tex = (root / "paper/ieee_tits_latex/main.tex").read_text(encoding="utf-8")
        thu_tex = (root / "paper/thuthesis_latex/main.tex").read_text(encoding="utf-8")
        ppt_map = (root / "paper/PPT_20Slides_Defense_Evidence_Map.md").read_text(encoding="utf-8")
        rev = (root / "reviews/PROJECT_REVIEW_SUMMARY.md").read_text(encoding="utf-8")

        w42_t = json.loads((res / "wave42_tnt_bodyparts_and_kooij_5seed_verified.json").read_text())
        w42_s = json.loads((res / "wave42_start_bodyparts_and_multianchor_verified.json").read_text())

        c74_or = w42_t["pinns_4site_loso"]["core_explicit_short_phys_lt0p5m"]["tnt_oracle_diagnostic_uses_future_gt_only"]
        self.assertTrue(c74_or["oracle_uses_future_gt"])
        self.assertFalse(w42_s["scientific_candor_disclosure"]["automated_ankle_proxy_measures_foot_liftoff"])
        self.assertFalse(w42_s["scientific_candor_disclosure"]["independent_human_annotations_collected"])
        self.assertFalse(w42_s["pinns_37_hard_cases_audit_and_two_track_kit"]["independent_human_blind_ratings_collected"])
        self.assertFalse(w42_s["pinns_37_hard_cases_audit_and_two_track_kit"]["independent_human_full_video_anchors_collected"])
        self.assertTrue((root / "data/annotations/wave42_37cases_track_a_blind_5frame_template.csv").is_file())
        self.assertTrue((root / "data/annotations/wave42_37cases_track_b_full_video_anchors_template.csv").is_file())

        or_74_ade = c74_or["heldout_site_equal"]["oracle_out_plus_adapted6"]["ade1_full_m"]
        up_192 = w42_s["pinns_192_natural_low_speed_4site_lolo"]["all_192"]["arms_at_5pct_source_fpr"]["Motion_Plus_UpperHeadShoulderTrunk"]["pre_onset_start_recall"]["num"]
        lag_ms = w42_s["jrdb_heldout_anatomical_start_and_3d_multianchor"]["source_train10_oof_multi_anchor_summary"]["Motion_Only"]["median_lag_speed_minus_step_ms"]
        k_veh = w42_t["pinns_4site_loso"]["true_car_ttc_le4s"]["models"]["Kooij_2_MotionPlusVehicle_Slot0"]["site_equal"]["ade1_full_m"]
        self.assertEqual(up_192, 6)
        self.assertAlmostEqual(lag_ms, 2333.3, places=1)

        for label, doc in (("zh", zh), ("en", en), ("ieee_tex", ieee_tex), ("thu_tex", thu_tex), ("ppt_map", ppt_map), ("rev", rev)):
            doc_norm = doc.replace("{,}", ",")
            for req in (f"{or_74_ade:.4f}", "6/91", f"{lag_ms:,.1f}", f"{k_veh:.4f}"):
                self.assertIn(req, doc_norm, f"Missing Wave 42 metric {req!r} in {label}")

    def test_wave43_audit_closure_and_json_consistency(self) -> None:
        root = Path(__file__).resolve().parents[1]
        res = root / "results"
        zh = (root / "paper/ShortPose_Unstructured_Pedestrian_Paper.md").read_text(encoding="utf-8")
        en = (root / "paper/IEEE_TITS_ShortPose_Manuscript.md").read_text(encoding="utf-8")
        ieee_tex = (root / "paper/ieee_tits_latex/main.tex").read_text(encoding="utf-8")
        thu_tex = (root / "paper/thuthesis_latex/main.tex").read_text(encoding="utf-8")
        ppt_map = (root / "paper/PPT_20Slides_Defense_Evidence_Map.md").read_text(encoding="utf-8")
        rev = (root / "reviews/PROJECT_REVIEW_SUMMARY.md").read_text(encoding="utf-8")

        w42_t = json.loads((res / "wave42_tnt_bodyparts_and_kooij_5seed_verified.json").read_text())
        w43 = json.loads((res / "wave43_parity_scorer_vehsplit_and_proxy_audit_verified.json").read_text())
        self.assertFalse(w43["audit_disclosures"]["independent_human_annotations_collected"])

        c74_up_mm = w42_t["pinns_4site_loso"]["core_explicit_short_phys_lt0p5m"]["paired_ci95"]["sameweight_upper_minus_poseoff_top1"]["group_equal"]["mean"]["ade_m"] * 1000.0
        t55_p7 = w43["pinns_4site_loso_parity_and_neighbor_split"]["explicit_phys_emergence_turn_only"]["models"]["TNT_Parity7_Anchored_PoseLR_Argmax1"]["site_equal"]["ade1_full_m"]
        c74_p7 = w43["pinns_4site_loso_parity_and_neighbor_split"]["core_explicit_short_phys_lt0p5m"]["models"]["TNT_Parity7_Anchored_PoseLR_Argmax1"]["site_equal"]["ade1_full_m"]
        jr47_p7 = w43["jrdb_heldout_3recordings_parity_scorer"]["turn_windows"]["models"]["TNT_Parity7_Anchored_PoseLR_Argmax1"]["scene_equal"]["ade1_full_m"]
        veh_only = w43["pinns_4site_loso_parity_and_neighbor_split"]["true_car_ttc_le4s"]["models"]["Kooij_2b_MotionPlusVehicleOnly_Slot0"]["site_equal"]["ade1_full_m"]
        zjit = w43["pinns_192_controlled_lower_jitter_test"]["arms_at_5pct_source_fpr"]["Motion_Plus_FullPose_ZeroLowerTemporalJitter"]["pre_onset_start_recall"]["num"]
        held_lag = w43["jrdb_two_sided_ankle_proxy_audit"]["heldout_3recordings_cohorts"]["all_natural_near_stat_766"]["arms_at_5pct_source_fpr"]["Motion_Only"]["wang_tian_3d_multi_anchor_breakdown"]["median_lag_speed_minus_ankle_proxy_untruncated_ms"]

        self.assertAlmostEqual(c74_up_mm, 2.472, places=2)
        self.assertEqual(zjit, 5)
        self.assertAlmostEqual(held_lag, 1666.7, places=1)

        for label, doc in (("zh", zh), ("en", en), ("ieee_tex", ieee_tex), ("thu_tex", thu_tex), ("ppt_map", ppt_map), ("rev", rev)):
            doc_norm = doc.replace("{,}", ",")
            for banned in ("首次抬脚", "first-step swing", "滞后首次抬脚", "lags first foot liftoff"):
                self.assertNotIn(banned, doc_norm, f"Banned liftoff overclaim {banned!r} in {label}")
            for req in (f"{c74_up_mm:.2f}", f"{t55_p7:.4f}", f"{c74_p7:.4f}", f"{jr47_p7:.4f}", f"{veh_only:.4f}", f"{zjit}/91", f"{held_lag:,.1f}"):
                self.assertIn(req, doc_norm, f"Missing Wave 43 metric {req!r} in {label}")

    def test_wave44_audit_closure_and_errata(self) -> None:
        root = Path(__file__).resolve().parents[1]
        res = root / "results"
        zh = (root / "paper/ShortPose_Unstructured_Pedestrian_Paper.md").read_text(encoding="utf-8")
        en = (root / "paper/IEEE_TITS_ShortPose_Manuscript.md").read_text(encoding="utf-8")
        ieee_tex = (root / "paper/ieee_tits_latex/main.tex").read_text(encoding="utf-8")
        thu_tex = (root / "paper/thuthesis_latex/main.tex").read_text(encoding="utf-8")
        ppt_map = (root / "paper/PPT_20Slides_Defense_Evidence_Map.md").read_text(encoding="utf-8")
        rev = (root / "reviews/PROJECT_REVIEW_SUMMARY.md").read_text(encoding="utf-8")

        w43 = json.loads((res / "wave43_parity_scorer_vehsplit_and_proxy_audit_verified.json").read_text())
        w44 = json.loads((res / "wave44_unconfounded_poselr_and_jrdb24_kit_verified.json").read_text())

        self.assertFalse(w44["audit_disclosures"]["independent_human_annotations_collected"])
        self.assertIn("Primary_Top1_CondMedoid", w44["audit_disclosures"]["primary_trajectory_model_retained"])
        self.assertTrue(w44["jrdb_24_blind_dual_rater_annotation_kit"]["blinded_to_model_alarms"])
        self.assertFalse(w44["jrdb_24_blind_dual_rater_annotation_kit"]["independent_human_annotations_collected"])
        self.assertEqual(
            w44["pinns_4site_loso_unconfounded_poselr_and_mirror"]["end_to_end_mirror_reflection_audit_no_manual_flip"]["sym_o2_tied_platt_and_tied_turn_slot_max_ade_diff_m"],
            0.0,
        )
        self.assertEqual(
            w44["jrdb_heldout_3recordings_unconfounded_poselr"]["turn_windows"]["selection_shares_pooled"]["P7_Anchored_FullPkg_CorAxis_ActDiff_BodyPose"]["keep_primary_rate"],
            1.0,
        )
        ank = w44["jrdb_separated_ankle_proxy_audit"]["heldout_3recordings_cohorts"]["all_natural_near_stat_766"]["arms_at_5pct_source_fpr"]["Motion_Only"]["wang_tian_3d_multi_anchor_breakdown"]
        self.assertEqual(ank["starters_no_3d_pose_baseline_or_future"], 17)
        self.assertEqual(ank["starters_pose_present_subthreshold_8cm"], 0)
        self.assertEqual(ank["hits_no_3d_pose_baseline_or_future"], 5)
        self.assertEqual(ank["hits_pose_present_subthreshold_8cm"], 0)

        for rel in (
            "data/annotations/wave44_jrdb24_rater1_blind_video_anchors_template.csv",
            "data/annotations/wave44_jrdb24_rater2_blind_video_anchors_template.csv",
            "data/annotations/wave44_jrdb24_blind_annotation_protocol.json",
        ):
            p = root / rel
            self.assertTrue(p.is_file(), f"Missing {rel}")
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("pedestrian:", txt)

        s63_veh = w43["pinns_4site_loso_parity_and_neighbor_split"]["true_car_ttc_le4s_head_visible"]["models"]["Kooij_2b_MotionPlusVehicleOnly_Slot0"]["site_equal"]["ade1_full_m"]
        self.assertAlmostEqual(s63_veh, 0.4347, places=4)

        for label, doc in (("zh", zh), ("en", en), ("ieee_tex", ieee_tex), ("thu_tex", thu_tex), ("ppt_map", ppt_map), ("rev", rev)):
            for banned in ("0.4539", "头肩清晰", "head-clear", "0.13 cm}` and `+AllNbr"):
                self.assertNotIn(banned, doc, f"Erratum {banned!r} still present in {label}")
            for req in ("2.89", f"{s63_veh:.4f}", "0.09", "0.40", "100"):
                self.assertIn(req, doc, f"Missing Wave 44 audit item {req!r} in {label}")


if __name__ == "__main__":
    unittest.main()
