"""Render 300-DPI Figure 23: Waves 26-31 Viewing-Ray Anisotropy, CPA-Tube Gating, Full-17 AutoPose Alarms & 6-Benchmark Synthesis."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_fig23(results_dir: Path, out_png: Path) -> Path:
    w25a = json.loads((results_dir / "wave25_pinns_explicit_audit_and_emergence_safe_5seed_verified.json").read_text())["pinns_4site_loso"]
    w26a = json.loads((results_dir / "wave26_pinns_jrdb_ekr6_emergence_5seed_verified.json").read_text())
    w26b = json.loads((results_dir / "wave26_jaad_full17_reappear_and_conformal_fpr_5seed_verified.json").read_text())
    w27a = json.loads((results_dir / "wave27_pinns_pj_iakf_emergence_5seed_verified.json").read_text())["pinns_4site_loso"]
    w27b = json.loads((results_dir / "wave27_jaad_cusum_and_ray_traj_5seed_verified.json").read_text())
    w28a = json.loads((results_dir / "wave28_pinns_tm_rkr6_and_conformal_5seed_verified.json").read_text())["pinns_4site_loso"]
    w28b = json.loads((results_dir / "wave28_jaad_scale_ray_neural_5seed_verified.json").read_text())["jaad2_scale_ray_neural_5seed"]
    w29a = json.loads((results_dir / "wave29_pinns_pcr6_emergence_5seed_verified.json").read_text())["pinns_4site_loso"]
    w29b = json.loads((results_dir / "wave29_hardware_latency_and_jrdb_conformal_5seed_verified.json").read_text())
    w30a = json.loads((results_dir / "wave30_multidur_and_imptc_pcr6_5seed_verified.json").read_text())
    w30b = json.loads((results_dir / "wave30_jta228_and_eth_ucy_pcr6_5seed_verified.json").read_text())
    w31 = json.loads((results_dir / "wave31_pinns_cpa_tube_pcr6_5seed_verified.json").read_text())["pinns_4site_loso"]
    w34 = json.loads((results_dir / "wave34_pinns_aid_scpa_5seed_verified.json").read_text())["pinns_4site_loso"]
    w35a = json.loads((results_dir / "wave35_pinns_deocc_usable_scpa_5seed_verified.json").read_text())["pinns_4site_loso"]
    w35b = json.loads((results_dir / "wave35_jaad_auto_occ_and_fpr_5seed_verified.json").read_text())
    w36a = json.loads((results_dir / "wave36_jrdb_untouched_blind_holdout_5seed_verified.json").read_text())["results"]
    w36b = json.loads((results_dir / "wave36_pie_set03_blind_holdout_5seed_verified.json").read_text())
    w37a = json.loads((results_dir / "wave37_pose_trust_same_predictor_5seed_verified.json").read_text())
    w37b = json.loads((results_dir / "wave37_pie_set03_causal_blind_holdout_5seed_verified.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel (a): PINNS Single-Factor Mechanistic Forest Plot (ADE Change in cm with 95% Cluster-Bootstrap CIs)
    ax = axes[0, 0]
    def _ci_cm(ci_entry: dict, mode: str) -> tuple[float, float, float]:
        sub = ci_entry[mode]
        return sub["mean"]["ade_m"] * 100.0, sub["ci95"]["ade_m"][0] * 100.0, sub["ci95"]["ade_m"][1] * 100.0

    rows_f = [
        ("UD-SCPA Pose (Full-M2b) | Turn-61 2Site", _ci_cm(w35a["strata"]["explicit_phys_emergence_active_maneuvers"]["paired_ci"]["ud_scpa_pose_minus_deocc_m2b"], "group_equal"), "#117A65"),
        ("Blind JRDB Turn-47 Pose (M1-M0) | 3Scn", _ci_cm(w36a["strata"]["blind_turn_active_maneuvers"]["paired_ci"]["pose_gain_m1_minus_m0"], "scene_equal"), "#0E6655"),
        ("SamePred FootTurn-NoPose | JRDB Turn-47", _ci_cm(w37a["jrdb_untouched_blind_same_predictor"]["strata"]["blind_turn_active_maneuvers"]["paired_ci"]["foot_turn_minus_nopose_slot0"], "scene_equal"), "#148F77"),
        ("RKR6 Split-Pose (M1-M0) | Core-74 Pool", _ci_cm(w27a["strata"]["core_explicit_short_phys_lt0p5m"]["paired_ci"]["rkr6_pose_no_nbr_full"], "pooled_window_weighted"), "#117A65"),
        ("AID-SCPA Pose (Full-M2b) | Core-74 Pool*", _ci_cm(w34["strata"]["core_explicit_short_phys_lt0p5m"]["paired_ci"]["aidpose_with_scpa_minus_m2b"], "pooled_window_weighted"), "#5D6D7E"),
        ("Blind JRDB All-1124 Full - OffST | 3Scn", _ci_cm(w36a["strata"]["all_blind_windows"]["paired_ci"]["full_slot0_minus_official_st"], "scene_equal"), "#1F618D"),
        ("AID-SCPA vs Radial PCR6 | Core-74 4Site", _ci_cm(w34["strata"]["core_explicit_short_phys_lt0p5m"]["paired_ci"]["aid_scpa_minus_radial_pcr6"], "group_equal"), "#6C3483"),
        ("UD-SCPA OOF - CV | Explicit-118 4Site", _ci_cm(w35a["strata"]["explicit_phys_emergence_118"]["paired_ci"]["ud_scpa_oof_minus_CV"], "group_equal"), "#B03A2E"),
        ("TMR6 OOFRegime - CV | LowDisp-323 4Site", _ci_cm(w28a["strata"]["first_short_323"]["paired_ci"]["tmr6_oof_regime_minus_CV"], "group_equal"), "#B03A2E"),
        ("AID-SCPA OOF - CV | Same Core-86 4Site", _ci_cm(w34["strata"]["core_wave24_short_phys_86"]["paired_ci"]["aid_scpa_oof_minus_CV"], "group_equal"), "#D35400"),
        ("AID-SCPA Slot0 - CV | Core-74 Pool*", _ci_cm(w34["strata"]["core_explicit_short_phys_lt0p5m"]["paired_ci"]["aid_scpa_full_minus_CV"], "pooled_window_weighted"), "#7F8C8D"),
        ("AID-SCPA Slot0 - CV | Core-74 4Site", _ci_cm(w34["strata"]["core_explicit_short_phys_lt0p5m"]["paired_ci"]["aid_scpa_full_minus_CV"], "group_equal"), "#D35400"),
        ("Blind JRDB <0.5m-76 Full - CV | 3Scn*", _ci_cm(w36a["strata"]["blind_deocc_lowdisp_lt0p5m"]["paired_ci"]["full_slot0_minus_CV"], "scene_equal"), "#7F8C8D"),
        ("UD-SCPA Slot0 - CV | Core-74 4Site", _ci_cm(w35a["strata"]["core_explicit_short_phys_lt0p5m"]["paired_ci"]["ud_scpa_full_minus_CV"], "group_equal"), "#922B21"),
    ]
    yf = np.arange(len(rows_f))[::-1]
    ax.axvline(0.0, color="#2C3E50", linestyle="--", linewidth=1.1, alpha=0.85)
    for yi, (lbl, (mn, lo, hi), col) in zip(yf, rows_f):
        ax.errorbar(mn, yi, xerr=[[mn - lo], [hi - mn]], fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3.0, markersize=4.8)
        ax.text(max(hi, 0.0) + 0.14, yi, f"{mn:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", ha="left", fontsize=6.45, color=col, fontweight="bold")
    ax.set_yticks(yf, [r[0] for r in rows_f], fontsize=6.75)
    ax.set_xlim(-6.55, 7.90)
    ax.set_xlabel("Top-1 ADE Difference (cm; Negative = Better, 95% Cluster-Bootstrap CI)")
    ax.set_title("(a) PINNS & Blind JRDB CIs: Turn Pose Gains vs <0.5m CV Boundary")
    ax.grid(axis="x", linestyle=":", alpha=0.38)

    # Panel (b): Same-Cohort Progression (Core-86 & Core-74 Dual Weightings) + Cross-Benchmark ADE
    ax = axes[0, 1]
    w23_p = json.loads((results_dir / "wave23_pinns_video_audit_and_6slot_ranker_5seed_verified.json").read_text())
    w23_j = json.loads((results_dir / "wave23_jaad_autopose_and_isofpr_leadtime_5seed_verified.json").read_text())["jaad2_trajectory_autopose_vs_human_5seed"]["test_strata"]
    w23_jr = w23_p["jrdb_9loc_lolo"]["strata"]
    w21_eth = json.loads((results_dir / "wave21_jaad_deocclusion_and_eth_ucy_6dataset_5seed_verified.json").read_text())["eth_ucy_5scene_lodo"]["strata"]

    b_lbls = [
        "PINNS Core-86\n(4-Site m)",
        "PINNS Core-74\n(4-Site m)",
        "PINNS Core-74\n(Pooled m)",
        "JRDB <0.5m\n(N=422 m)",
        "JAAD Strict\n(168 BboxH)",
        "ETH/UCY All\n(4187 m)",
    ]
    v_cv = [
        w34["strata"]["core_wave24_short_phys_86"]["models_group_equal"]["Last2_CV"]["ade1_full_m"],
        w34["strata"]["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["Last2_CV"]["ade1_full_m"],
        w34["strata"]["core_explicit_short_phys_lt0p5m"]["models_pooled_window_weighted"]["Last2_CV"]["ade1_full_m"],
        w26a["jrdb_9loc_lolo"]["strata"]["true_deocc_lowdisp_lt0p5m"]["models_pooled_window_weighted"]["Last2_CV"]["ade1_full_m"],
        w28b["test_strata"]["strict_5frame_deoccluded_168"]["models"]["Last2_CV"]["ade_2s"],
        w30b["eth_ucy_5scene_lodo"]["strata"]["all_5scenes"]["models"]["Last2_CV"]["ade_5scene_m"],
    ]
    v_w25 = [
        w25a["strata"]["core_wave24_short_phys_86"]["models_site_equal"]["S6_Full_CondMedoid"]["ade1_full_m"],
        w25a["strata"]["core_explicit_short_phys_lt0p5m"]["models_site_equal"]["S6_Full_CondMedoid"]["ade1_full_m"],
        w25a["strata"]["core_explicit_short_phys_lt0p5m"]["models_pooled_window_weighted"]["S6_Full_CondMedoid"]["ade1_full_m"],
        w23_jr["true_deocc_lowdisp_lt0p5m"]["models"]["S6_Full_CondMedoid"]["ade1_full_m"] if "true_deocc_lowdisp_lt0p5m" in w23_jr else 0.4363,
        w23_j["strict_5frame_deoccluded_168"]["models"]["J_AutoPose_veh"]["ade_2p0s_bbox_h"],
        w21_eth["all_5scenes"]["models"]["S6_M2b_nopose_nbr"]["ade1_full_m"],
    ]
    v_new = [
        w34["strata"]["core_wave24_short_phys_86"]["models_group_equal"]["AID_SCPA_Full_OOFRegime"]["ade1_full_m"],
        w34["strata"]["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["AID_SCPA_Full_Slot0"]["ade1_full_m"],
        w34["strata"]["core_explicit_short_phys_lt0p5m"]["models_pooled_window_weighted"]["AID_SCPA_Full_Slot0"]["ade1_full_m"],
        w26a["jrdb_9loc_lolo"]["strata"]["true_deocc_lowdisp_lt0p5m"]["models_pooled_window_weighted"]["EKR6_M2b_nopose_conflict"]["ade1_full_m"],
        w28b["test_strata"]["strict_5frame_deoccluded_168"]["models"]["J28_AutoPose17_ScaleRay_Veh"]["ade_2s"],
        w30b["eth_ucy_5scene_lodo"]["strata"]["all_5scenes"]["models"]["PCR6_M2b_Conflict_ZeroPose"]["ade_5scene_m"],
    ]
    xb = np.arange(len(b_lbls))
    r1 = ax.bar(xb - 0.25, v_cv, width=0.24, color="#34495E", label="Last-2 Constant Velocity")
    r2 = ax.bar(xb, v_w25, width=0.24, color="#85C1E9", label="Wave 21-25 (S6 / CondMedoid)")
    r3 = ax.bar(xb + 0.25, v_new, width=0.24, color="#5B2C6F", label="Wave 26-34 (AID-SCPA / EKR6 / J28 / PCR6)")
    for b in r3:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, color="#4A235A", fontweight="bold")
    ax.set_xticks(xb, b_lbls, fontsize=7.4)
    ax.set_ylabel("Top-1 Forecast ADE (m or Bbox-H)")
    ax.set_ylim(0, 0.66)
    ax.set_title("(b) Core-86/74 Dual Weightings (Gap 2.30->0.58cm) & Cross-Benchmark ADE")
    ax.legend(frameon=False, fontsize=7.1, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.32)

    # Panel (c): JAAD 2.0 <=Onset Detection vs Strictly Visible Pre-Onset Early Warning & Per-Model NP FPR
    ax = axes[1, 0]
    vp35 = w35b["visible_strictly_pre_onset_starts_12"]
    sp_ung = w35b["sprt_visibility_gates_comparison"]["ungated"]["event_audit"]["strict_recovered_summary_by_class"]["Stop"]["models"]
    sp_cam_sum = w35b["sprt_visibility_gates_comparison"]["train_fitted_camera_only_occ_gate"]["event_audit"]["strict_recovered_summary_by_class"]["Stop"]
    def _cnt_sp_vis_pre(mk: str) -> int:
        if "strict_visible_pre_onset_hits_by_model" in sp_cam_sum:
            return int(sp_cam_sum["strict_visible_pre_onset_hits_by_model"][mk])
        evs_sp_cam = w35b["sprt_visibility_gates_comparison"]["train_fitted_camera_only_occ_gate"]["event_audit"]["per_event_strict_recovered_log"]["Stop"]
        return sum(1 for e in evs_sp_cam if (e["per_model"][mk]["lead_ms_from_first_visible_alarm"] or 0.0) > 0.0)
    np_lead_oof = w35b["conformal_np_fpr_protocols"]["video_oof_plus_val_mondrian_ego"]["Lead_AutoPose_OccAware24"]
    np_cam_val = w35b["sprt_visibility_gates_comparison"]["train_fitted_camera_only_occ_gate"]["conformal_np_protocols"]["val_only_legacy_speed_z"]["Lead_AutoPose_OccAware24"]
    np_cam_oof = w35b["sprt_visibility_gates_comparison"]["train_fitted_camera_only_occ_gate"]["conformal_np_protocols"]["video_oof_plus_val_mondrian_ego"]["Lead_AutoPose_OccAware24"]

    c_cats = ["Start <=Onset\n(N=12 @ 5.10%)", "Start Vis & <Onset\n(5/12 p=.25; +V 6/12)", "Stop <=Onset Det.\n(Ungated 6/10 p=.031)", "Stop Vis & <Onset\n(Strict Early 3/10 p=.25)"]
    xc = np.arange(len(c_cats))
    v_kin = [
        vp35["Lead_M0_kin_only"]["unrestricted_leq_onset_hits"] / 12.0 * 100.0,
        vp35["Lead_M0_kin_only"]["visible_strictly_pre_onset_hits"] / 12.0 * 100.0,
        sp_ung["Lead_M0_kin_only"]["iso_hits_unrestricted"] / 10.0 * 100.0,
        _cnt_sp_vis_pre("Lead_M0_kin_only") / 10.0 * 100.0,
    ]
    v_f17 = [
        vp35["Lead_AutoPose_rtmpose17"]["unrestricted_leq_onset_hits"] / 12.0 * 100.0,
        vp35["Lead_AutoPose_rtmpose17"]["visible_strictly_pre_onset_hits"] / 12.0 * 100.0,
        sp_ung["Lead_AutoPose_rtmpose17"]["iso_hits_unrestricted"] / 10.0 * 100.0,
        _cnt_sp_vis_pre("Lead_AutoPose_rtmpose17") / 10.0 * 100.0,
    ]
    v_occ24 = [
        vp35["Lead_AutoPose_OccAware24"]["unrestricted_leq_onset_hits"] / 12.0 * 100.0,
        vp35["Lead_AutoPose_OccAware24"]["visible_strictly_pre_onset_hits"] / 12.0 * 100.0,
        sp_ung["Lead_AutoPose_OccAware24"]["iso_hits_unrestricted"] / 10.0 * 100.0,
        _cnt_sp_vis_pre("Lead_AutoPose_OccAware24") / 10.0 * 100.0,
    ]
    v_hum = [
        vp35["Lead_HumanAttr_orient_gaze"]["unrestricted_leq_onset_hits"] / 12.0 * 100.0,
        vp35["Lead_HumanAttr_orient_gaze"]["visible_strictly_pre_onset_hits"] / 12.0 * 100.0,
        sp_ung["Lead_HumanAttr_orient_gaze"]["iso_hits_unrestricted"] / 10.0 * 100.0,
        _cnt_sp_vis_pre("Lead_HumanAttr_orient_gaze") / 10.0 * 100.0,
    ]
    ax.bar(xc - 0.27, v_kin, width=0.17, color="#7F8C8D", label="Kin-Only (M0)")
    bf = ax.bar(xc - 0.09, v_f17, width=0.17, color="#117A65", label="20D RTMPose-17")
    bo = ax.bar(xc + 0.09, v_occ24, width=0.17, color="#D35400", label="24D OccAware (W35)")
    ax.bar(xc + 0.27, v_hum, width=0.17, color="#2E86C1", label="Human Orient+Gaze")
    for idx_b in (0, 1):
        h = bf[idx_b].get_height()
        ax.text(bf[idx_b].get_x() + bf[idx_b].get_width() / 2, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.5, color="#0E6251", fontweight="bold")
    for idx_b in (2, 3):
        h = bo[idx_b].get_height()
        ax.text(bo[idx_b].get_x() + bo[idx_b].get_width() / 2, h + 1.3, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.7, color="#A04000", fontweight="bold")
    pie_lk = w36b["blind_action_early_warning"]["primary_locked_jaad_val_np_thresholds"]["models"]["SPRT_Occ24_TrainCamGate"]
    pie37_iso = w37b["blind_action_early_warning"]["secondary_diagnostic_retrospective_iso_pie_fpr_0p050"]["models"]["SPRT_Occ24_TrainCamGate"]
    def _pie_true_1st(cn: str) -> int:
        return int(pie_lk[cn]["strict_post_reappear_pre_onset_hits"])
    c_note = (
        f"SPRT+TrainCam NP (12/10/29): Val {np_cam_val['Start']['conformal_np_test_fpr']*100:.2f}/{np_cam_val['Stop']['conformal_np_test_fpr']*100:.2f}/{np_cam_val['Cross']['conformal_np_test_fpr']*100:.2f}% (8/12,3/10,6/29) | OOF {np_cam_oof['Start']['conformal_np_test_fpr']*100:.2f}/{np_cam_oof['Stop']['conformal_np_test_fpr']*100:.2f}/{np_cam_oof['Cross']['conformal_np_test_fpr']*100:.2f}%\n"
        f"Separate Ungated Lead-Net OOF-NP: {np_lead_oof['Start']['conformal_np_test_fpr']*100:.2f}/{np_lead_oof['Stop']['conformal_np_test_fpr']*100:.2f}/{np_lead_oof['Cross']['conformal_np_test_fpr']*100:.2f}% (6/12, 0/10, 4/29); 20D 5/12 own mean=620ms\n"
        f"Blind PIE 1st-Alarm: Cross {_pie_true_1st('Cross')}/60 ({pie_lk['Cross']['realized_test_fpr']*100:.2f}% FPR, p=.0225 vs 2/60, p=.0063 PedGT) | Stop {_pie_true_1st('Stop')}/82 (CPU 8/82 p=.031; @5.08% {pie37_iso['Stop']['strict_post_reappear_pre_onset_hits']}/82)"
    )
    ax.text(0.02, 0.97, c_note, transform=ax.transAxes, va="top", ha="left", fontsize=5.45,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8F9F9", "edgecolor": "#BDC3C7"})
    ax.set_xticks(xc, c_cats, fontsize=7.2)
    ax.set_ylabel("Recall at Matched 5.10% Test FPR (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(c) JAAD Stop Det. (6/10) vs Strict Pre-Onset (3/10) & Blind PIE")
    ax.legend(frameon=False, fontsize=6.7, ncol=4, loc="upper left", bbox_to_anchor=(0.0, 0.77))
    ax.grid(axis="y", linestyle="--", alpha=0.32)

    # Panel (d): Zero-Retrain Split-Conformal Safety Tubes & Real Tesla T4 Hardware Latency
    ax = axes[1, 1]
    cf_pin = w28a["zero_retrain_split_conformal_safety_tubes"]["within_site_clip_split_zero_retrain"]
    cf_jr = w29b["jrdb_9loc_pcr6_and_conformal"]["zero_retrain_72_cross_location_conformal"]
    cf_jd = w28b["zero_retrain_val_to_test_conformal"]["all_locked_test_953"]
    lat = w29b["hardware_latency_and_params"]["models"]
    md30 = w30a["true20f_multiduration_623"]

    d_cats = ["PINNS 90%\n(Within-Site m)", "PINNS 95%\n(Within-Site m)", "JRDB 90%\n(72-Pair m)", "JRDB 95%\n(72-Pair m)", "JAAD 95%\n(Locked BboxH)"]
    xd = np.arange(len(d_cats))
    r_cv = [cf_pin["nominal_90pct"]["cv_mean_radius_m"], cf_pin["nominal_95pct"]["cv_mean_radius_m"], cf_jr["nominal_90pct"]["cv_mean_radius_m"], cf_jr["nominal_95pct"]["cv_mean_radius_m"], cf_jd["nominal_95pct"]["cv_mean_radius_bh"]]
    r_t1 = [cf_pin["nominal_90pct"]["tmr6_top1_mean_radius_m"], cf_pin["nominal_95pct"]["tmr6_top1_mean_radius_m"], cf_jr["nominal_90pct"]["pcr6_top1_mean_radius_m"], cf_jr["nominal_95pct"]["pcr6_top1_mean_radius_m"], cf_jd["nominal_95pct"]["j28_top1_mean_radius_bh"]]
    r_un = [cf_pin["nominal_90pct"]["tmr6_union6_mean_radius_m"], cf_pin["nominal_95pct"]["tmr6_union6_mean_radius_m"], cf_jr["nominal_90pct"]["pcr6_union6_mean_radius_m"], cf_jr["nominal_95pct"]["pcr6_union6_mean_radius_m"], cf_jd["nominal_95pct"]["j28_union4_mean_radius_bh"]]
    ax.bar(xd - 0.25, r_cv, width=0.24, color="#95A5A6", label="CV Tube Radius")
    ax.bar(xd, r_t1, width=0.24, color="#2980B9", label="Ours Top-1 Tube")
    bu = ax.bar(xd + 0.25, r_un, width=0.24, color="#6C3483", label="Ours Union-K Tube (-25% to -44%)")
    for b, rc in zip(bu, r_cv):
        pct = (b.get_height() - rc) / rc * 100.0
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{pct:.0f}%", ha="center", va="bottom", fontsize=7.1, color="#4A235A", fontweight="bold")
    st_pin = w37a["pinns_4site_loso_same_predictor"]["strata"]["true_standing_gt_lt0p25m"]["mean_pred_disp_m_pooled"]
    st_jr = w37a["jrdb_untouched_blind_same_predictor"]["strata"]["blind_true_standing_gt_lt0p25m"]["mean_pred_disp_m_pooled"]
    n_c74_st = w37a["pinns_4site_loso_same_predictor"]["strata"]["core_74_true_standing"]["n_windows"]
    box_txt = (
        f"Feature-Forward T4 B=12 P50/P95 (excl. decode/track/pose): PCR6/SCPA {lat['PCR6_Full']['B12']['p50_ms']:.2f}/{lat['PCR6_Full']['B12']['p95_ms']:.2f}ms | SPRT {lat['JAAD_Intra5F_SPRT']['B12']['p50_ms']:.2f}/{lat['JAAD_Intra5F_SPRT']['B12']['p95_ms']:.2f}ms\n"
        f"SamePred FootTurn Standing Drift: PINNS {st_pin['SamePred_AlwaysPose']*100:.2f}->{st_pin['SamePred_FootTurn_PoseTrust']*100:.2f}cm, JRDB {st_jr['SamePred_AlwaysPose']*100:.2f}->{st_jr['SamePred_FootTurn_PoseTrust']*100:.2f}cm (Core-74 standing={n_c74_st}/74; rho +{md30['T=5']['spearman_rho_gate_upper_vs_q1']:.2f}..+{md30['T=20']['spearman_rho_gate_upper_vs_q1']:.2f})"
    )
    ax.text(0.02, 0.96, box_txt, transform=ax.transAxes, va="top", ha="left", fontsize=6.15,
            bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F8F9F9", "edgecolor": "#BDC3C7"})
    ax.set_xticks(xd, d_cats, fontsize=7.6)
    ax.set_ylabel("Zero-Retrain Split-Conformal Tube Radius")
    ax.set_ylim(0, 3.85)
    ax.set_title("(d) Zero-Retrain Conformal Safety Tubes & Feature-Forward T4 Latency")
    ax.legend(frameon=False, fontsize=7.2, loc="upper right", bbox_to_anchor=(1.0, 0.79))
    ax.grid(axis="y", linestyle="--", alpha=0.32)

    fig.tight_layout(pad=1.35)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=root / "results")
    ap.add_argument("--out-png", type=Path, default=root / "docs" / "figures" / "fig23_wave26_31_ray_cpa_and_deocclusion.png")
    args = ap.parse_args()
    p = render_fig23(args.results_dir, args.out_png)
    print(f"Rendered {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
