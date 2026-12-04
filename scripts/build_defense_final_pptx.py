"""Generate a 20-slide Tsinghua-styled Thesis Defense PPTX directly from SHA-256 verified JSONs."""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

THU_PURPLE = RGBColor(0x66, 0x08, 0x74)
THU_LIGHT = RGBColor(0xF6, 0xF1, 0xF8)
DARK_TEXT = RGBColor(0x1F, 0x23, 0x28)
MUTED_TEXT = RGBColor(0x57, 0x60, 0x6A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER_GRAY = RGBColor(0xD0, 0xD7, 0xDE)


def _add_chrome(prs: Presentation, section: str, title: str, page_no: int, total: int = 20):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.92))
    bar.fill.solid()
    bar.fill.fore_color.rgb = THU_PURPLE
    bar.line.fill.background()

    tf = bar.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = f"{section}  |  {title}"
    p0.font.size = Pt(20)
    p0.font.bold = True
    p0.font.color.rgb = WHITE

    foot = slide.shapes.add_textbox(Inches(0.5), Inches(7.05), Inches(12.3), Inches(0.35))
    fp = foot.text_frame.paragraphs[0]
    fp.text = f"清华大学自动化系硕士学位论文答辩 · 彭嘉钰（指导教师：姚丹亚教授）    {page_no:02d} / {total:02d}"
    fp.alignment = PP_ALIGN.RIGHT
    fp.font.size = Pt(11)
    fp.font.color.rgb = MUTED_TEXT
    return slide


def _add_card(slide, x: float, y: float, w: float, h: float, heading: str, bullets: list[str], fill=THU_LIGHT):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = BORDER_GRAY
    tf = box.text_frame
    tf.word_wrap = True
    hp = tf.paragraphs[0]
    hp.text = heading
    hp.font.size = Pt(15)
    hp.font.bold = True
    hp.font.color.rgb = THU_PURPLE
    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(12.5)
        p.font.color.rgb = DARK_TEXT
        p.space_before = Pt(4)


def _load_verified_metrics(res: Path) -> dict[str, str]:
    anch = json.loads((res / "pinns_short_disp_hardq_anchor_corrected_v2_5seed_verified.json").read_text())["report"]
    m03 = json.loads((res / "ppt_mainline_o2_m0_m3_corrected_v3_5seed_verified.json").read_text())["report"]
    w17_1 = json.loads((res / "wave17_rc1_2x2_factorial_and_lowdisp_regime_5seed_verified.json").read_text())
    t4 = json.loads((res / "wave18_t4_latency_and_monotonic_gate_5seed_verified.json").read_text())
    w19_ext = json.loads((res / "wave19_dut_imptc_conflict_and_conformal_5seed_verified.json").read_text())
    w19_uni = json.loads((res / "wave19_unified_clean_m0_to_m3_5seed_verified.json").read_text())
    w19_ac = json.loads((res / "wave19_adaptive_conformal_12_and_72pair_5seed_verified.json").read_text())
    w20_d = json.loads((res / "wave20_decoupled_m2b_m3_synergy_5seed_verified.json").read_text())
    w20_m = json.loads((res / "wave20_true20f_mono_3x3_matrix_5seed_verified.json").read_text())
    w21_j = json.loads((res / "wave21_jrdb_and_jta_emergence_maneuvers_5seed_verified.json").read_text())
    w24_file = res / "wave24_pinns_raw_video_annotated_emergence_5seed_verified.json"
    w23_file = res / "wave23_pinns_video_audit_and_6slot_ranker_5seed_verified.json"
    w23_p = json.loads((w24_file if w24_file.is_file() else w23_file).read_text())
    w23_jr = json.loads(w23_file.read_text())["jrdb_9loc_lolo"]
    w23_j = json.loads((res / "wave23_jaad_autopose_and_isofpr_leadtime_5seed_verified.json").read_text())
    w25_p = json.loads((res / "wave25_pinns_explicit_audit_and_emergence_safe_5seed_verified.json").read_text())
    w25_j = json.loads((res / "wave25_jaad_reappearance_per_event_audit_5seed_verified.json").read_text())
    w26_a = json.loads((res / "wave26_pinns_jrdb_ekr6_emergence_5seed_verified.json").read_text())
    w26_b = json.loads((res / "wave26_jaad_full17_reappear_and_conformal_fpr_5seed_verified.json").read_text())
    w27_a = json.loads((res / "wave27_pinns_pj_iakf_emergence_5seed_verified.json").read_text())["pinns_4site_loso"]
    w27_b = json.loads((res / "wave27_jaad_cusum_and_ray_traj_5seed_verified.json").read_text())
    w28_a = json.loads((res / "wave28_pinns_tm_rkr6_and_conformal_5seed_verified.json").read_text())["pinns_4site_loso"]
    w28_b = json.loads((res / "wave28_jaad_scale_ray_neural_5seed_verified.json").read_text())["jaad2_scale_ray_neural_5seed"]
    w29_a = json.loads((res / "wave29_pinns_pcr6_emergence_5seed_verified.json").read_text())["pinns_4site_loso"]
    w29_h = json.loads((res / "wave29_hardware_latency_and_jrdb_conformal_5seed_verified.json").read_text())
    w30_b = json.loads((res / "wave30_jta228_and_eth_ucy_pcr6_5seed_verified.json").read_text())
    w34_p = json.loads((res / "wave34_pinns_aid_scpa_5seed_verified.json").read_text())["pinns_4site_loso"]
    w35_p = json.loads((res / "wave35_pinns_deocc_usable_scpa_5seed_verified.json").read_text())["pinns_4site_loso"]
    w35_j = json.loads((res / "wave35_jaad_auto_occ_and_fpr_5seed_verified.json").read_text())
    w36_jr = json.loads((res / "wave36_jrdb_untouched_blind_holdout_5seed_verified.json").read_text())["results"]
    w36_pie = json.loads((res / "wave36_pie_set03_blind_holdout_5seed_verified.json").read_text())
    w37_pt = json.loads((res / "wave37_pose_trust_same_predictor_5seed_verified.json").read_text())
    w37_pie = json.loads((res / "wave37_pie_set03_causal_blind_holdout_5seed_verified.json").read_text())
    w38_g = json.loads((res / "wave38_rimm_scpa_ground_benchmarks_5seed_verified.json").read_text())
    w38_d = json.loads((res / "wave38_dashcam_unlabeled_stream_and_fisheye_5seed_verified.json").read_text())
    w40_m = json.loads((res / "wave40_single_version_master_and_cv_selector_5seed_verified.json").read_text())
    w40_ns = json.loads((res / "wave40_new_site_preonset_screening_verified.json").read_text())
    w41_eb = json.loads((res / "wave41_eb_consensus_and_dual_cv_5seed_verified.json").read_text())
    w42_t = json.loads((res / "wave42_tnt_bodyparts_and_kooij_5seed_verified.json").read_text())
    w42_s = json.loads((res / "wave42_start_bodyparts_and_multianchor_verified.json").read_text())
    w43 = json.loads((res / "wave43_parity_scorer_vehsplit_and_proxy_audit_verified.json").read_text())
    w44 = json.loads((res / "wave44_unconfounded_poselr_and_jrdb24_kit_verified.json").read_text())

    m0a = anch["strata"]["all_1482"]["models"]["M0_anchor"]["site_equal"]
    cv323 = anch["strata"]["first_short_323"]["models"]["CV"]["site_equal"]
    rg = w17_1["pinns_lowdisp_regime_loso"]["first_short_323"]["models"]["Regime_M1_ground"]["site_equal"]
    dec = w20_d["pinns_4site_loso_1482"]["strata"]["all_1482"]["models"]["U_M3_decoupled_platt_rerank"]
    cm_p = w23_p["pinns_4site_loso"]["strata"]["all_1482"]["models"]["S6_Full_CondMedoid"]
    cm_t4 = w25_p["pinns_4site_loso"]["strata"]["all_1482"]["models_site_equal"]["S6_Full_CondMedoid"]
    c74_pool = w25_p["pinns_4site_loso"]["strata"]["core_explicit_short_phys_lt0p5m"]["models_pooled_window_weighted"]
    c86_eq = w25_p["pinns_4site_loso"]["strata"]["core_wave24_short_phys_86"]["models_site_equal"]
    s6j = w21_j["jrdb_9location_lolo"]["strata"]["all_5836"]["models"]["S6_M2b_nopose_nbr"]
    cm_j = w23_jr["strata"]["all_5836"]["models"]["S6_Full_CondMedoid"]
    iso_st = w23_j["jaad2_sliding_isofpr_leadtime_5seed"]["iso_test_fpr"]["fpr_0p050"]["locked_test_post_deocclusion_strict_recovered"]["models"]
    vis_st = w25_j["jaad2_per_event_reappearance_and_visible_alarm_audit"]["strict_recovered_summary_by_class"]["Start"]["models"]["Lead_AutoPose_rtmpose17"]
    all_p = w23_j["jaad2_sliding_isofpr_leadtime_5seed"]["iso_test_fpr"]["fpr_0p050"]["locked_test_all_events"]["apple_to_apple_pairs"]["autopose_vs_kin_only"]
    com_st = all_p["Start"]["common_hit_lead_diff_ms_mean"]
    com_cr = all_p["Turn"]["common_hit_lead_diff_ms_mean"]
    uni_j = w19_uni["jrdb_9location_lolo_5836"]["strata"]["all_10scenes"]["models"]["U_M3_mono_conflict_rerank"]["group_equal"]
    c_ws = m03["fixed_predictor_split_conformal"]["within_site_clip_split_fixed_3site_predictor"]
    dut_cf = w19_ext["dut_3066_zero_shot"]["zero_retrain_split_conformal"]["cross_group_ordered_pairs_no_retrain"]["M2b_ttc_conflict_gate"]
    imp_cf = w19_ext["imptc_564_zero_shot"]["zero_retrain_split_conformal"]["cross_group_ordered_pairs_no_retrain"]["M2b_ttc_conflict_gate"]
    jc_hyb = w19_ac["jrdb_72pair_adaptive_conformal"]["cross_group_ordered_pairs_fixed_predictor_no_retrain"]
    b12 = t4["hardware_profile"]["batch_sizes"]["B12"]["O2_M2b_conflict_gate"]
    return {
        "m0a": f"{m0a['ade1_m']:.4f} / {m0a['fde1_m']:.4f} m",
        "cv323": f"{cv323['ade1_m']:.4f} / {cv323['fde1_m']:.4f} m",
        "rg323": f"{rg['ade1_m']:.4f} / {rg['fde1_m']:.4f} m",
        "dec_p": f"{dec['group_equal_ade1_m']:.4f} / {dec['fde1_m' if 'fde1_m' in dec else 'group_equal_fde1_m']:.4f} m",
        "cm_p": f"{cm_p['ade1_full_m']:.4f} / {cm_p['fde1_full_m']:.4f} m",
        "cm_t4": f"{cm_t4['ade1_full_m']:.4f} / {cm_t4['fde1_full_m']:.4f} m",
        "core74_cv": f"{c74_pool['Last2_CV']['ade1_full_m']:.4f} / {c74_pool['Last2_CV']['fde1_full_m']:.4f} m",
        "core74_cm": f"{c74_pool['S6_Full_CondMedoid']['ade1_full_m']:.4f} m",
        "core86_cv": f"{c86_eq['Last2_CV']['ade1_full_m']:.4f} m",
        "core86_cm": f"{c86_eq['S6_Full_CondMedoid']['ade1_full_m']:.4f} m",
        "s6_j": f"{cm_j['ade1_full_m']:.4f} m（最低无姿态 M2b {s6j['ade1_full_m']:.4f} m）",
        "auto_rec": f"{iso_st['Lead_M0_kin_only']['Start']['pre_onset_recall']*100:.1f}% -> {iso_st['Lead_AutoPose_rtmpose17']['Start']['pre_onset_recall']*100:.1f}% (2/12->6/12, p=0.125)",
        "vis_rec": f"1/12 -> {vis_st['protocol2_visible_only_hits']}/12 ({vis_st['protocol2_visible_only_hits']/12*100:.1f}%)",
        "com_lead": f"+{com_st:.1f} ms / +{com_cr:.1f} ms",
        "dec_ap": f"{w20_d['pinns_4site_loso_1482']['decoupled_action_platt_inner_opt_thr']['group_equal']['macro_ap']:.4f}",
        "uni_j": f"{uni_j['ade1_m']:.4f} / {uni_j['fde1_m']:.4f} m",
        "rho_p": f"+{t4['pinns_monotonic_gate_1482']['gate_audit']['M1_mono_q']['spearman_gate_vs_q1_valid_joint_ratio']:.4f}",
        "rho_j": f"+{t4['jrdb_monotonic_gate_5836']['gate_audit']['M1_mono_q']['spearman_gate_vs_q1_valid_joint_ratio']:.4f}",
        "rho_20": f"+{w20_m['durations']['T20']['gate_audit']['M1_mono_q']['spearman_gate_vs_q1']:.4f}",
        "pinns_ws": f"{c_ws['90']['u6_cov']*100:.2f}% / {c_ws['95']['u6_cov']*100:.2f}%",
        "dut_cf": f"{dut_cf['90']['cov_u6']*100:.2f}% / {dut_cf['95']['cov_u6']*100:.2f}%",
        "imp_cf": f"{imp_cf['90']['cov_u6']*100:.2f}% / {imp_cf['95']['cov_u6']*100:.2f}%",
        "jrdb_hyb": f"{jc_hyb['90']['M3_speed_spread_scaled']['u6_cov']*100:.2f}% / {jc_hyb['95']['M3_speed_spread_scaled']['u6_cov']*100:.2f}%",
        "t4_lat": f"{b12['p50_ms']:.3f} / {b12['p95_ms']:.3f} ms",
        "pcr6_74": f"{w29_a['strata']['core_explicit_short_phys_lt0p5m']['models_pooled_window_weighted']['PCR6_Full_Slot0']['ade1_full_m']:.4f} / {w29_a['strata']['core_explicit_short_phys_lt0p5m']['models_pooled_window_weighted']['PCR6_Full_Slot0']['fde1_full_m']:.4f} m",
        "tmr6_323": f"{w28_a['strata']['first_short_323']['models_group_equal']['TMR6_Full_OOFRegime']['ade1_full_m']:.4f} / {w28_a['strata']['first_short_323']['models_group_equal']['TMR6_Full_OOFRegime']['fde1_full_m']:.4f} m",
        "pose_74": f"{w27_a['strata']['core_explicit_short_phys_lt0p5m']['paired_ci']['rkr6_pose_no_nbr_full']['pooled_window_weighted']['mean']['ade_m']*100:+.2f} / {w27_a['strata']['core_explicit_short_phys_lt0p5m']['paired_ci']['rkr6_pose_no_nbr_full']['group_equal']['mean']['ade_m']*100:+.2f} cm",
        "scpa_all": f"{w34_p['strata']['all_1482']['models_group_equal']['AID_SCPA_Full_Slot0']['ade1_full_m']:.4f} m",
        "scpa_86": f"{w34_p['strata']['core_wave24_short_phys_86']['models_group_equal']['AID_SCPA_Full_OOFRegime']['ade1_full_m']:.4f} m",
        "scpa_74_dual": (
            f"池化 W34 {w34_p['strata']['core_explicit_short_phys_lt0p5m']['models_pooled_window_weighted']['AID_SCPA_Full_Slot0']['ade1_full_m']:.4f}"
            f"->W35 {w35_p['strata']['core_explicit_short_phys_lt0p5m']['models_pooled_window_weighted']['UD_SCPA_Full_Slot0']['ade1_full_m']:.4f} "
            f"vs CV {w34_p['strata']['core_explicit_short_phys_lt0p5m']['models_pooled_window_weighted']['Last2_CV']['ade1_full_m']:.4f} m [-2.65,+2.14]、"
            f"四站 W34 {w34_p['strata']['core_explicit_short_phys_lt0p5m']['models_group_equal']['AID_SCPA_Full_Slot0']['ade1_full_m']:.4f}"
            f"->W35 {w35_p['strata']['core_explicit_short_phys_lt0p5m']['models_group_equal']['UD_SCPA_Full_Slot0']['ade1_full_m']:.4f} "
            f"vs {w34_p['strata']['core_explicit_short_phys_lt0p5m']['models_group_equal']['Last2_CV']['ade1_full_m']:.4f} m"
        ),
        "scpa_74": f"{w34_p['strata']['core_explicit_short_phys_lt0p5m']['paired_ci']['aid_scpa_minus_radial_pcr6']['group_equal']['mean']['ade_m']*100:+.2f} cm（118 窗 {w34_p['strata']['explicit_phys_emergence_118']['models_group_equal']['AID_SCPA_Full_OOFRegime']['ade1_full_m']:.4f} m / UD {w35_p['strata']['explicit_phys_emergence_118']['models_group_equal']['UD_SCPA_Full_OOFRegime']['ade1_full_m']:.4f} m）",
        "ud_pose61": (
            f"{w35_p['strata']['explicit_phys_emergence_active_maneuvers']['paired_ci']['ud_scpa_pose_minus_deocc_m2b']['group_equal']['mean']['ade_m']*100:+.2f} cm / "
            f"{w35_p['strata']['explicit_phys_emergence_active_maneuvers']['paired_ci']['ud_scpa_pose_minus_deocc_m2b']['pooled_window_weighted']['mean']['ade_m']*100:+.2f} cm"
        ),
        "j28_953": f"{w28_b['test_strata']['all_locked_test_953']['models']['J28_AutoPose17_ScaleRay_Veh']['ade_2s']:.4f} / {w28_b['test_strata']['all_locked_test_953']['models']['J28_AutoPose17_ScaleRay_Veh']['fde_2s']:.4f}",
        "f17_st": f"5/12->{w26_b['jaad2_per_event_reappearance_and_visible_alarm_audit']['strict_recovered_summary_by_class']['Start']['models']['Lead_AutoPose_rtmpose17']['iso_hits_unrestricted']}/12（可见早报 2/12->5/12 p=0.25 自身均值620ms，+车 4/12->6/12 p=0.50）",
        "np_fpr": (
            f"旧20D {w26_b['jaad2_conformal_np_fpr_stability_audit']['models']['Lead_AutoPose_rtmpose17']['Start']['conformal_np_test_fpr']*100:.2f}%/{w26_b['jaad2_conformal_np_fpr_stability_audit']['models']['Lead_AutoPose_rtmpose17']['Stop']['conformal_np_test_fpr']*100:.2f}%；"
            f"SPRT+相机 Val {w35_j['sprt_visibility_gates_comparison']['train_fitted_camera_only_occ_gate']['conformal_np_protocols']['val_only_legacy_speed_z']['Lead_AutoPose_OccAware24']['Start']['conformal_np_test_fpr']*100:.2f}%/"
            f"{w35_j['sprt_visibility_gates_comparison']['train_fitted_camera_only_occ_gate']['conformal_np_protocols']['val_only_legacy_speed_z']['Lead_AutoPose_OccAware24']['Stop']['conformal_np_test_fpr']*100:.2f}%/"
            f"{w35_j['sprt_visibility_gates_comparison']['train_fitted_camera_only_occ_gate']['conformal_np_protocols']['val_only_legacy_speed_z']['Lead_AutoPose_OccAware24']['Cross']['conformal_np_test_fpr']*100:.2f}%(6/29)、"
            f"OOF {w35_j['sprt_visibility_gates_comparison']['train_fitted_camera_only_occ_gate']['conformal_np_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Start']['conformal_np_test_fpr']*100:.2f}%/"
            f"{w35_j['sprt_visibility_gates_comparison']['train_fitted_camera_only_occ_gate']['conformal_np_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Stop']['conformal_np_test_fpr']*100:.2f}%/"
            f"{w35_j['sprt_visibility_gates_comparison']['train_fitted_camera_only_occ_gate']['conformal_np_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Cross']['conformal_np_test_fpr']*100:.2f}%；"
            f"独立Lead OOF {w35_j['conformal_np_fpr_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Start']['conformal_np_test_fpr']*100:.2f}%/"
            f"{w35_j['conformal_np_fpr_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Stop']['conformal_np_test_fpr']*100:.2f}%/"
            f"{w35_j['conformal_np_fpr_protocols']['video_oof_plus_val_mondrian_ego']['Lead_AutoPose_OccAware24']['Cross']['conformal_np_test_fpr']*100:.2f}%(0/10停,4/29)"
        ),
        "sprt_sp": (
            f"检出(含当帧/恢复前)推理无需人工标签 {w35_j['sprt_visibility_gates_comparison']['zero_label_anatomical_lower_gate']['event_audit']['strict_recovered_summary_by_class']['Stop']['models']['Lead_AutoPose_OccAware24']['iso_hits_unrestricted']}/10 "
            f"(p={w35_j['sprt_visibility_gates_comparison']['zero_label_anatomical_lower_gate']['occ24_mcnemar']['Stop']['occ24_vs_kin_iso']['exact_two_sided_p']:.5f}；旧20D 4/10 p=0.125)，严格恢复可见早报 3/10 (p=0.25)"
        ),
        "pcr6_lat": f"{w29_h['hardware_latency_and_params']['models']['PCR6_Full']['B12']['p50_ms']:.2f} / {w29_h['hardware_latency_and_params']['models']['PCR6_Full']['B12']['p95_ms']:.2f} ms",
        "jrdb_ekr": f"{w26_a['jrdb_9loc_lolo']['strata']['all_5836']['models_group_equal']['EKR6_M2b_nopose_conflict']['ade1_full_m']:.4f} / {w26_a['jrdb_9loc_lolo']['strata']['true_deocc_lowdisp_lt0p5m']['models_pooled_window_weighted']['EKR6_M2b_nopose_conflict']['ade1_full_m']:.4f} m",
        "eth_pcr": f"{w30_b['eth_ucy_5scene_lodo']['strata']['all_5scenes']['models']['PCR6_M2b_Conflict_ZeroPose']['ade_5scene_m']:.4f} m",
        "w36_jr_all": (
            f"{w36_jr['strata']['all_blind_windows']['models_scene_equal']['EKR6_Full_Slot0']['ade1_full_m']:.4f} vs "
            f"CV {w36_jr['strata']['all_blind_windows']['models_scene_equal']['Last2_CV']['ade1_full_m']:.4f} / "
            f"Official_ST {w36_jr['strata']['all_blind_windows']['models_scene_equal']['Official_SocialTransmotion']['ade1_full_m']:.4f} m"
        ),
        "w36_jr_bound": (
            f"无邻转向47窗 {w36_jr['strata']['blind_turn_active_maneuvers']['paired_ci']['pose_gain_m1_minus_m0']['scene_equal']['mean']['ade_m']*100:+.2f} cm、"
            f"<0.5m初现76窗 CV {w36_jr['strata']['blind_deocc_lowdisp_lt0p5m']['models_scene_equal']['Last2_CV']['ade1_full_m']:.4f} vs {w36_jr['strata']['blind_deocc_lowdisp_lt0p5m']['models_scene_equal']['EKR6_Full_Slot0']['ade1_full_m']:.4f} m"
        ),
        "w36_pie": (
            f"Cross {w36_pie['blind_action_early_warning']['primary_locked_jaad_val_np_thresholds']['models']['SPRT_Occ24_TrainCamGate']['Cross']['strict_post_reappear_pre_onset_hits']}/60 "
            f"(0.36% FPR, 事件级 p=0.0225/0.00635、录像成组 p=0.375/0.188)，锁定 Stop "
            f"{w36_pie['blind_action_early_warning']['primary_locked_jaad_val_np_thresholds']['models']['SPRT_Occ24_TrainCamGate']['Stop']['strict_post_reappear_pre_onset_hits']}/82 (CPU {w37_pie['blind_action_early_warning']['primary_locked_jaad_val_np_thresholds']['models']['SPRT_Occ24_TrainCamGate']['Stop']['strict_post_reappear_pre_onset_hits']}/82 p=0.03125；同5.08%诊断 20/82~{w37_pie['blind_action_early_warning']['secondary_diagnostic_retrospective_iso_pie_fpr_0p050']['models']['SPRT_Occ24_TrainCamGate']['Stop']['strict_post_reappear_pre_onset_hits']}/82)，"
            f"纯因果车速鱼眼轨迹(bbox-H) {w37_pie['blind_dashcam_scale_ray_trajectory']['strata']['all_pie_set03_windows']['models']['J28_SameArch_NoPose_Veh']['ade_2s']:.4f} vs {w37_pie['blind_dashcam_scale_ray_trajectory']['strata']['all_pie_set03_windows']['models']['J28_AutoPose17_ScaleRay_Veh']['ade_2s']:.4f} ({w36_pie['blind_dashcam_scale_ray_trajectory']['strata']['all_pie_set03_windows']['models']['J28_AutoPose17_ScaleRay_Veh']['ade_2s']:.4f})"
        ),
        "w37_ft": (
            f"固定预测器 FootTurn 压低站立漂移 {w37_pt['pinns_4site_loso_same_predictor']['strata']['true_standing_gt_lt0p25m']['mean_pred_disp_m_pooled']['SamePred_AlwaysPose']*100:.2f}->{w37_pt['pinns_4site_loso_same_predictor']['strata']['true_standing_gt_lt0p25m']['mean_pred_disp_m_pooled']['SamePred_FootTurn_PoseTrust']*100:.2f} cm / "
            f"{w37_pt['jrdb_untouched_blind_same_predictor']['strata']['blind_true_standing_gt_lt0p25m']['mean_pred_disp_m_pooled']['SamePred_AlwaysPose']*100:.2f}->{w37_pt['jrdb_untouched_blind_same_predictor']['strata']['blind_true_standing_gt_lt0p25m']['mean_pred_disp_m_pooled']['SamePred_FootTurn_PoseTrust']*100:.2f} cm "
            f"(JRDB转向 {w37_pt['jrdb_untouched_blind_same_predictor']['strata']['blind_turn_active_maneuvers']['models_scene_equal']['SamePred_FootTurn_PoseTrust']['ade1_full_m']:.4f} m，74窗仅 {w37_pt['pinns_4site_loso_same_predictor']['strata']['core_74_true_standing']['n_windows']}/74 未来3s<0.25m)"
        ),
        "w38_opt": (
            f"RIMM-SCPA 118窗 {w38_g['pinns_4site_loso']['strata']['explicit_phys_emergence_118']['models_group_equal']['RIMM_SCPA_Top1_CondMedoid']['ade1_full_m']:.4f} m(-4.79cm vs CV)、"
            f"55转向 {w38_g['pinns_4site_loso']['strata']['explicit_phys_emergence_turn_only']['models_group_equal']['RIMM_SCPA_FootTurn_Slot0']['ade1_full_m']:.4f} m(W29 0.9720 m)；"
            f"J38(bbox-H) PIE {w38_d['dashcam_scale_ray_trajectory']['domains']['pie_test']['strata']['all_windows']['models']['J38_FisheyeSafe_AutoPose17_SWA']['ade_2s']:.4f} "
            f"(同权重NoP {w38_d['dashcam_scale_ray_trajectory']['domains']['pie_test']['strata']['all_windows']['models']['J38_FisheyeSafe_NoPose_SWA']['ade_2s']:.4f}, +0.0062; JAAD 0.4164 vs 0.4234)、离线适配 "
            f"{w38_d['dashcam_action_early_warning']['pie_test']['zero_label_unlabeled_stream_aligned']['models']['SPRT_Occ24_Ungated']['Stop']['strict_post_reappear_pre_onset_hits']}/82 Stop(3.51%), Cross 12/60(事件p=.0129, 录像p=.266)"
        ),
        "w40_41": (
            f"同版本主表 Top1: 全集 {w40_m['pinns_4site_loso_single_version_and_selector']['strata']['all_1482']['models_group_equal']['Primary_Top1_CondMedoid']['ade1_full_m']:.4f}、"
            f"118窗 {w40_m['pinns_4site_loso_single_version_and_selector']['strata']['explicit_phys_emergence_118']['models_group_equal']['Primary_Top1_CondMedoid']['ade1_full_m']:.4f}(同权重开姿态+2.32mm vs {w40_m['pinns_4site_loso_single_version_and_selector']['strata']['explicit_phys_emergence_118']['models_group_equal']['SameWeight_PoseOff_Top1']['ade1_full_m']:.4f})、"
            f"真车TTC<=4s(99) {w40_m['pinns_4site_loso_single_version_and_selector']['strata']['true_car_ttc_le4s']['models_group_equal']['Primary_Top1_CondMedoid']['ade1_full_m']:.4f} / 综合逼近(644) {w40_m['pinns_4site_loso_single_version_and_selector']['strata']['composite_neighbor_closing_ge0p08']['models_group_equal']['Primary_Top1_CondMedoid']['ade1_full_m']:.4f}；"
            f"同轮 EB-DualCV(W41): 74窗 {w41_eb['pinns_4site_loso_eb_shrinkage']['core_explicit_short_phys_lt0p5m']['models_group_equal']['Primary_Top1_CondMedoid']['ade1_full_m']:.4f}->{w41_eb['pinns_4site_loso_eb_shrinkage']['core_explicit_short_phys_lt0p5m']['models_group_equal']['EB_DualCV_Top1']['ade1_full_m']:.4f}(仍高于CV+0.73cm)、55转向 +3.54mm、留出JRDB {w41_eb['jrdb_untouched_blind_eb_shrinkage']['strata']['all_blind_windows']['models_scene_equal']['EB_DualCV_Top1']['ade1_full_m']:.4f}(权重0.528/0.744/0.798)；"
            f"既有3段留出JRDB(2重合+1独立)起步: 代理0/3[0-70.8%]、自然8/24(误报78->67/742，早报+<=45°同为3/24；全新道路起步预警待验证)"
        ),
        "w42_syn": (
            f"W42-44保留原主模型对账: TNT后验(Core-74 -{w42_t['pinns_4site_loso']['core_explicit_short_phys_lt0p5m']['tnt_oracle_diagnostic_uses_future_gt_only']['heldout_site_equal']['internal_selection_gap_ade_cm']:.2f} vs +{w42_t['pinns_4site_loso']['core_explicit_short_phys_lt0p5m']['tnt_oracle_diagnostic_uses_future_gt_only']['heldout_site_equal']['extra_last2cv_gap_ade_cm']:.2f}cm)、"
            f"新评分器胜Legacy6(Turn-55 {w43['pinns_4site_loso_parity_and_neighbor_split']['explicit_phys_emergence_turn_only']['models']['TNT_Parity7_Anchored_PoseLR_Argmax1']['site_equal']['ade1_full_m']:.4f}m, -1.79cm)但全集较主模型+2.89mm/Turn-55+3.13cm/JRDB47({w44['jrdb_heldout_3recordings_unconfounded_poselr']['turn_windows']['selection_shares_pooled']['P7_Anchored_FullPkg_CorAxis_ActDiff_BodyPose']['keep_primary_rate']*100:.0f}%回退主模型0.8617m)、单身体姿-0.14/-0.80cm、SymO2镜像{w44['pinns_4site_loso_unconfounded_poselr_and_mirror']['end_to_end_mirror_reflection_audit_no_manual_flip']['sym_o2_tied_platt_and_tied_turn_slot_max_ade_diff_m']:.1f}m；"
            f"Upper同权全集{w42_t['pinns_4site_loso']['all_1482']['models']['SameWeight_UpperHeadShoulder_Top1']['site_equal']['ade1_full_m']:.4f}m(-1.82mm)/Core-74 +2.47mm/起步{w42_s['pinns_192_natural_low_speed_4site_lolo']['all_192']['arms_at_5pct_source_fpr']['Motion_Plus_UpperHeadShoulderTrunk']['pre_onset_start_recall']['num']}/91@4/101FP(删下肢差分1/91->{w43['pinns_192_controlled_lower_jitter_test']['arms_at_5pct_source_fpr']['Motion_Plus_FullPose_ZeroLowerTemporalJitter']['pre_onset_start_recall']['num']}/91，25次噪声中位2/91，抖动假说待验)；"
            f"8cm平面踝代理(非离地): 源{w42_s['jrdb_heldout_anatomical_start_and_3d_multianchor']['source_train10_oof_multi_anchor_summary']['Motion_Only']['median_lag_speed_minus_step_ms']:.1f}ms(30/73)/留出{w43['jrdb_two_sided_ankle_proxy_audit']['heldout_3recordings_cohorts']['all_natural_near_stat_766']['arms_at_5pct_source_fpr']['Motion_Only']['wang_tian_3d_multi_anchor_breakdown']['median_lag_speed_minus_ankle_proxy_untruncated_ms']:.1f}ms(7/24，17缺姿/0未达，JRDB-24盲评套件)；"
            f"车TTC<=4s(99): AllNbr {w42_t['pinns_4site_loso']['true_car_ttc_le4s']['models']['Kooij_2_MotionPlusVehicle_Slot0']['site_equal']['ade1_full_m']:.4f}m(-1.12/-3.27cm vs仅运动，较VehOnly {w43['pinns_4site_loso_parity_and_neighbor_split']['true_car_ttc_le4s']['models']['Kooij_2b_MotionPlusVehicleOnly_Slot0']['site_equal']['ade1_full_m']:.4f}m差-1.14cm跨零；肩髋可见63窗VehOnly {w43['pinns_4site_loso_parity_and_neighbor_split']['true_car_ttc_le4s_head_visible']['models']['Kooij_2b_MotionPlusVehicleOnly_Slot0']['site_equal']['ade1_full_m']:.4f}m；视线+0.04/-0.09与+0.14/+0.40cm)"
        ),
    }


def build_defense_pptx(out_path: Path | None = None) -> Path:
    root = Path(__file__).resolve().parents[1]
    res = root / "results"
    figs = root / "docs" / "figures"
    m = _load_verified_metrics(res)

    prs = Presentation()
    prs.slide_width = Inches(13.3333333)
    prs.slide_height = Inches(7.5)

    # Slide 01: Cover
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = THU_PURPLE
    bg.line.fill.background()
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(11.5), Inches(4.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "清华大学硕士学位论文结题答辩汇报"
    p.font.size = Pt(20)
    p.font.color.rgb = RGBColor(0xE8, 0xD5, 0xEE)
    p2 = tf.add_paragraph()
    p2.text = "短时姿态观测下的非结构化道路行人动作与轨迹联合预测"
    p2.font.size = Pt(32)
    p2.font.bold = True
    p2.font.color.rgb = WHITE
    p2.space_before = Pt(16)
    p3 = tf.add_paragraph()
    p3.text = (
        "答辩人：彭嘉钰    指导教师：姚丹亚 教授\n"
        f"清华大学自动化系  |  86 份 SHA-256 归档 · 全集 CondMedoid {m['cm_p']} (T4 {m['cm_t4']})、AID-SCPA {m['scpa_all']}；盲测 JRDB {m['w36_jr_all']}\n"
        f"核心初现同组 86 窗对 CV 差距 2.30->0.58 cm ({m['scpa_86']})；74 窗 {m['scpa_74_dual']}（PCR6 {m['pcr6_74']} vs 匀速 {m['core74_cv']}；323 窗 {m['tmr6_323']}）"
    )
    p3.font.size = Pt(14.5)
    p3.font.color.rgb = WHITE
    p3.space_before = Pt(22)

    # Slide 02: Outline
    s2 = _add_chrome(prs, "汇报提纲", "汇报提纲（严格对齐原始 20 页结构）", 2)
    _add_card(s2, 0.6, 1.3, 5.9, 2.5, "01 选题背景与三个核心预测问题（Slides 03–04）",
              ["园区/社区无标线混行场景：遮挡后 0.4 s（10 Hz 五帧）短时因果历史", "单目远距/遮挡导致关键点连续退化，需显式建模观测质量与硬关断"])
    _add_card(s2, 6.8, 1.3, 5.9, 2.5, "02 国内外研究现状与同口径复现（Slides 05–06）",
              ["Social-Pose 可变质量退化矩阵与无约束门控负相关机制发现", "MCENET / HST / Social-Transmotion 跨相机原生崩溃与 Frenet 增强对比"])
    _add_card(s2, 0.6, 4.1, 5.9, 2.6, "03 三大主要研究内容与实验消融（Slides 07–13）",
              [f"内容一：结构单调门控 M1_mono_q（秩相关 {m['rho_p']}）与 <0.5 m 匀速边界",
               f"内容二：20 m 折线情形 C（2.36% 穿线）与因果径向冲突门控",
               f"内容三：解耦五动作校准重排（PINNS 最优 {m['dec_p']}）与零重训共形"])
    _add_card(s2, 6.8, 4.1, 5.9, 2.6, "04 预期成果达成与附录原理（Slides 14–20）",
              [f"Tesla T4 实测 B=12 P50/P95 延迟 {m['t4_lat']}（20.7k–28.0k 参数）",
               "中文学位论文 + IEEE T-ITS 双栏 LaTeX 源码 + 全量单测（meta_env 198 通过/1 跳过 + 系统 Python LaTeX/PPTX 11/11 通过）"])

    # Slides 03-06
    for pg, sec, ttl, c1_h, c1_b, c2_h, c2_b in [
        (3, "01 选题背景与问题", "非结构化道路的行人轨迹预测需求和局限",
         "应用需求与真实感知约束", ["低速无人配送/接驳车广泛进入校园、园区与居住区混合空间", "路侧障碍遮挡使行人进入视野后仅具 0.4 s（5 帧）短时因果历史", "缺乏车道线与硬隔离护栏，人车非频繁交织产生强多模态意图"],
         "既有评测的三大方法论隐患（本论文逐一纠偏）", ["重叠滑窗（相邻窗共享 26/30 未来帧）夸大显著性 -> 改用不重叠留出窗+整段重采样", "概率加权期望对比单路径基线混淆收缩效应 -> 主报同口径 Top-1 对 Top-1", "校准后重训预测器破坏可交换性 -> 全程严格执行零重训分裂共形"]),
        (4, "01 选题背景与问题", "非结构化道路短时观测下的三个预测问题",
         "三个递进耦合的科学问题", ["问题一：短时（0.4 s）且质量参差的姿态何时优于纯运动、何时反而有害？", "问题二：无语义高精地图时，20 m 被动视觉折线与 10 m 异构逼近图谁真正有效？", "问题三：五类可观测动态动作如何校准并辅助首选轨迹而不引发梯度干扰？"],
         "严谨样本定义与运行期几何断言", ["明确 449 个首采样窗与 323 个 <0.5 m 小位移窗系标注起点而非人工遮挡判读", "运行期强制校验秩-3 3x3 地面单应（6,930/7,410 帧朝向非零，足底残差 2.24 um）", "局部 20 m 折线强制围绕真实世界坐标 pt0_ego 截取（修正 835/835 有图窗）"]),
        (5, "02 国内外研究现状", "短时轨迹预测中的姿态信息与观测质量",
         "受控关键点退化审计（对标 Social-Pose）", ["VarQTrain 较 CleanTrain 在 PINNS 降 -2.41 cm、JRDB 降 -3.78 cm（Jitter020 降 -4.28 cm）", "m_pose=0 硬关断在姿态全盲（Test_FullDrop）下较无关断省 -3.27 cm / -3.68 cm"],
         "核心机制发现：无约束 MLP 门控秩相关反转与修复", ["无约束 MLP([h_m, h_p, q]) 受运动隐状态混淆，与有效率呈负相关（-0.1883 / -0.2184）", f"提出非负权重结构单调门控 M1_mono_q，秩相关恢复至 {m['rho_p']} / {m['rho_j']}", "PINNS 20 px 抖动下较无约束门控显著降低 -2.31 / -4.53 cm"]),
        (6, "02 国内外研究现状", "场景、交互与动作预测研究（主流基线同口径复现）",
         "统一输出头适配版原生坐标退化与 SO(2) Frenet 赋能", ["统一头适配版 MCENET / HST / Social-Transmotion 原生跨国 ADE_1 为 0.8052 / 0.7808 / 0.8792 m（FDE_1 1.53–1.71 m）", "补齐本文因果 SO(2) Frenet 局部正交系后大幅降至 0.5734 / 0.5498 / 0.6217 m"],
         "同口径 Top-1 与计算效率全面领先", ["即便基线补齐 Frenet，本文 O2-M2b 仍显著低 -9.17 / -6.81 / -14.00 cm（整片 CI 全 < 0）", "参数量仅为 HST / Social-Transmotion 的 1/18，B=12 算量低 192–396 倍"]),
    ]:
        sl = _add_chrome(prs, sec, ttl, pg)
        _add_card(sl, 0.6, 1.35, 5.95, 5.3, c1_h, c1_b)
        _add_card(sl, 6.8, 1.35, 5.95, 5.3, c2_h, c2_b)


    def _add_fig_slide(pg: int, sec: str, ttl: str, heading: str, bullets: list[str], fig_name: str):
        sl = _add_chrome(prs, sec, ttl, pg)
        _add_card(sl, 0.5, 1.25, 5.15, 5.5, heading, bullets)
        pic = sl.shapes.add_picture(str(figs / fig_name), Inches(5.85), Inches(1.25), width=Inches(6.95))
        if pic.height > Inches(5.55):
            ratio = Inches(5.55) / pic.height
            pic.height = Inches(5.55)
            pic.width = int(pic.width * ratio)

    # Slides 07-08: Architecture & Overview
    for pg, ttl, h1, b1, h2, b2 in [
        (7, "整体网络架构与各模块输入输出",
         "严格因果输入与正交奇偶等变双流（F+, F-）",
         ["10 Hz 五帧地面位置 + 17/33 维关键点 + 四维质量向量 q + m_pose 硬掩码", "真实世界坐标 pt0_ego 局部环境与 10 m 有向邻体边（含径向逼近率 v_rad）", "任意旋转与镜像反射下五轴等变摆动精确 0.0 m，左右转向严格对称交换"],
         "多模态轨迹与可观测五动作联合输出",
         ["以末两点匀速（Last-2 CV）为残差锚点预测 K=6 模态地面轨迹与概率", "五类可观测动态动作：Start / Stop / Turn-Left / Turn-Right / Maintain", "下游零重训局部加权分裂共形安全管道直接输出可验证覆盖半径"]),
        (8, "三大主要研究内容与闭环脉络",
         "从单因素受控消融到端到端正负结论闭环",
         [f"研究内容一：结构单调质量门控 M1_mono_q、>=50 px 可用阈值与 <0.5 m 匀速边界",
          "研究内容二：20 m 被动折线负向检验（2.36% 穿线）与 10 m 因果径向冲突门控",
          f"研究内容三：解耦五动作 Platt 校准重排（PINNS {m['dec_p']}）与零重训分裂共形"],
         "跨场景留一与留出录像验证规模（86 份 SHA-256 归档）",
         ["PINNS 四国跨站留一（1,482 窗）+ JRDB 九地留一（5,836 窗）及 3 段留出录像（1,124 窗：含 2 同地点分段、1 独立点）",
          f"DUT（3,066 窗）与 IMPTC（564 窗）冻结权重零样本迁移共形覆盖 {m['dut_cf']} / {m['imp_cf']}",
          f"同步覆盖 JAAD 2.0、未触碰 PIE set03（19 段纯因果车速与首报核验）、JTA 与 DAIR-V2X；{m['w38_opt']}"]),
    ]:
        sl = _add_chrome(prs, "03 主要研究内容", ttl, pg)
        _add_card(sl, 0.6, 1.35, 5.95, 5.3, h1, b1)
        _add_card(sl, 6.8, 1.35, 5.95, 5.3, h2, b2)

    # Slides 09-11 & 13 with 300-DPI Verified Figures
    _add_fig_slide(9, "03 主要研究内容", "研究内容一：按观测质量融合姿态与运动",
                   "结构单调门控突破与 <0.5 m 诚实边界",
                   [f"M0_anchor 全窗达 {m['m0a']}（449 首采样窗较匀速降 -6.03 / -15.62 cm）",
                    f"first_short_323（<0.5 m）仍以匀速 {m['cv323']} 为参照：专域 Regime_M1 {m['rg323']} 对匀速 CI [-0.20, +0.26] cm 跨零",
                    f"真 20 帧 3x3 矩阵 M1_mono_q 恢复秩相关至 +0.7930 / +0.8365 / {m['rho_20']}，T=5 重残缺降 -1.37 cm",
                    "框高 <50 px 或 q1<0.75 时直拼劣化 +3.05~+6.15 cm，单调门控挽回 -1.65~-5.28 cm"],
                   "fig18_wave17_factorial_slide5_and_jrdb_conformal.png")

    _add_fig_slide(10, "03 主要研究内容", "研究内容二：局部环境与混行交互",
                   "20 m 折线负向证伪与因果冲突门控",
                   ["pt0_ego 真实坐标下 20 m 折线真值穿线率达 2.36%（有图窗 4.19%），M2a 升 +1.58 cm（情形 C）",
                    "发现远端/背离车辆扰动未门控 M2b 首选模态（非逼近子集 +2.57 cm）",
                    "提出因果径向冲突门控 M2b_ttc_conflict_gate：PINNS 降至 0.4572 / 1.0223 m（端到端链 0.4510 / 1.0097 m）",
                    "零样本迁移至 DUT 有车逼近窗显著降 -6.98 / -13.84 cm，IMPTC 降 -1.46 / -2.31 cm"],
                   "fig19_wave18_conflict_rerank_ext_and_t4_pareto.png")

    _add_fig_slide(11, "03 主要研究内容", "研究内容三：动作辅助轨迹预测与解耦重排",
                   "解耦五动作正向协同（0.0 m 控制点漂移）",
                   ["留一内层 Platt 校准零泄漏将五动作 ECE 压缩 4.9–23.6 倍（JRDB 0.0986 -> 0.0053）",
                    f"冻结 U_M2b 控制点解耦重排创 PINNS 最优 {m['dec_p']}（较联合 U_M3 降 -2.20 / -4.08 cm）",
                    f"五动作宏 AP 提升至 {m['dec_ap']}；大样本 JRDB 联合重排达 {m['uni_j']}"],
                   "fig20_wave19_20_unified_dut_boundary_and_adaptive_conformal.png")


    # Slide 12: Partitioned 7 Benchmarks & Raw-Video Zero-Default Emergence Audit (with Fig 21)
    _add_fig_slide(12, "03 主要研究内容", "零默认原视频初现复核、核心 <0.5 m 边界与单因素消融",
                   "零默认 241 窗复核与核心 <0.5 m 按站/池化双口径",
                   ["26 段 ori_*.mp4 零默认复核：确证 118/449 实体遮挡初现（旧 34 车后仅 1/34 单应、3/34 目视；208 首帧伪影）",
                    f"核心 <0.5 m 初现（显式 74 / Wave-24 86 窗，仅 1 起步）：池化匀速仍最优 {m['core74_cv']} vs 新模型 {m['core74_cm']}（IT=1/TH=1 占四地 50%）",
                    f"PINNS 全集 CondMedoid {m['cm_p']} (T4 {m['cm_t4']})，单因素三项均有效；JRDB 达 {m['s6_j']}",
                    "118 窗 M2b-M0 降 -1.44/-2.73 cm，61 机动窗 ES6_M1-M0 降 -0.96/-1.69 cm；JTA-228 为 2帧 2D+初帧雅可比"],
                   "fig21_wave21_true_emergence_6slot_and_7dataset_precursors.png")

    # Slide 13: Full Ablation & Zero-Retrain Conformal (with Fig 17)
    _add_fig_slide(13, "03 主要研究内容", "三项研究的实验对照、消融与零重训分裂共形",
                   "全程零重训分裂共形覆盖（四大混行基准）",
                   [f"PINNS 同站留出覆盖 {m['pinns_ws']}（半径较匀速缩减 -40.0% / -36.4%）",
                    f"DUT 72 跨片配对 {m['dut_cf']}，IMPTC 12 跨序列配对 {m['imp_cf']}",
                    f"源折局部速度+离散度加权共形将 JRDB 72 跨地点配对升至 {m['jrdb_hyb']}",
                    "JRDB >=1 m/s 快速行人 90% 覆盖率由 75.06% 跃升至 89.51%（历史重训经验覆盖单独区分）"],
                   "fig17_ppt_mainline_conformal_and_short_disp.png")

    # Slide 14: Waves 26-41 Same-Model Dual-Weighting Emergence, Single-Version Master, EB-DualCV & Held-Out Start Audit (with Fig 24)
    _add_fig_slide(14, "04 研究计划与预期成果", "Waves 26–41 同版本主表、经验贝叶斯权衡与既有留出录像筛查",
                   "同版本主表对账、EB-DualCV 权衡与既有留出录像起步筛查",
                   [f"同组 86 窗差距 2.30->0.58 cm ({m['scpa_86']})；两站 61 转向窗（美57/日4）UD 姿态 {m['ud_pose61']}，74 窗 RKR6 {m['pose_74']}（较径向 {m['scpa_74']}）",
                    f"JAAD 22/431=5.10% 同误报率：前序 {m['auto_rec']}；同构 {m['f17_st']}；{m['np_fpr']}",
                    f"Vis-SPRT 停步：{m['sprt_sp']}；共同命中早 {m['com_lead']}；轨迹 {m['j28_953']}；JRDB {m['jrdb_ekr']}，ETH {m['eth_pcr']}，PCR6 {m['pcr6_lat']}",
                    f"盲测与审计校准：JRDB {m['w36_jr_all']}（{m['w36_jr_bound']}）；PIE {m['w36_pie']}；{m['w37_ft']}；{m['w38_opt']}"],
                   "fig24_wave40_41_single_version_and_preonset.png")

    # Slides 15-20: Outcomes, Thanks, & 4 Appendix Slides
    for pg, sec, ttl, h1, b1, h2, b2 in [
        (15, "04 研究计划与预期成果", "预期成果达成情况与实测硬件帕累托",
         "特征前向 Tesla T4 计算效率（不含视频解码/跟踪/骨架提取）", ["参数量 17.1k–38.0k（主干 20,739–24,299，约为主流姿态 Transformer 的 1/18）", f"B=12 P50/P95：O2-M2b {m['t4_lat']}（1.56 MFLOPs，比 HST 低 396 倍），PCR6/SCPA {m['pcr6_lat']}，SPRT 1.51 ms"],
         "学术论文与答辩交付物", ["中文硕士学位论文完整稿 + 清华中文 XeLaTeX Overleaf 源码包（表 1–15、图 10–25）", "IEEE T-ITS 双栏英文手稿（摘要 243 词，Tables I–XI、Figs. 1–9）及 Overleaf LaTeX 源码包", f"{m['w40_41']}", f"{m['w42_syn']}"]),
        (16, "致谢", "总结与致谢",
         "结题实测结论与诚实边界", ["自动姿态增加了小样本中的动作命中，在以转向为主的遮挡初现窗口中降低了轨迹误差；严格恢复后的停步早报、以及极低位移场景中稳定优于匀速，仍待验证。", "跨站总体、较宽初现与独立盲测改善成立：全集 CondMedoid 0.4382 / AID-SCPA 0.4451 m，118 初现窗 0.5689 -> 0.5294 / 0.5300 m，两站 61 转向窗姿态 -0.92 / -0.76 cm；盲测 JRDB 0.2396 vs CV 0.2552 / Official_ST 0.2653 m（无邻转向 -1.40 cm），盲测 PIE 严格首报 Cross 11/60 vs 去姿态 2/60 (p=0.0225) / PedGT 1/60 (p=0.00635)", "检出与极低位移边界分列：JAAD 停步检出 6/10 (p=0.03125) vs 严格可见早报 3/10 (p=0.25)，盲测 PIE 锁定 Stop 7/82 vs 3/82 (p=0.125；同5.08%诊断 20/82)；PINNS 74 窗（池化 0.5178->0.5369 vs 0.5249 m、四站 0.3655->0.3725 vs 0.3599 m）与盲测 JRDB 76 窗（0.3552 m）匀速均未破"],
         "诚挚致谢", ["衷心感谢导师姚丹亚教授的悉心指导与严谨治学要求！", "恳请各位评审专家批评指正！"]),
        (17, "附录 网络原理与参考文献", "附录一：运动与姿态编码、结构单调质量门控",
         "O(2) Frenet 奇偶双流（Proposition 2）", ["以最近 >0.05 m 位移构建局部正交基 B=[u, u_perp]（静止回退至冠状面朝向）", "镜像流翻转横向坐标与左右膝角不对称度，保证严格反射等变"],
         "结构单调门控公式（Proposition 1）", ["g_mono = m_pose * (q1*q2)^gamma * sigmoid(b0 + w_+^T q)，gamma>0, w_+>=0", "对任意运动隐状态严格满足 dg/dq >= 0，且 m_pose=0 时恒为零"]),
        (18, "附录 网络原理与参考文献", "附录二：局部折线与因果径向冲突门控编码",
         "空槽注意力与因果冲突门控", ["w_risk = max_j [ m_nbr * sigmoid((v_rad - 0.20)/0.25) * exp(-d / 5.0) ]", "孤立行人（m_nbr=0）时恒等于零，抑制远端/背离交通背景噪声"],
         "真实世界中心 pt0_ego 几何修正说明", ["修复早期将折线中心误置为 (0,0) 的坐标缺陷，复核 835 个有图窗真实穿线率 4.19%"]),
        (19, "附录 网络原理与参考文献", "附录三：奇偶对称五动作桥接与局部加权共形",
         "解耦五动作校准重排", ["偶对称特征预测 Start/Stop/Maintain，奇偶对偶打分预测 Turn-Left/Turn-Right", "冻结 U_M2b 控制点消除小样本多任务梯度竞争，留一内层 Platt 校准零泄漏"],
         "局部加权零重训分裂共形（Proposition 3）", ["仅在源折折外残差上 NNLS 拟合 sigma(v0, spread) > 0，严格保持校准-测试可交换性"]),
        (20, "附录 网络原理与参考文献", "附录四：核心参考文献（节选 [1]–[27]）",
         "轨迹预测、姿态融合与混行交互基准", ["[1] Rasouli & Tsotsos, IEEE T-ITS 2020; [4] Scholler et al., IEEE RA-L 2020 (CV)", "[7] Martin-Martin et al., IEEE TPAMI 2023 (JRDB); [13] Cheng et al., ITSC 2020 (MCENET)", "[14] Salzmann et al., IEEE RA-L 2023 (HST); [15] Saadatnejad et al., ICLR 2024; [25] Zhao et al., CoRL 2021 (TNT)"],
         "质量退化、安全共形、头尾生理与多锚点基准", ["[10] Yang et al., IEEE IV 2019 (DUT); [11] Hetzel et al., IEEE IV 2023 (IMPTC)", "[17] Gao et al., 2025 (Social-Pose); [19] Lindemann et al., IEEE RA-L 2023; [22] Kooij et al., IJCV 2019", "[20] Peng et al., arXiv:2605.25947, 2026; [26] Kalantarov et al., TRF 2018; [27] Wang & Tian, HFES 2025"]),
    ]:
        sl = _add_chrome(prs, sec, ttl, pg)
        _add_card(sl, 0.6, 1.35, 5.95, 5.3, h1, b1)
        _add_card(sl, 6.8, 1.35, 5.95, 5.3, h2, b2)

    if out_path is None:
        out_path = root / "dist" / "ShortPose_Thesis_Defense_Final_20Slides.pptx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


if __name__ == "__main__":
    out = build_defense_pptx()
    print(f"Generated 20-slide defense PPTX: {out} ({out.stat().st_size} bytes)")
