"""Generate 300-DPI 4-panel master figure for Waves 40-41 (Single-Version, Core-74 Per-Site, EB-DualCV, & Held-Out Start Screening)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _plot_panel_a_single_version(ax: plt.Axes, w40: dict) -> None:
    p = w40["pinns_4site_loso_single_version_and_selector"]["strata"]
    j = w40["jrdb_untouched_blind_single_version_and_selector"]["strata"]
    n_car = int(p["true_car_ttc_le4s"]["n_windows"])
    n_cmp = int(p["composite_neighbor_closing_ge0p08"]["n_windows"])
    rows = [
        ("PINNS All (1,482)", p["all_1482"]["paired_ci"]["primary_top1_minus_last2_cv"]["group_equal"]),
        ("PINNS Emerg. (118)", p["explicit_phys_emergence_118"]["paired_ci"]["primary_top1_minus_last2_cv"]["group_equal"]),
        ("PINNS Turn (55)", p["explicit_phys_emergence_turn_only"]["paired_ci"]["primary_top1_minus_last2_cv"]["group_equal"]),
        (f"PINNS Car TTC<=4s ({n_car})", p["true_car_ttc_le4s"]["paired_ci"]["primary_top1_minus_last2_cv"]["group_equal"]),
        (f"PINNS Closing s>=.08 ({n_cmp})", p["composite_neighbor_closing_ge0p08"]["paired_ci"]["primary_top1_minus_last2_cv"]["group_equal"]),
        ("PINNS Core-74 (<0.5m)", p["core_explicit_short_phys_lt0p5m"]["paired_ci"]["primary_top1_minus_last2_cv"]["group_equal"]),
        ("Held-Out JRDB All (1,124)", j["all_blind_windows"]["paired_ci"]["primary_top1_minus_last2_cv"]["scene_equal"]),
        ("Held-Out JRDB <0.5m (76)", j["blind_deocc_lowdisp_lt0p5m"]["paired_ci"]["primary_top1_minus_last2_cv"]["scene_equal"]),
    ]
    labels = [r[0] for r in rows][::-1]
    means = [float(r[1]["mean"]["ade_m"]) * 100.0 for r in rows][::-1]
    los = [float(r[1]["ci95"]["ade_m"][0]) * 100.0 for r in rows][::-1]
    his = [float(r[1]["ci95"]["ade_m"][1]) * 100.0 for r in rows][::-1]
    ys = np.arange(len(labels))

    ax.axvline(0.0, color="#555555", linestyle="--", linewidth=1.0)
    for y, m, lo, hi in zip(ys, means, los, his):
        col = "#1b7837" if m < 0 else "#c51b7d"
        ax.plot([lo, hi], [y, y], color=col, linewidth=2.2, zorder=2)
        ax.scatter([m], [y], color=col, s=36, zorder=3)
        off = -0.25 if m < -6.0 else 0.35
        ax.text(m + off, y + 0.18, f"{m:+.2f} cm", fontsize=7.4, color=col, ha="left" if off > 0 else "right")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Paired ADE Difference vs. Last-2 CV (cm, <0 Wins)")
    ax.set_title("(a) Single Frozen Model (RIMM-SCPA Top-1): Wins vs. Losses", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)


def _plot_panel_b_core74_sites(ax: plt.Axes, w40: dict, w41: dict) -> None:
    c74 = w40["pinns_4site_loso_single_version_and_selector"]["strata"]["core_explicit_short_phys_lt0p5m"]
    c74_eb = w41["pinns_4site_loso_eb_shrinkage"]["core_explicit_short_phys_lt0p5m"]
    ps = c74["per_site_breakdown"]
    site_keys = ["america_crossroad", "japan_crossroad", "italy_park", "thailand_street"]
    short_lbl = ["USA\n(n=49)", "Japan\n(n=23)", "Italy\n(n=1)", "Thailand\n(n=1)", "2-Site\n(US+JP)", "4-Site\nEqual", "Window\nPooled"]

    l2_vals = [ps[k]["models"]["Last2_CV"]["ade1_full_m"] for k in site_keys] + [
        c74["models_sites_ge4_equal"]["Last2_CV"]["ade1_full_m"],
        c74["models_group_equal"]["Last2_CV"]["ade1_full_m"],
        c74["models_pooled_window_weighted"]["Last2_CV"]["ade1_full_m"],
    ]
    top1_vals = [ps[k]["models"]["Primary_Top1_CondMedoid"]["ade1_full_m"] for k in site_keys] + [
        c74["models_sites_ge4_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"],
        c74["models_group_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"],
        c74["models_pooled_window_weighted"]["Primary_Top1_CondMedoid"]["ade1_full_m"],
    ]
    sel_vals = [ps[k]["models"]["Selector_5Frame_Last2CV"]["ade1_full_m"] for k in site_keys] + [
        c74["models_sites_ge4_equal"]["Selector_5Frame_Last2CV"]["ade1_full_m"],
        c74["models_group_equal"]["Selector_5Frame_Last2CV"]["ade1_full_m"],
        c74["models_pooled_window_weighted"]["Selector_5Frame_Last2CV"]["ade1_full_m"],
    ]
    eb_vals = [np.nan, np.nan, np.nan, np.nan, np.nan,
               c74_eb["models_group_equal"]["EB_DualCV_Top1"]["ade1_full_m"],
               c74_eb["models_pooled_window_weighted"]["EB_DualCV_Top1"]["ade1_full_m"]]

    x = np.arange(len(short_lbl))
    w = 0.25
    ax.bar(x - w, l2_vals, width=w, label="Last-2 CV", color="#4d4d4d", alpha=0.88)
    ax.bar(x, top1_vals, width=w, label="Primary Top-1", color="#d95f02", alpha=0.88)
    ax.bar(x + w, sel_vals, width=w, label="5-Frame Selector", color="#2b8cbe", alpha=0.90)
    ax.scatter([5 + w, 6 + w], [eb_vals[5], eb_vals[6]], color="#1b7837", marker="D", s=34, zorder=5, label="EB-DualCV (W41)")
    ax.axvline(3.5, color="#888888", linestyle=":", linewidth=1.0, ymax=0.82)
    ax.set_ylim(0.0, 0.86)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl)
    ax.set_ylabel("3.0 s ADE_1 (m)")
    ax.set_title("(b) PINNS Core-74 Per-Site (49/23/1/1) & Weighting Regimes", fontweight="bold")
    ax.legend(loc="upper right", frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.25)


def _plot_panel_c_selector_and_eb(ax: plt.Axes, w40: dict, w41: dict) -> None:
    p40 = w40["pinns_4site_loso_single_version_and_selector"]["strata"]
    j40 = w40["jrdb_untouched_blind_single_version_and_selector"]["strata"]
    p41 = w41["pinns_4site_loso_eb_shrinkage"]
    j41 = w41["jrdb_untouched_blind_eb_shrinkage"]["strata"]

    cats = ["PINNS\nCore-74", "Held-Out JRDB\n<0.5m (76)", "PINNS\nEmerg-118", "PINNS\nTurn-55", "Held-Out JRDB\nTurn-47"]
    d_w40 = [
        (p40["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"] - p40["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (j40["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"] - j40["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (p40["explicit_phys_emergence_118"]["models_group_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"] - p40["explicit_phys_emergence_118"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (p40["explicit_phys_emergence_turn_only"]["models_group_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"] - p40["explicit_phys_emergence_turn_only"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (j40["blind_turn_active_maneuvers"]["models_scene_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"] - j40["blind_turn_active_maneuvers"]["models_scene_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
    ]
    d_sel = [
        (p40["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["Selector_5Frame_Last2CV"]["ade1_full_m"] - p40["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (j40["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["Selector_5Frame_Last2CV"]["ade1_full_m"] - j40["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (p40["explicit_phys_emergence_118"]["models_group_equal"]["Selector_5Frame_Last2CV"]["ade1_full_m"] - p40["explicit_phys_emergence_118"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (p40["explicit_phys_emergence_turn_only"]["models_group_equal"]["Selector_5Frame_Last2CV"]["ade1_full_m"] - p40["explicit_phys_emergence_turn_only"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (j40["blind_turn_active_maneuvers"]["models_scene_equal"]["Selector_5Frame_Last2CV"]["ade1_full_m"] - j40["blind_turn_active_maneuvers"]["models_scene_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
    ]
    d_w41_base = [
        (p41["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"] - p41["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (j41["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"] - j41["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (p41["explicit_phys_emergence_118"]["models_group_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"] - p41["explicit_phys_emergence_118"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (p41["explicit_phys_emergence_turn_only"]["models_group_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"] - p41["explicit_phys_emergence_turn_only"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (j41["blind_turn_active_maneuvers"]["models_scene_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"] - j41["blind_turn_active_maneuvers"]["models_scene_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
    ]
    d_eb = [
        (p41["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["EB_DualCV_Top1"]["ade1_full_m"] - p41["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (j41["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["EB_DualCV_Top1"]["ade1_full_m"] - j41["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (p41["explicit_phys_emergence_118"]["models_group_equal"]["EB_DualCV_Top1"]["ade1_full_m"] - p41["explicit_phys_emergence_118"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (p41["explicit_phys_emergence_turn_only"]["models_group_equal"]["EB_DualCV_Top1"]["ade1_full_m"] - p41["explicit_phys_emergence_turn_only"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
        (j41["blind_turn_active_maneuvers"]["models_scene_equal"]["EB_DualCV_Top1"]["ade1_full_m"] - j41["blind_turn_active_maneuvers"]["models_scene_equal"]["Last2_CV"]["ade1_full_m"]) * 100,
    ]
    x = np.arange(len(cats))
    w = 0.20
    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0)
    ax.bar(x - 1.5 * w, d_w40, width=w, label="W40 Primary Top-1", color="#d95f02", alpha=0.88)
    ax.bar(x - 0.5 * w, d_sel, width=w, label="5-Frame Selector (W40)", color="#2b8cbe", alpha=0.90)
    ax.bar(x + 0.5 * w, d_w41_base, width=w, label="W41 Same-Run Top-1", color="#e6ab02", alpha=0.88)
    ax.bar(x + 1.5 * w, d_eb, width=w, label="EB-DualCV (W41)", color="#1b7837", alpha=0.90)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("ADE Diff vs. Last-2 CV (cm, <0 Wins)")
    ax.set_title("(c) Selective CV Retention: 5-Frame Selector & Same-Run EB-DualCV", fontweight="bold")
    ax.legend(loc="lower left", frameon=False, fontsize=7.0)
    ax.grid(axis="y", alpha=0.25)


def _plot_panel_d_new_site_preonset(ax: plt.Axes, ns: dict) -> None:
    sec = ns["jrdb_eye_level_3d_pose_new_sites"]["blind_new_sites3_end_to_end_results"]["secondary_natural_near_stationary_all"]["fpr_05pct"]
    pri = ns["jrdb_eye_level_3d_pose_new_sites"]["blind_new_sites3_end_to_end_results"]["primary_post_occlusion_near_stationary"]["fpr_05pct"]
    m_sec = sec["motion_baseline_with_slope_dir"]
    p_sec = sec["pose5f_model_with_pose_equiv_dir"]
    p_pri = pri["pose5f_model_with_pose_equiv_dir"]

    cats = [
        "Non-Starter\nFPR (742)",
        "Pre-Onset\nRecall (24)",
        "Cond. Dir\n<=45° (24)",
        "Joint Early &\n<=45° (24)",
        "Proxy Emerg.\nEarly&<=45° (3)",
    ]
    mot_v = [
        m_sec["non_starter_false_alarm_rate"]["rate"] * 100.0,
        m_sec["pre_onset_start_recall"]["rate"] * 100.0,
        m_sec["direction_only_on_measurable_starts"]["within_45deg_over_measurable"]["rate"] * 100.0,
        m_sec["joint_pre_onset_and_within_45deg_over_all_starts"]["rate"] * 100.0,
        pri["motion_baseline_with_slope_dir"]["joint_pre_onset_and_within_45deg_over_all_starts"]["rate"] * 100.0,
    ]
    pos_v = [
        p_sec["non_starter_false_alarm_rate"]["rate"] * 100.0,
        p_sec["pre_onset_start_recall"]["rate"] * 100.0,
        p_sec["direction_only_on_measurable_starts"]["within_45deg_over_measurable"]["rate"] * 100.0,
        p_sec["joint_pre_onset_and_within_45deg_over_all_starts"]["rate"] * 100.0,
        p_pri["joint_pre_onset_and_within_45deg_over_all_starts"]["rate"] * 100.0,
    ]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, mot_v, width=w, label="Motion + 5pt Slope", color="#636363", alpha=0.88)
    b2 = ax.bar(x + w / 2, pos_v, width=w, label="Pose5F + O(2) Equiv Dir", color="#2b8cbe", alpha=0.92)
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_ylim(0, 50)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(d) Held-Out 3 JRDB Recs (2 Train-Site Overlap, 1 Distinct): Start + <=45°", fontweight="bold")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="y", alpha=0.25)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--w40-json", type=Path, default=Path("results/wave40_single_version_master_and_cv_selector_5seed_verified.json"))
    ap.add_argument("--w41-json", type=Path, default=Path("results/wave41_eb_consensus_and_dual_cv_5seed_verified.json"))
    ap.add_argument("--ns-json", type=Path, default=Path("results/wave40_new_site_preonset_screening_verified.json"))
    ap.add_argument("--out-png", type=Path, default=Path("docs/figures/fig24_wave40_41_single_version_and_preonset.png"))
    args = ap.parse_args()

    _setup_style()
    w40 = json.loads(args.w40_json.read_text(encoding="utf-8"))
    w41 = json.loads(args.w41_json.read_text(encoding="utf-8"))
    ns = json.loads(args.ns_json.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=300)
    _plot_panel_a_single_version(axes[0, 0], w40)
    _plot_panel_b_core74_sites(axes[0, 1], w40, w41)
    _plot_panel_c_selector_and_eb(axes[1, 0], w40, w41)
    _plot_panel_d_new_site_preonset(axes[1, 1], ns)
    fig.tight_layout(pad=1.6)
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out_png} ({args.out_png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
