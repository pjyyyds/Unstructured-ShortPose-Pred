"""Generate 300-DPI 4-panel master figure for Wave 42 (TNT Candidate Headroom & Scorer,
Kalantarov Cephalocaudal Body-Part Ablation, Wang-Tian Multi-Anchor Start Warning, & Kooij Car-Gaze).
"""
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
        "font.size": 8.4,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _plot_panel_a_tnt(ax: plt.Axes, w42_t: dict) -> None:
    p = w42_t["pinns_4site_loso"]
    j = w42_t["jrdb_heldout_3recordings"]["heldout_strata"]
    items = [
        ("PINNS Core-74\n(<0.5m)", p["core_explicit_short_phys_lt0p5m"], "site_equal", "heldout_site_equal"),
        ("PINNS Turn\n(n=55)", p["explicit_phys_emergence_turn_only"], "site_equal", "heldout_site_equal"),
        ("PINNS Car\nTTC<=4s (99)", p["true_car_ttc_le4s"], "site_equal", "heldout_site_equal"),
        ("JRDB Held-Out\n<0.5m (76)", j["true_emergence_lt0p5m"], "scene_equal", "scene_equal"),
    ]
    lbls = [it[0] for it in items]
    act = [it[1]["models"]["Primary_Top1_CondMedoid"][it[2]]["ade1_full_m"] for it in items]
    tnt6 = [it[1]["models"]["TNT_Scorer_6Slots_Argmax1"][it[2]]["ade1_full_m"] for it in items]
    tnt = [it[1]["models"]["TNT_Scorer_6SlotsPlusCV_Argmax1"][it[2]]["ade1_full_m"] for it in items]
    cv2 = [it[1]["models"]["Last2_CV"][it[2]]["ade1_full_m"] for it in items]
    o6 = [it[1]["tnt_oracle_diagnostic_uses_future_gt_only"][it[3]]["oracle_out_plus_adapted6"]["ade1_full_m"] for it in items]
    o6cv = [it[1]["tnt_oracle_diagnostic_uses_future_gt_only"][it[3]]["oracle_out_plus_adapted6_plus_last2cv"]["ade1_full_m"] for it in items]

    x = np.arange(len(lbls))
    w = 0.138
    ax.bar(x - 2.5 * w, cv2, width=w, label="Last-2 CV", color="#666666", alpha=0.88)
    ax.bar(x - 1.5 * w, act, width=w, label="Actual Top-1", color="#d95f02", alpha=0.90)
    ax.bar(x - 0.5 * w, tnt6, width=w, label="TNT 6-Slot (Argmax-1)", color="#6a51a3", alpha=0.90)
    ax.bar(x + 0.5 * w, tnt, width=w, label="TNT +CV (Argmax-1)", color="#1f78b4", alpha=0.92)
    ax.bar(x + 1.5 * w, o6, width=w, label="Oracle {Out U 6}*", color="#a6cee3", edgecolor="#1f78b4", hatch="//")
    ax.bar(x + 2.5 * w, o6cv, width=w, label="Oracle {+Last-2 CV}*", color="#b2df8a", edgecolor="#33a02c", hatch="\\\\")
    for i in range(len(x)):
        ax.text(x[i] + 1.5 * w, o6[i] + 0.016, f"{o6[i]:.3f}", ha="center", fontsize=6.2, color="#0b4f78", fontweight="bold")
        ax.text(x[i] + 2.5 * w, o6cv[i] + 0.058, f"{o6cv[i]:.3f}", ha="center", fontsize=6.1, color="#1b7837")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("3-s / 2.8-s ADE_1 (m, lower is better)")
    ax.set_ylim(0.0, max(cv2 + act) * 1.24)
    ax.set_title("(a) TNT 6-Slot Decomposition (*Oracle Uses GT) & Scorers", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.88)
    ax.grid(axis="y", alpha=0.25)


def _plot_panel_b_bodyparts_traj(ax: plt.Axes, w42_t: dict) -> None:
    p = w42_t["pinns_4site_loso"]
    j = w42_t["jrdb_heldout_3recordings"]["heldout_strata"]
    cohorts = [
        ("PINNS 118\nAll Emerg.", p["explicit_phys_emergence_118"], "site_equal"),
        ("PINNS 118\nUpClr/LoOcc", p.get("explicit_118_upper_clear_lower_occluded", p["explicit_phys_emergence_118"]), "pooled"),
        ("PINNS 118\nBoth Clear", p.get("explicit_118_upper_and_lower_clear", p["explicit_phys_emergence_118"]), "pooled"),
        ("PINNS All\n(1,482)", p["all_1482"], "site_equal"),
        ("JRDB Held-Out\n(1,124)", j["all_blind_1124"], "scene_equal"),
    ]
    lbls = [f"{c[0]}\n(n={c[1]['n_windows']})" if "UpClr" in c[0] or "Both" in c[0] else c[0] for c in cohorts]
    d_up, d_lo, d_fu = [], [], []
    for _, st, k in cohorts:
        m = st["models"]
        b0 = m["SameWeight_PoseOff_Top1"][k]["ade1_full_m"]
        d_up.append((m["SameWeight_UpperHeadShoulder_Top1"][k]["ade1_full_m"] - b0) * 1000.0)
        d_lo.append((m["SameWeight_LowerKneeAnkle_Top1"][k]["ade1_full_m"] - b0) * 1000.0)
        d_fu.append((m["Primary_Top1_CondMedoid"][k]["ade1_full_m"] - b0) * 1000.0)

    x = np.arange(len(lbls))
    w = 0.25
    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax.bar(x - w, d_up, width=w, label="Upper (Head/Shldr/Trunk)", color="#0072B2", alpha=0.90)
    ax.bar(x, d_lo, width=w, label="Lower (Knee/Ankle)", color="#E69F00", alpha=0.90)
    ax.bar(x + w, d_fu, width=w, label="Full Pose (17/33 Jts)", color="#CC79A7", alpha=0.90)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Same-Weight Pose ADE Delta vs. PoseOff (mm, <0 Helps)")
    ax.set_title("(b) Kalantarov Body-Part Trajectory Effect by Visibility", fontweight="bold")
    ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.88)
    ax.grid(axis="y", alpha=0.25)


def _plot_panel_c_start_multianchor(ax: plt.Axes, w42_s: dict) -> None:
    p192 = w42_s["pinns_192_natural_low_speed_4site_lolo"]["all_192"]["arms_at_5pct_source_fpr"]
    j766 = w42_s["jrdb_heldout_anatomical_start_and_3d_multianchor"]["heldout_3recordings_cohorts"]["all_natural_near_stat_766"]["arms_at_5pct_source_fpr"]

    arms = [
        ("Motion_Only", "Motion Only"),
        ("Motion_Plus_UpperHeadShoulderTrunk", "+Upper (Head/Shldr/Trunk)"),
        ("Motion_Plus_LowerKneeAnkle", "+Lower (Knee/Ankle)"),
        ("Motion_Plus_FullPose", "+Full Pose"),
    ]
    lbls = [a[1] for a in arms]
    p_rec = [float(p192[a[0]]["pre_onset_start_recall"]["rate"]) * 100.0 for a in arms]
    p_fpr = [float(p192[a[0]]["non_starter_false_alarm_rate"]["rate"]) * 100.0 for a in arms]
    j_rec = [float(j766[a[0]]["pre_onset_start_recall"]["rate"]) * 100.0 for a in arms]
    j_fpr = [float(j766[a[0]]["non_starter_false_alarm_rate"]["rate"]) * 100.0 for a in arms]

    x = np.arange(len(lbls))
    w = 0.20
    ax.bar(x - 1.5 * w, p_rec, width=w, label="PINNS-192 Recall (%)", color="#1b7837", alpha=0.90)
    ax.bar(x - 0.5 * w, p_fpr, width=w, label="PINNS-192 FPR (%)", color="#a6dba0", edgecolor="#1b7837")
    ax.bar(x + 0.5 * w, j_rec, width=w, label="JRDB-766 Recall (%)", color="#0072B2", alpha=0.90)
    ax.bar(x + 1.5 * w, j_fpr, width=w, label="JRDB-766 FPR (%)", color="#9ecae1", edgecolor="#0072B2")
    for i, a in enumerate(arms):
        pn = p192[a[0]]["pre_onset_start_recall"]
        ax.text(x[i] - 1.5 * w, p_rec[i] + 0.9, f"{pn['num']}/{pn['den']}", ha="center", fontsize=6.4, color="#0f5424", fontweight="bold")
        ma = j766[a[0]]["wang_tian_3d_multi_anchor_breakdown"]
        txt = f"{ma['hits_truly_pre_preparatory']}P/{ma['hits_prep_started_step_not_yet']}U/{ma['hits_step_already_started_before_t0']}S/{ma['hits_pose_missing_or_subthreshold']}M"
        ax.text(x[i] + 0.5 * w, j_rec[i] + 1.1, txt, ha="center", fontsize=6.1, color="#004c7a", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=8)
    ax.set_ylabel("Rate at 5% Source FPR Budget (%)")
    ax.set_ylim(0.0, max(p_rec + j_rec) * 1.24)
    ax.set_title("(c) Pre-Onset Start Warning & 3D Multi-Anchor Hits (P/U/S)", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.88)
    ax.grid(axis="y", alpha=0.25)


def _plot_panel_d_kooij_car99(ax: plt.Axes, w42_t: dict) -> None:
    p = w42_t["pinns_4site_loso"]
    c99 = p["true_car_ttc_le4s"]["models"]
    arms = [
        ("Last2_CV", "Last-2 CV"),
        ("Kooij_1_MotionOnly_Slot0", "Motion Only\n(No Veh, No Pose)"),
        ("Kooij_2_MotionPlusVehicle_Slot0", "Motion +\nVehicle"),
        ("Kooij_3_MotionPlusVehiclePlusHeadCarGaze_Slot0", "Motion + Veh +\nHead-Gaze-to-Car"),
        ("Primary_Top1_CondMedoid", "Full Primary\nTop-1"),
    ]
    lbls = [a[1] for a in arms]
    ades = [c99[a[0]]["site_equal"]["ade1_full_m"] for a in arms]
    fdes = [c99[a[0]]["site_equal"]["fde1_full_m"] for a in arms]

    x = np.arange(len(lbls))
    w = 0.34
    ax.bar(x - w / 2, ades, width=w, label="3-s ADE_1 (m)", color="#2b8cbe", alpha=0.90)
    ax.bar(x + w / 2, fdes, width=w, label="3-s FDE_1 (m)", color="#e34a33", alpha=0.88)
    for i in range(len(x)):
        ax.text(x[i] - w / 2, ades[i] + 0.025, f"{ades[i]:.3f}", ha="center", fontsize=6.8, color="#08589e")
        ax.text(x[i] + w / 2, fdes[i] + 0.025, f"{fdes[i]:.3f}", ha="center", fontsize=6.8, color="#990000", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("4-Site Equal Error on Car TTC<=4s (n=99, m)")
    ax.set_ylim(0.0, max(fdes) * 1.18)
    ax.set_title("(d) Kooij Vehicle Conflict + Head-Gaze Ablation (n=99)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.88)
    ax.grid(axis="y", alpha=0.25)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traj-json", type=Path, default=Path("results/wave42_tnt_bodyparts_and_kooij_5seed_verified.json"))
    ap.add_argument("--start-json", type=Path, default=Path("results/wave42_start_bodyparts_and_multianchor_verified.json"))
    ap.add_argument("--out-png", type=Path, default=Path("docs/figures/fig25_wave42_tnt_bodyparts_multianchor_kooij.png"))
    args = ap.parse_args()

    _setup_style()
    w42_t = json.loads(args.traj_json.read_text(encoding="utf-8"))
    w42_s = json.loads(args.start_json.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=300)
    _plot_panel_a_tnt(axes[0, 0], w42_t)
    _plot_panel_b_bodyparts_traj(axes[0, 1], w42_t)
    _plot_panel_c_start_multianchor(axes[1, 0], w42_s)
    _plot_panel_d_kooij_car99(axes[1, 1], w42_t)
    fig.tight_layout(pad=1.8)
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=300)
    plt.close(fig)
    print(f"Saved {args.out_png} ({args.out_png.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
