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


def _plot_panel_a_tnt(ax: plt.Axes, w42_t: dict, w43: dict) -> None:
    p42 = w42_t["pinns_4site_loso"]
    j42 = w42_t["jrdb_heldout_3recordings"]["heldout_strata"]
    p43 = w43["pinns_4site_loso_parity_and_neighbor_split"]
    j43 = w43["jrdb_heldout_3recordings_parity_scorer"]
    items = [
        ("PINNS Core-74\n(<0.5m)", p42["core_explicit_short_phys_lt0p5m"], p43["core_explicit_short_phys_lt0p5m"], "site_equal", "heldout_site_equal"),
        ("PINNS Turn\n(n=55)", p42["explicit_phys_emergence_turn_only"], p43["explicit_phys_emergence_turn_only"], "site_equal", "heldout_site_equal"),
        ("JRDB Held-Out\n<0.5m (76)", j42["true_emergence_lt0p5m"], j43["true_emergence_lt0p5m"], "scene_equal", "scene_equal"),
        ("JRDB Held-Out\nTurn (47)", j42["turn_windows"], j43["turn_windows"], "scene_equal", "scene_equal"),
    ]
    lbls = [it[0] for it in items]
    cv2 = [it[1]["models"]["Last2_CV"][it[3]]["ade1_full_m"] for it in items]
    act = [it[1]["models"]["Primary_Top1_CondMedoid"][it[3]]["ade1_full_m"] for it in items]
    tnt6 = [it[2]["models"]["TNT_Legacy6_NoLR_Argmax1"][it[3]]["ade1_full_m"] for it in items]
    tntp7 = [it[2]["models"]["TNT_Parity7_Anchored_PoseLR_Argmax1"][it[3]]["ade1_full_m"] for it in items]
    o6 = [it[1]["tnt_oracle_diagnostic_uses_future_gt_only"][it[4]]["oracle_out_plus_adapted6"]["ade1_full_m"] for it in items]
    o6cv = [it[1]["tnt_oracle_diagnostic_uses_future_gt_only"][it[4]]["oracle_out_plus_adapted6_plus_last2cv"]["ade1_full_m"] for it in items]

    x = np.arange(len(lbls))
    w = 0.138
    ax.bar(x - 2.5 * w, cv2, width=w, label="Last-2 CV", color="#666666", alpha=0.88)
    ax.bar(x - 1.5 * w, act, width=w, label="Primary Top-1 (Retained)", color="#d95f02", alpha=0.90)
    ax.bar(x - 0.5 * w, tnt6, width=w, label="TNT 6-Slot (NoLR)", color="#6a51a3", alpha=0.90)
    ax.bar(x + 0.5 * w, tntp7, width=w, label="TNT Parity-7 (PoseLR Pkg)", color="#1f78b4", alpha=0.92)
    ax.bar(x + 1.5 * w, o6, width=w, label="Oracle {Out U 6}*", color="#a6cee3", edgecolor="#1f78b4", hatch="//")
    ax.bar(x + 2.5 * w, o6cv, width=w, label="Oracle {+Last-2 CV}*", color="#b2df8a", edgecolor="#33a02c", hatch="\\\\")
    for i in range(len(x)):
        tag = f"{tntp7[i]:.3f}\n(100% Top1)" if i == 3 else f"{tntp7[i]:.3f}"
        ax.text(x[i] + 0.5 * w, tntp7[i] + 0.018, tag, ha="center", fontsize=5.6, color="#0b4f78", fontweight="bold")
        ax.text(x[i] + 1.5 * w, o6[i] + 0.016, f"{o6[i]:.3f}", ha="center", fontsize=5.8, color="#1b7837")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("3-s / 2.8-s ADE_1 (m, lower is better)")
    ax.set_ylim(0.0, max(cv2 + act) * 1.25)
    ax.set_title("(a) TNT Oracle* vs. Parity-7 Reranker (Primary Retained)", fontweight="bold")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.88)
    ax.grid(axis="y", alpha=0.25)


def _plot_panel_b_bodyparts_traj(ax: plt.Axes, w42_t: dict) -> None:
    p = w42_t["pinns_4site_loso"]
    j = w42_t["jrdb_heldout_3recordings"]["heldout_strata"]
    cohorts = [
        ("PINNS Core-74\n(<0.5m, 4S)", p["core_explicit_short_phys_lt0p5m"], "site_equal"),
        ("PINNS 118\n(All, 4S)", p["explicit_phys_emergence_118"], "site_equal"),
        ("PINNS 118\nUpClr/LoOcc(P)", p["explicit_118_upper_clear_lower_occluded"], "pooled"),
        ("PINNS All\n(1,482, 4S)", p["all_1482"], "site_equal"),
        ("JRDB Held-Out\n(1,124, Sc)", j["all_blind_1124"], "scene_equal"),
    ]
    lbls = [c[0] for c in cohorts]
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


def _plot_panel_c_start_multianchor(ax: plt.Axes, w42_s: dict, w43: dict) -> None:
    p192 = w42_s["pinns_192_natural_low_speed_4site_lolo"]["all_192"]["arms_at_5pct_source_fpr"]
    j766 = w42_s["jrdb_heldout_anatomical_start_and_3d_multianchor"]["heldout_3recordings_cohorts"]["all_natural_near_stat_766"]["arms_at_5pct_source_fpr"]
    pj = w43["pinns_192_controlled_lower_jitter_test"]["arms_at_5pct_source_fpr"]

    arms = [
        ("Motion_Only", "Motion Only"),
        ("Motion_Plus_UpperHeadShoulderTrunk", "+Upper"),
        ("Motion_Plus_LowerKneeAnkle", "+Lower"),
        ("Motion_Plus_FullPose", "+Full Raw"),
        ("ZERO_JIT", "+Full\n(-3 Lo-Rates)"),
    ]
    lbls = [a[1] for a in arms]
    p_rec = [float((pj["Motion_Plus_FullPose_ZeroLowerTemporalJitter"] if a[0] == "ZERO_JIT" else p192[a[0]])["pre_onset_start_recall"]["rate"]) * 100.0 for a in arms]
    p_fpr = [float((pj["Motion_Plus_FullPose_ZeroLowerTemporalJitter"] if a[0] == "ZERO_JIT" else p192[a[0]])["non_starter_false_alarm_rate"]["rate"]) * 100.0 for a in arms]
    j_rec = [float(j766["Motion_Plus_FullPose" if a[0] == "ZERO_JIT" else a[0]]["pre_onset_start_recall"]["rate"]) * 100.0 for a in arms]
    j_fpr = [float(j766["Motion_Plus_FullPose" if a[0] == "ZERO_JIT" else a[0]]["non_starter_false_alarm_rate"]["rate"]) * 100.0 for a in arms]

    x = np.arange(len(lbls))
    w = 0.20
    ax.bar(x - 1.5 * w, p_rec, width=w, label="PINNS-192 Recall (%)", color="#1b7837", alpha=0.90)
    ax.bar(x - 0.5 * w, p_fpr, width=w, label="PINNS-192 FPR (%)", color="#a6dba0", edgecolor="#1b7837")
    ax.bar(x + 0.5 * w, j_rec, width=w, label="JRDB-766 Recall (%)", color="#0072B2", alpha=0.90)
    ax.bar(x + 1.5 * w, j_fpr, width=w, label="JRDB-766 FPR (%)", color="#9ecae1", edgecolor="#0072B2")
    for i, a in enumerate(arms):
        pn = (pj["Motion_Plus_FullPose_ZeroLowerTemporalJitter"] if a[0] == "ZERO_JIT" else p192[a[0]])["pre_onset_start_recall"]
        ax.text(x[i] - 1.5 * w, p_rec[i] + 0.9, f"{pn['num']}/{pn['den']}", ha="center", fontsize=6.1, color="#0f5424", fontweight="bold")
        ma = j766["Motion_Plus_FullPose" if a[0] == "ZERO_JIT" else a[0]]["wang_tian_3d_multi_anchor_breakdown"]
        n_np = ma.get("hits_no_3d_pose_baseline_or_future", ma["hits_pose_missing_or_subthreshold"])
        txt = f"{ma['hits_step_already_started_before_t0']}A/{n_np}NP"
        ax.text(x[i] + 0.5 * w, j_rec[i] + 1.1, txt, ha="center", fontsize=5.9, color="#004c7a", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Rate at 5% Source FPR Budget (%)")
    ax.set_ylim(0.0, max(p_rec + j_rec) * 1.26)
    ax.set_title("(c) Pre-Speed Start Warning & 8cm Proxy* (3A/5NoPose)", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.88)
    ax.grid(axis="y", alpha=0.25)


def _plot_panel_d_kooij_car99(ax: plt.Axes, w43: dict) -> None:
    c99 = w43["pinns_4site_loso_parity_and_neighbor_split"]["true_car_ttc_le4s"]["models"]
    arms = [
        ("Last2_CV", "Last-2 CV"),
        ("Kooij_1_MotionOnly_NoNbr_Slot0", "Motion\nOnly"),
        ("Kooij_2a_MotionPlusPedOnly_Slot0", "Motion +\nPed Only"),
        ("Kooij_2b_MotionPlusVehicleOnly_Slot0", "Motion +\nVeh Only"),
        ("Kooij_2c_MotionPlusAllNeighbors_Slot0", "Motion +\nAll Nbrs"),
        ("Kooij_3b_MotionPlusAllNbrPlusCarGaze_Slot0", "+All Nbrs +\nCar Gaze"),
    ]
    lbls = [a[1] for a in arms]
    ades = [c99[a[0]]["site_equal"]["ade1_full_m"] for a in arms]
    fdes = [c99[a[0]]["site_equal"]["fde1_full_m"] for a in arms]

    x = np.arange(len(lbls))
    w = 0.34
    ax.bar(x - w / 2, ades, width=w, label="3-s ADE_1 (m)", color="#2b8cbe", alpha=0.90)
    ax.bar(x + w / 2, fdes, width=w, label="3-s FDE_1 (m)", color="#e34a33", alpha=0.88)
    for i in range(len(x)):
        ax.text(x[i] - w / 2, ades[i] + 0.025, f"{ades[i]:.3f}", ha="center", fontsize=6.1, color="#08589e")
        ax.text(x[i] + w / 2, fdes[i] + 0.025, f"{fdes[i]:.3f}", ha="center", fontsize=6.1, color="#990000", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("4-Site Equal Error on Car TTC<=4s (n=99, m)")
    ax.set_ylim(0.0, max(fdes) * 1.19)
    ax.set_title("(d) Car TTC<=4s (n=99): Neighbor Split (All vs. Motion-Only)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.88)
    ax.grid(axis="y", alpha=0.25)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traj-json", type=Path, default=Path("results/wave42_tnt_bodyparts_and_kooij_5seed_verified.json"))
    ap.add_argument("--start-json", type=Path, default=Path("results/wave42_start_bodyparts_and_multianchor_verified.json"))
    ap.add_argument("--w43-json", type=Path, default=Path("results/wave43_parity_scorer_vehsplit_and_proxy_audit_verified.json"))
    ap.add_argument("--out-png", type=Path, default=Path("docs/figures/fig25_wave42_tnt_bodyparts_multianchor_kooij.png"))
    args = ap.parse_args()

    _setup_style()
    w42_t = json.loads(args.traj_json.read_text(encoding="utf-8"))
    w42_s = json.loads(args.start_json.read_text(encoding="utf-8"))
    w43 = json.loads(args.w43_json.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.9), dpi=300)
    _plot_panel_a_tnt(axes[0, 0], w42_t, w43)
    _plot_panel_b_bodyparts_traj(axes[0, 1], w42_t)
    _plot_panel_c_start_multianchor(axes[1, 0], w42_s, w43)
    _plot_panel_d_kooij_car99(axes[1, 1], w43)
    fig.tight_layout(pad=1.8)
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=300)
    plt.close(fig)
    print(f"Saved {args.out_png} ({args.out_png.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
