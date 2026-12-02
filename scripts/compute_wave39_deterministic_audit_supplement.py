"""Deterministic local audit recomputation: JRDB VN-RIMM paired 95% CIs & Dashcam video-clustered sign-flip p-values."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci
from scripts.run_wave25_jaad_reappearance_per_event_audit import exact_mcnemar_two_sided_p
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave36_jrdb_untouched_blind_holdout import load_jrdb_train10_and_blind3
from src.models.dashcam_unlabeled_stream_and_fisheye import exact_video_signflip_two_sided_p
from src.models.emergence_maneuver_6slot import horizon_and_post_onset_errors
from src.models.rimm_ah_scpa import calibrate_source_rimm_params, compute_von_neumann_rimm_anchor


def compute_jrdb_vn_rimm_paired_ci(repo: Path) -> dict:
    data, _ = load_jrdb_train10_and_blind3(repo)
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    tf = truth_np.shape[1]
    obs_dt = torch.full((len(hist_np), 1), 0.4, dtype=torch.float64)
    fut_s = torch.arange(1, tf + 1, dtype=torch.float64)[None].expand(len(hist_np), -1) * 0.4
    rcfg = calibrate_source_rimm_params(data["history"][tr_ids], obs_dt[tr_ids], fut_s[tr_ids], data["truth"][tr_ids], data["location"][tr_ids])
    pk_te = hist_np[te_ids, -1:, :] + compute_von_neumann_rimm_anchor(data["history"][te_ids], obs_dt[te_ids], fut_s[te_ids], **rcfg)["disp_world"].numpy()
    t_steps = np.arange(1, tf + 1, dtype=np.float64)[None, :, None] * 0.4
    cv_te = hist_np[te_ids, -1:, :] + ((hist_np[te_ids, -1:] - hist_np[te_ids, -2:-1]) / 0.4) * t_steps
    err_rk = horizon_and_post_onset_errors(pk_te, truth_np[te_ids], on_np[te_ids], dt=0.4)
    err_cv = horizon_and_post_onset_errors(cv_te, truth_np[te_ids], on_np[te_ids], dt=0.4)

    sc_te, act_te = data["scene"][te_ids], data["actors"][te_ids]
    disp_te = np.linalg.norm(hist_np[te_ids, 1] - hist_np[te_ids, 0], axis=-1)
    gt_d = np.linalg.norm(truth_np[te_ids] - hist_np[te_ids, -1:, :], axis=-1).max(axis=-1)
    turn_te = (ya_np[te_ids, 2] & va_np[te_ids, 2]) | (ya_np[te_ids, 3] & va_np[te_ids, 3])
    strata = {
        "all_blind_windows": np.ones(len(te_ids), bool),
        "blind_turn_active_maneuvers": turn_te,
        "blind_deocc_lowdisp_lt0p5m": data["e_true"][te_ids] & (disp_te < 0.50),
        "blind_true_standing_gt_lt0p25m": gt_d < 0.25,
    }
    scenes = sorted(set(sc_te.tolist()))
    out = {}
    for snm, m in strata.items():
        d2 = err_rk[:, :2] - err_cv[:, :2]
        out[snm] = {
            "n_windows": int(m.sum()),
            "scene_equal_last2_cv_ade_fde_m": [float(np.mean([err_cv[m & (sc_te == s), j].mean() for s in scenes if np.any(m & (sc_te == s))])) for j in (0, 1)],
            "scene_equal_vn_rimm_ade_fde_m": [float(np.mean([err_rk[m & (sc_te == s), j].mean() for s in scenes if np.any(m & (sc_te == s))])) for j in (0, 1)],
            "pooled_last2_cv_ade_fde_m": [float(err_cv[m, 0].mean()), float(err_cv[m, 1].mean())],
            "pooled_vn_rimm_ade_fde_m": [float(err_rk[m, 0].mean()), float(err_rk[m, 1].mean())],
            "paired_ci_vn_rimm_minus_cv": {
                "scene_equal": _loc_bootstrap_ci(d2[m], sc_te[m]),
                "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], act_te[m]),
            },
        }
    return {"calibrated_source_rimm_params": rcfg, "strata": out}


def compute_dashcam_dual_unit_tests_from_w38(repo: Path) -> dict:
    w38 = json.loads((repo / "results/wave38_dashcam_unlabeled_stream_and_fisheye_5seed_verified.json").read_text())
    alarms = w38["dashcam_action_early_warning"]
    out = {}
    pairs = (
        ("occ24_camgate_vs_nopose_camgate", "SameArch_NoPose_SPRT_TrainCamGate", "SPRT_Occ24_TrainCamGate"),
        ("occ24_camgate_vs_pedgt", "PedGT_GraphTransformer_IV2025", "SPRT_Occ24_TrainCamGate"),
        ("occ24_ungated_vs_m0_box", "M0_KinOnly_Box", "SPRT_Occ24_Ungated"),
    )
    for dom in ("jaad_test", "pie_test"):
        out[dom] = {}
        for reg in ("locked_jaad_val_np", "zero_label_unlabeled_stream_aligned", "retrospective_iso_fpr_0p050"):
            mods = alarms[dom][reg]["models"]
            reg_d = {}
            for p_nm, mb, ma in pairs:
                reg_d[p_nm] = {}
                for cn in ("Start", "Stop", "Cross"):
                    eb, ea = mods[mb][cn]["events"], mods[ma][cn]["events"]
                    vids = np.array([r["video_id"] for r in eb])
                    hb_s = np.array([r["hit_strict_post_reappear_pre_onset"] for r in eb], bool)
                    ha_s = np.array([r["hit_strict_post_reappear_pre_onset"] for r in ea], bool)
                    hb_u = np.array([r["hit_up_to_onset_detection"] for r in eb], bool)
                    ha_u = np.array([r["hit_up_to_onset_detection"] for r in ea], bool)
                    reg_d[p_nm][cn] = {
                        "base_hits_strict_fp_fpr": [int(hb_s.sum()), int(mods[mb][cn]["test_fp_count"]), round(float(mods[mb][cn]["realized_test_fpr"]), 5)],
                        "alt_hits_strict_fp_fpr": [int(ha_s.sum()), int(mods[ma][cn]["test_fp_count"]), round(float(mods[ma][cn]["realized_test_fpr"]), 5)],
                        "strict_post_reappear_pre_onset": {
                            **exact_mcnemar_two_sided_p(hb_s, ha_s),
                            **exact_video_signflip_two_sided_p(vids, hb_s, ha_s),
                        },
                        "up_to_onset_detection": {
                            **exact_mcnemar_two_sided_p(hb_u, ha_u),
                            **exact_video_signflip_two_sided_p(vids, hb_u, ha_u),
                        },
                    }
            out[dom][reg] = reg_d
    return out


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    jrdb_ci = compute_jrdb_vn_rimm_paired_ci(repo)
    dash_dual = compute_dashcam_dual_unit_tests_from_w38(repo)
    payload = {
        "supplement": "wave39_deterministic_audit_supplement",
        "purpose": "Exact paired 95% CIs for deterministic zero-neural JRDB VN_RIMM_Kinematic vs Last2_CV (audit #3) and exact event-level McNemar vs 2^K video-clustered sign-flip p-values across JAAD 2.0 & PIE set03 (audit #6), containing zero per-event dataset IDs.",
        "jrdb_untouched_blind_vn_rimm_paired_ci": jrdb_ci,
        "dashcam_event_vs_video_clustered_tests": dash_dual,
    }
    dst = repo / "results/wave39_deterministic_audit_supplement.json"
    raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    dst.write_bytes(raw)
    print("Saved:", dst, len(raw), hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
