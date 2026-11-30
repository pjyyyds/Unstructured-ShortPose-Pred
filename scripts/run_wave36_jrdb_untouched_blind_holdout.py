"""Wave 36A: Pre-registered one-shot blind holdout on the 3 never-opened JRDB recordings.

Trains strictly on the 10 /train/ recordings over the 5 locked seeds (42, 1024, 2025, 3407, 4096)
with zero post-hoc hyperparameter or threshold retuning, then evaluates ONCE on the 3 untouched
vault recordings (gates-ai-lab-2019-02-08_0, packard-poster-session-2019-03-20_1, tressider-2019-03-16_0).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
import tokenize
import urllib.request
import zipfile
import zlib

import numpy as np
import torch

from scripts.run_jrdb_outdoor_o2_full_5seed import _jrdb_edges
from scripts.run_jrdb_rc1_pose_quality_and_initiation_5seed import (
    FUTURE_STEPS,
    POSE_OFFSETS,
    STEP,
    _scene_location,
    build_jrdb_3d_pose_o2_features,
)
from scripts.run_wave17_ppt_ext_baselines_loso_5seed import build_jrdb_ext_tensors, fit_and_eval_ext_fold
from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave26_pinns_jrdb_ekr6_emergence import SEEDS, _fwd_ekr6, fit_ekr6_arm_fold
from src.models.emergence_kalman_residual_6slot import (
    calibrate_coherence_kalman_params,
    compute_split_anatomical_covisibility,
)
from src.models.emergence_maneuver_6slot import compute_action_labels_with_onset, horizon_and_post_onset_errors

BLIND_VAULT_MEMBERS: tuple[tuple[str, str], ...] = (
    ("gates-ai-lab-2019-02-08_0", "jrdb/data/val/gates-ai-lab-2019-02-08_0_shift_0.ndjson"),
    ("packard-poster-session-2019-03-20_1", "jrdb/data/test/packard-poster-session-2019-03-20_1_shift_0.ndjson"),
    ("tressider-2019-03-16_0", "jrdb/data/test/tressider-2019-03-16_0_shift_0.ndjson"),
)
ST_URL = "https://github.com/vita-epfl/social-transmotion/releases/download/ckpt_data/releases.zip"
ST_BYTES = 305870808
KP_URL = "https://storage.googleapis.com/gresearch/human_scene_transformer/keypoints.zip?generation=1699186254967082"
KP_BYTES = 378743220
OD_URL = "https://storage.googleapis.com/gresearch/human_scene_transformer/odometry.zip?generation=1699184889005564"
OD_BYTES = 1078340
OFFICIAL_ST_SHA = "87ab7809431d943f1b94a62d92323641e2474d5030ca6569ef11888e08cc78f4"


class FullZipRangeArchive:
    """Byte-range ZIP reader with CRC-32 & uncompressed size check across train/val/test members."""

    def __init__(self, url: str, size: int) -> None:
        self.url = url
        self.size = size
        tail = self._read(size - 22, size - 1)
        if tail[:4] != b"PK\x05\x06":
            raise ValueError(f"Invalid EOCD signature for {url}")
        length, self.offset = struct.unpack_from("<II", tail, 12)
        with zipfile.ZipFile(io.BytesIO(self._read(self.offset, self.offset + length - 1) + tail)) as zf:
            self.entries = {e.filename: e for e in zf.infolist() if not e.is_dir()}

    def _read(self, start: int, stop: int) -> bytes:
        for att in range(5):
            try:
                req = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={start}-{stop}", "User-Agent": "ShortPose-Wave36-Blind/1.0"}
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = resp.read()
                if len(data) != stop - start + 1:
                    raise OSError(f"Short byte range: {len(data)} != {stop - start + 1}")
                return data
            except Exception:
                if att == 4:
                    raise
                time.sleep(1.5 * (att + 1))
        raise RuntimeError("Unreachable")

    def member(self, name: str) -> bytes:
        e = self.entries[name]
        st = e.header_offset + self.offset
        hdr = self._read(st, st + 29)
        nl, el = struct.unpack_from("<HH", hdr, 26)
        p0 = st + 30 + nl + el
        raw = self._read(p0, p0 + e.compress_size - 1)
        out = zlib.decompress(raw, -15) if e.compress_type == zipfile.ZIP_DEFLATED else raw
        if len(out) != e.file_size or (zlib.crc32(out) & 0xFFFFFFFF) != (e.CRC & 0xFFFFFFFF):
            raise ValueError(f"Integrity mismatch for {name}")
        return out


def _rot3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _audit_odom(blob: bytes) -> tuple[dict[int, np.ndarray], dict[str, object]]:
    odom = {int(Path(k).stem): v for k, v in json.loads(blob)["odometry"].items()}
    frames = sorted(odom)
    pos = np.array([[odom[t]["position"][d] for d in "xyz"] for t in frames], dtype=np.float64)
    qs = np.array([[odom[t]["orientation"][d] for d in "xyzw"] for t in frames], dtype=np.float64)
    rot = np.stack([_rot3(q) for q in qs])
    rel_r = rot[0].T @ rot
    rel_p = (pos - pos[0]) @ rot[0]
    ang = np.rad2deg(np.arccos(np.clip((np.trace(rel_r, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)))
    cam_xy = {int(f): rel_p[i, :2] for i, f in enumerate(frames)}
    return cam_xy, {
        "odometry_frames": len(frames),
        "member_sha256": hashlib.sha256(blob).hexdigest(),
        "max_xy_translation_from_first_m": float(np.linalg.norm(rel_p[:, :2], axis=1).max()),
        "max_orientation_change_from_first_deg": float(ang.max()),
    }


def _read_tracks_with_boxes(blob: bytes) -> tuple[dict[int, dict[int, np.ndarray]], dict[int, dict[int, np.ndarray]]]:
    tracks: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    boxes: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    for ln in blob.splitlines():
        item = json.loads(ln)
        if "track" not in item:
            continue
        t = item["track"]
        f, p = int(t["f"]), int(t["p"])
        xy = np.array([float(t["x"]), float(t["y"])], dtype=np.float64)
        if f % STEP != 0 or not np.isfinite(xy).all() or np.hypot(xy[0], xy[1]) == 0.0:
            continue
        tracks[p][f] = xy
        bw = max(float(t.get("bb_width", 20.0)), 4.0)
        bh = max(float(t.get("bb_height", 50.0)), 12.0)
        cx = float(t.get("bb_left", 0.0)) + 0.5 * bw
        cy = float(t.get("bb_top", 0.0)) + 0.5 * bh
        boxes[p][f] = np.array([cx, cy, bw, bh], dtype=np.float32)
    return tracks, boxes


def load_jrdb_train10_and_blind3(repo_root: Path) -> tuple[dict, dict]:
    jrdb_dir = repo_root / "reviews/jrdb_development"
    odom_spec = json.loads((jrdb_dir / "train_split_odometry.json").read_text())["recordings"]
    tr_arc = FullZipRangeArchive(ST_URL, ST_BYTES)
    kp_arc = FullZipRangeArchive(KP_URL, KP_BYTES)
    od_arc = FullZipRangeArchive(OD_URL, OD_BYTES)

    roster = [(sc, f"jrdb/data/train/{sc}_shift_0.ndjson", False) for sc in sorted(odom_spec)] + [
        (sc, mem, True) for sc, mem in BLIND_VAULT_MEMBERS
    ]
    hist_l, truth_l, joints_l, box_l, ed_l, nm_l = [], [], [], [], [], []
    ya_l, va_l, on_l, sc_l, loc_l, act_l, blind_l, e_occ_l = [], [], [], [], [], [], [], []
    hm2, fm7 = np.ones(2, dtype=np.float32), np.ones(FUTURE_STEPS, dtype=np.float32)
    blind_prov = {}

    for sc, tr_mem, is_b in roster:
        od_blob = od_arc.member(f"odometry/train/{sc}.json")
        cam_xy, od_meta = _audit_odom(od_blob)
        if not is_b and od_meta["member_sha256"] != odom_spec[sc]["member_sha256"]:
            raise ValueError(f"Train odometry SHA mismatch on {sc}")
        tr_blob = tr_arc.member(tr_mem)
        kp_blob = kp_arc.member(f"labels_3d_keypoints/train/{sc}.json")
        if is_b:
            blind_prov[sc] = {
                "tracks_member": tr_mem,
                "tracks_sha256": hashlib.sha256(tr_blob).hexdigest(),
                "keypoints_sha256": hashlib.sha256(kp_blob).hexdigest(),
                **od_meta,
            }
        tracks, boxes = _read_tracks_with_boxes(tr_blob)
        poses: dict[tuple[int, int], np.ndarray] = {}
        for img_nm, plist in json.loads(kp_blob)["labels"].items():
            fr = int(Path(img_nm).stem)
            for obj in plist:
                if obj["label_id"].startswith("pedestrian:"):
                    poses[(int(obj["label_id"].split(":")[1]), fr)] = np.asarray(obj["keypoints"], dtype=np.float64).reshape(33, 3)
        by_fr: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
        for p, rows in tracks.items():
            for f, xy in rows.items():
                by_fr[int(f)][int(p)] = xy
        min_sc_f = min(by_fr) if by_fr else 0

        for person, rows in sorted(tracks.items()):
            times = np.asarray(sorted(rows))
            for r_idx, run in enumerate(np.split(times, np.flatnonzero(np.diff(times) != STEP) + 1)):
                for off in range(0, len(run) - FUTURE_STEPS - 1, 2 + FUTURE_STEPS):
                    f0, f1 = int(run[off]), int(run[off + 1])
                    fut_f = [int(x) for x in run[off + 2 : off + 2 + FUTURE_STEPS]]
                    h_xy = np.stack([by_fr[f0][person], by_fr[f1][person]], axis=0)
                    t_xy = np.stack([by_fr[ff][person] for ff in fut_f], axis=0)
                    b2 = np.stack([boxes[person][f0], boxes[person][f1]], axis=0)
                    j5 = np.full((5, 33, 3), np.nan, dtype=np.float64)
                    for si_o, fo in enumerate(POSE_OFFSETS):
                        if (person, f1 + fo) in poses:
                            j5[si_o] = poses[(person, f1 + fo)]
                    ed, nm = _jrdb_edges(by_fr, f0, f1, person)
                    yk, vk, ok = compute_action_labels_with_onset(h_xy - h_xy[-1:], hm2, t_xy - h_xy[-1:], fm7, dt=0.4, min_run=2)
                    is_clip_st = (off == 0) and (r_idx == 0) and (f0 <= min_sc_f + STEP)
                    ray_occ = False
                    if off == 0 and not is_clip_st:
                        c0 = cam_xy.get(f0, np.zeros(2))
                        pe = h_xy[0] - c0
                        r_ego, ang_ego = float(np.hypot(pe[0], pe[1])), float(np.arctan2(pe[1], pe[0]))
                        for fc in (f0 - 2 * STEP, f0 - STEP, f0):
                            cf = cam_xy.get(fc, c0)
                            for pid_o, xy_o in by_fr.get(fc, {}).items():
                                if pid_o == person:
                                    continue
                                po = xy_o - cf
                                r_o = float(np.hypot(po[0], po[1]))
                                da = abs(((np.arctan2(po[1], po[0]) - ang_ego + np.pi) % (2 * np.pi)) - np.pi)
                                if r_o < r_ego - 0.25 and da <= np.deg2rad(20.0):
                                    ray_occ = True
                        if r_idx > 0:
                            ray_occ = True
                    pose_emerge = (not np.isfinite(j5[0]).all()) and np.isfinite(j5[-1, [11, 12, 23, 24]]).all()
                    hist_l.append(h_xy - h_xy[-1:])
                    truth_l.append(t_xy - h_xy[-1:])
                    joints_l.append(j5); box_l.append(b2); ed_l.append(ed); nm_l.append(nm)
                    ya_l.append(yk); va_l.append(vk); on_l.append(ok)
                    sc_l.append(sc); loc_l.append(_scene_location(sc)); act_l.append(f"{sc}:{person}")
                    blind_l.append(is_b); e_occ_l.append(bool(ray_occ or pose_emerge))

    hist = np.asarray(hist_l, dtype=np.float64)
    truth = np.asarray(truth_l, dtype=np.float64)
    joints = np.asarray(joints_l, dtype=np.float64)
    pf = build_jrdb_3d_pose_o2_features(joints)
    return {
        "history": torch.from_numpy(hist), "truth": torch.from_numpy(truth), "joints_3d": joints,
        "boxes_2d": np.asarray(box_l, dtype=np.float32), **pf,
        "edges": torch.from_numpy(np.asarray(ed_l, dtype=np.float32)),
        "is_car": torch.zeros((len(hist), 12), dtype=torch.float32),
        "nbr_mask": torch.from_numpy(np.asarray(nm_l, dtype=np.float32)),
        "y_act": np.asarray(ya_l, dtype=bool), "valid_act": np.asarray(va_l, dtype=bool),
        "onset": np.asarray(on_l, dtype=np.int64), "scene": np.asarray(sc_l),
        "location": np.asarray(loc_l), "actors": np.asarray(act_l),
        "is_blind": np.asarray(blind_l, dtype=bool), "e_true": np.asarray(e_occ_l, dtype=bool),
    }, blind_prov


def _load_official_st_2_7_class(repo_root: Path):
    cache_p = Path(tempfile.gettempdir()) / "st_official_model_jrdb_pinned.py"
    src = repo_root / "reviews/social_transmotion_adaptation/source/model_jrdb.py"
    if src.is_file() and hashlib.sha256(src.read_bytes()).hexdigest() == OFFICIAL_ST_SHA:
        raw = src.read_bytes()
    elif cache_p.is_file() and hashlib.sha256(cache_p.read_bytes()).hexdigest() == OFFICIAL_ST_SHA:
        raw = cache_p.read_bytes()
    else:
        url = "https://raw.githubusercontent.com/vita-epfl/social-transmotion/7695ba335f7cba7f41660d0edc66a57cd52da08a/model_jrdb.py"
        raw = urllib.request.urlopen(url, timeout=30).read()
        if hashlib.sha256(raw).hexdigest() != OFFICIAL_ST_SHA:
            raise ValueError("Upstream Official Social-Transmotion SHA-256 mismatch")
        cache_p.write_bytes(raw)
    subst = {"9": "2", "21": "9"}
    toks = []
    for tok in tokenize.tokenize(io.BytesIO(raw).readline):
        if tok.type == tokenize.NUMBER and tok.string in subst:
            tok = tok._replace(string=subst[tok.string])
        toks.append(tok)
    code = tokenize.untokenize(toks)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model_jrdb_2_7.py"
        p.write_bytes(code)
        spec = importlib.util.spec_from_file_location("official_st_2_7", p)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.TransMotion


def _fit_eval_official_st(
    repo_root: Path, hist_np: np.ndarray, boxes_np: np.ndarray, truth_np: np.ndarray,
    rot_t: torch.Tensor, tr_ids: np.ndarray, te_ids: np.ndarray, w_tr: torch.Tensor,
    seed: int, epochs: int, batch_size: int, device: torch.device,
) -> np.ndarray:
    from scripts.run_wave17_ppt_ext_baselines_loso_5seed import rotate_local_to_world, rotate_world_to_local

    cls = _load_official_st_2_7_class(repo_root)
    torch.manual_seed(seed + 701)
    net = cls(
        tok_dim=11, nhid=128, nhead=4, dim_feedfwd=1024, nlayers_local=6, nlayers_global=3,
        dropout=0.1, output_scale=1, obs_and_pred=9, num_tokens=2, device=str(device),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-4, weight_decay=1e-4)
    rot_cpu = rot_t.detach().cpu()
    h_loc = rotate_world_to_local(torch.from_numpy(hist_np - hist_np[:, -1:]), rot_cpu).float().numpy()
    y_loc = rotate_world_to_local(torch.from_numpy(truth_np), rot_cpu).float().to(device)
    ltwh = boxes_np.copy()
    ltwh[:, :, :2] -= 0.5 * boxes_np[:, :, 2:]
    tok = np.zeros((len(hist_np), 2, 2, 4), dtype=np.float32)
    tok[:, :, 0, :2] = h_loc
    tok[:, :, 1, :] = 0.25 * (ltwh - ltwh[:, -1:])
    x_all = torch.from_numpy(tok).to(device)

    tr_t = torch.from_numpy(tr_ids).to(device)
    gen = torch.Generator().manual_seed(seed + 19)
    net.train()
    for _ in range(epochs):
        for ch in torch.randperm(len(tr_ids), generator=gen).split(batch_size):
            ch_g = ch.to(device)
            ids_g = tr_t[ch_g]
            pad = torch.zeros((len(ids_g), 1), dtype=torch.bool, device=device)
            pred = net(x_all[ids_g], pad)[:, 2:, 0]
            loss = (torch.linalg.vector_norm(pred - y_loc[ids_g], dim=-1).mean(dim=-1) * w_tr[ch_g]).sum() / w_tr[ch_g].sum().clamp_min(1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    net.eval()
    with torch.inference_mode():
        te_t = torch.from_numpy(te_ids).to(device)
        pad_te = torch.zeros((len(te_ids), 1), dtype=torch.bool, device=device)
        p_loc = net(x_all[te_t], pad_te)[:, 2:, 0].detach().cpu().double()
        return rotate_local_to_world(p_loc, rot_cpu[te_ids]).numpy()


def evaluate_jrdb_blind_holdout_5seed(data: dict, repo_root: Path, epochs: int, device: torch.device, seeds: tuple[int, ...] = SEEDS) -> dict:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np = data["y_act"], data["valid_act"], data["onset"]
    is_b = data["is_blind"]
    tr_ids = np.flatnonzero(~is_b)
    te_ids = np.flatnonzero(is_b)
    n_te = len(te_ids)
    t_steps = np.arange(1, FUTURE_STEPS + 1, dtype=np.float64)[None, :, None] * 0.4
    v_cv = (hist_np[te_ids, -1:] - hist_np[te_ids, -2:-1]) / 0.4
    err_cv = horizon_and_post_onset_errors(v_cv * t_steps, truth_np[te_ids], on_np[te_ids], dt=0.4)

    gd = {k: data[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.full((len(hist_np), 1), 0.4, dtype=torch.float64, device=device)
    gd["fut_s"] = torch.arange(1, FUTURE_STEPS + 1, dtype=torch.float64, device=device)[None].expand(len(hist_np), -1) * 0.4
    gd["y_act"] = torch.from_numpy(ya_np).to(device)
    gd["valid_act"] = torch.from_numpy(va_np).to(device)
    with torch.inference_mode():
        split_covis = compute_split_anatomical_covisibility(
            None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"]
        )

    tr_g = torch.from_numpy(tr_ids).to(device)
    kal_cfg = calibrate_coherence_kalman_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], None)
    ext_pack = {k: v.to(device) for k, v in build_jrdb_ext_tensors(data)["frenet"].items()}
    g_tr = data["location"][tr_ids]
    ug = sorted(set(g_tr.tolist()))
    w_np = np.zeros(len(tr_ids), dtype=np.float32)
    for g in ug:
        m = g_tr == g
        w_np[m] = len(tr_ids) / (len(ug) * max(int(m.sum()), 1))
    w_tr = torch.from_numpy(w_np).to(device)

    model_names = (
        "EKR6_M0_nopose_nonbr", "EKR6_M1_splitpose_nonbr", "EKR6_M2b_nopose_conflict",
        "EKR6_Full_Slot0", "Official_SocialTransmotion", "Frenet_SocialTransmotion_3DPose", "Frenet_HST_3DPose",
    )
    errs_5s = {nm: np.zeros((len(seeds), n_te, 6), dtype=np.float64) for nm in model_names}
    te_t = torch.from_numpy(te_ids).to(device)

    for si, sd in enumerate(seeds):
        for nm, up, un in (
            ("EKR6_M0_nopose_nonbr", False, False), ("EKR6_M1_splitpose_nonbr", True, False),
            ("EKR6_M2b_nopose_conflict", False, True), ("EKR6_Full_Slot0", True, True),
        ):
            net = fit_ekr6_arm_fold(sd, up, un, kal_cfg, data["location"], gd, split_covis, None, tr_ids, 96, epochs, 1.8e-3, device)
            net.eval()
            with torch.inference_mode():
                p0 = _fwd_ekr6(net, gd, split_covis, None, te_t)["paths"][:, 0].cpu().numpy()
            errs_5s[nm][si] = horizon_and_post_onset_errors(p0, truth_np[te_ids], on_np[te_ids], dt=0.4)

        p_ost = _fit_eval_official_st(repo_root, hist_np, data["boxes_2d"], truth_np, ext_pack["rot"], tr_ids, te_ids, w_tr, sd, max(18, epochs - 6), 64, device)
        errs_5s["Official_SocialTransmotion"][si] = horizon_and_post_onset_errors(p_ost, truth_np[te_ids], on_np[te_ids], dt=0.4)

        _, _, p_fst = fit_and_eval_ext_fold(sd + 31, "st", ext_pack, truth_np, tr_ids, te_ids, w_tr, FUTURE_STEPS, 0.4, epochs, 96, device)
        errs_5s["Frenet_SocialTransmotion_3DPose"][si] = horizon_and_post_onset_errors(p_fst, truth_np[te_ids], on_np[te_ids], dt=0.4)

        _, _, p_hst = fit_and_eval_ext_fold(sd + 67, "hst", ext_pack, truth_np, tr_ids, te_ids, w_tr, FUTURE_STEPS, 0.4, epochs, 96, device)
        errs_5s["Frenet_HST_3DPose"][si] = horizon_and_post_onset_errors(p_hst, truth_np[te_ids], on_np[te_ids], dt=0.4)
        print(f"[Wave 36A Blind JRDB] Finished seed={sd} ({si + 1}/{len(seeds)})", flush=True)

    em = {nm: errs_5s[nm].mean(axis=0) for nm in model_names}
    sc_te, act_te = data["scene"][te_ids], data["actors"][te_ids]
    disp_te = np.linalg.norm(hist_np[te_ids, 1] - hist_np[te_ids, 0], axis=-1)
    e_te = data["e_true"][te_ids]
    turn_te = (ya_np[te_ids, 2] & va_np[te_ids, 2]) | (ya_np[te_ids, 3] & va_np[te_ids, 3])
    act_any = (ya_np[te_ids, :4] & va_np[te_ids, :4]).any(axis=1)
    strata = {
        "all_blind_windows": np.ones(n_te, dtype=bool),
        "blind_deocclusion_emergence_all": e_te,
        "blind_turn_active_maneuvers": turn_te,
        "blind_active_maneuvers_all": act_any,
        "blind_deocc_turn_maneuvers": e_te & turn_te,
        "blind_deocc_active_maneuvers": e_te & act_any,
        "blind_deocc_lowdisp_lt0p5m": e_te & (disp_te < 0.50),
        "blind_lowdisp_all_lt0p5m": disp_te < 0.50,
    }
    keys6 = ("ade1_full_m", "fde1_full_m", "ade_early1s_m", "fde_1s_m", "post_onset_0p5s_err_m", "post_onset_1p0s_err_m")
    scenes = sorted(set(sc_te.tolist()))

    def _agg_eq(arr: np.ndarray, m: np.ndarray) -> dict[str, float]:
        gs = [arr[m & (sc_te == s)].mean(axis=0) for s in scenes if np.any(m & (sc_te == s))]
        v = np.mean(gs, axis=0)
        return {k: float(v[j]) for j, k in enumerate(keys6)}

    def _agg_pl(arr: np.ndarray, m: np.ndarray) -> dict[str, float]:
        v = arr[m].mean(axis=0)
        return {k: float(v[j]) for j, k in enumerate(keys6)}

    def _pair(d2: np.ndarray, m: np.ndarray) -> dict:
        if int(m.sum()) < 4:
            return {"n": int(m.sum())}
        return {
            "scene_equal": _loc_bootstrap_ci(d2[m], sc_te[m]),
            "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], act_te[m]),
        }

    out_strata = {}
    for snm, msk in strata.items():
        if int(msk.sum()) == 0:
            continue
        meq = {"Last2_CV": _agg_eq(err_cv, msk), **{nm: _agg_eq(em[nm], msk) for nm in model_names}}
        mpl = {"Last2_CV": _agg_pl(err_cv, msk), **{nm: _agg_pl(em[nm], msk) for nm in model_names}}
        per_sc = {}
        for s in scenes:
            sm = msk & (sc_te == s)
            if sm.any():
                per_sc[s] = {
                    "n_windows": int(sm.sum()), "n_actors": len(set(act_te[sm].tolist())),
                    "models": {"Last2_CV": _agg_pl(err_cv, sm), **{nm: _agg_pl(em[nm], sm) for nm in model_names}},
                }
        out_strata[snm] = {
            "n_windows": int(msk.sum()), "n_actors": len(set(act_te[msk].tolist())),
            "n_scenes": len(set(sc_te[msk].tolist())),
            "maneuver_counts": {k: int(ya_np[te_ids][msk, c].sum()) for c, k in enumerate(("Start", "Stop", "Turn_Left", "Turn_Right", "Maintain"))},
            "models_scene_equal": meq, "models_pooled_window_weighted": mpl,
            "per_scene_breakdown": per_sc,
            "paired_ci": {
                "pose_gain_full_minus_m2b_nopose": _pair(em["EKR6_Full_Slot0"][:, :2] - em["EKR6_M2b_nopose_conflict"][:, :2], msk),
                "pose_gain_m1_minus_m0": _pair(em["EKR6_M1_splitpose_nonbr"][:, :2] - em["EKR6_M0_nopose_nonbr"][:, :2], msk),
                "full_slot0_minus_CV": _pair(em["EKR6_Full_Slot0"][:, :2] - err_cv[:, :2], msk),
                "m2b_nopose_minus_CV": _pair(em["EKR6_M2b_nopose_conflict"][:, :2] - err_cv[:, :2], msk),
                "full_slot0_minus_official_st": _pair(em["EKR6_Full_Slot0"][:, :2] - em["Official_SocialTransmotion"][:, :2], msk),
                "full_slot0_minus_frenet_st": _pair(em["EKR6_Full_Slot0"][:, :2] - em["Frenet_SocialTransmotion_3DPose"][:, :2], msk),
                "full_slot0_minus_frenet_hst": _pair(em["EKR6_Full_Slot0"][:, :2] - em["Frenet_HST_3DPose"][:, :2], msk),
            },
        }
    return {"n_train_windows": int(len(tr_ids)), "n_blind_windows": int(n_te), "train_kalman_cfg": kal_cfg, "strata": out_strata}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--prereg-json", type=Path, default=Path("data/annotations/wave36_blind_holdout_preregistration.json"))
    ap.add_argument("--zip-path", type=Path, default=Path("wave36_jrdb_untouched_blind_holdout.zip"))
    ap.add_argument("--epochs", type=int, default=28)
    args = ap.parse_args()

    t0 = time.perf_counter()
    prereg_bytes = args.prereg_json.read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data, blind_prov = load_jrdb_train10_and_blind3(args.repo_root)
    res = evaluate_jrdb_blind_holdout_5seed(data, args.repo_root, args.epochs, dev, SEEDS)
    summary = {
        "wave": "wave36_jrdb_untouched_blind_holdout_5seed",
        "preregistration_sha256": prereg_sha,
        "blind_vault_provenance": blind_prov,
        "results": res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    raw_b = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    sha_b = (json.dumps({"summary.json": hashlib.sha256(raw_b).hexdigest()}, indent=2) + "\n").encode("utf-8")
    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.json", raw_b)
        zf.writestr("sha256.json", sha_b)
    print(f"Saved {args.zip_path} ({args.zip_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
