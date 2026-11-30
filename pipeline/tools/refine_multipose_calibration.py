#!/usr/bin/env python3
"""Multi-pose vision + tactile hand-eye & joint-offset refinement (Option A).

Jointly refines T_link6_camera (X), camera_translation_scale, and joint_offsets_rad (J2..J6)
across multiple distinct board poses using:
  - Vision views (locate/5_fit or calibrate/6_bundle, gated at mad_px <= 0.65)
  - Clean tactile hole centres (wall touches with arm_angle == 0, corrected for round-slot d_tcp)
  - Tactile board-surface touches (peck.json touch_points)

Validates strictly with Leave-One-Pose-Out (LOPO) cross-validation using eye_in_hand's exact
locate averaging + pruning, plus held-out view-consistency on older November sessions.

Writes a drop-in calibration.json (same schema as eye_in_hand.Calibration) without overwriting
the existing calibration.json.

Run:
    /home/bartek/pose-refinement/.venv/bin/python pipeline/tools/refine_multipose_calibration.py
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

TOOLS_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = TOOLS_DIR.parent
WORKSPACE = PIPELINE_DIR.parent
sys.path.insert(0, str(PIPELINE_DIR))

from board_pipeline import eye_in_hand as eih  # noqa: E402
from board_pipeline import panda  # noqa: E402
from board_pipeline.session import sha256  # noqa: E402

SESSIONS_ROOT = WORKSPACE / "sessions"
HOLES_YAML = PIPELINE_DIR / "config" / "holes.yaml"
GRASPS_YAML = PIPELINE_DIR / "config" / "grasps.yaml"

SURF_Z = 0.025
TOP_PT = np.array([0.0, 0.0, SURF_Z, 1.0])
# TCP-frame round-slot grasp offset estimated from random-yaw campaign runs (400 runs)
D_TCP_SYMMETRIC = np.array([-0.000335, -0.000037, 0.0])

# Ground-truth board pose for 2026-11-19_eye_in_hand_2 estimated from 400 campaign runs
# (15 clean symmetric-shape holes + 200 tactile surface touches, calibrated panda_link0 frame)
T_GT_19_2 = np.array([
    [0.005101449,  0.999986978,  0.000141095,  0.488228247],
    [-0.999980608, 0.005100912,  0.003572694, -0.016446800],
    [0.003571928, -0.000159318,  0.999993608, -0.017644340],
    [0.0,          0.0,          0.0,          1.0],
])


def hole_cad_board(holes_cfg: dict, grasps_cfg: dict, hole: str) -> np.ndarray:
    hi = holes_cfg[hole]
    gh = grasps_cfg["holes"][hole]
    yaw = math.radians(hi["yaw_deg"])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([hi["x_m"] + c * gh["x_m"] - s * gh["y_m"],
                     hi["y_m"] + s * gh["x_m"] + c * gh["y_m"], SURF_Z], float)


def tip_in_tcp_from_grasps(grasps_cfg: dict, shape: str) -> np.ndarray:
    gtcp = grasps_cfg["shapes"][shape]["tcp"]
    ty = math.radians(gtcp["yaw_deg"])
    R_pt = np.array([[math.cos(ty), -math.sin(ty), 0.0],
                     [math.sin(ty),  math.cos(ty), 0.0],
                     [0.0,           0.0,          1.0]]) @ np.diag([1.0, -1.0, -1.0])
    T_pt = np.eye(4)
    T_pt[:3, :3] = R_pt
    T_pt[:3, 3] = [gtcp["x_m"], gtcp["y_m"], gtcp["z_m"]]
    return np.linalg.inv(T_pt)[:3, 3]


def load_views(sdir: Path, subdir: str, max_mad: float = 0.65, drop_cal_outliers: bool = False) -> list[dict]:
    vroot = sdir / subdir
    views = []
    for vdir in sorted(vroot.iterdir()):
        bf, jf = vdir / "board_fit.json", vdir / "joints.json"
        if not (bf.exists() and jf.exists()):
            continue
        fit = json.loads(bf.read_text())
        if float(fit.get("mad_px", 99.0)) > max_mad:
            continue
        j = json.loads(jf.read_text())
        views.append({
            "name": vdir.name,
            "q": np.asarray(j["measured_joints"], float),
            "cam_board": np.asarray(fit["T_cam_board"], float),
            "mad_px": float(fit["mad_px"]),
        })
    if drop_cal_outliers and views:
        cal = eih.Calibration.load(sdir / "calibration.json")
        ests = [cal.base_board(w["q"], w["cam_board"]) for w in views]
        m = eih.mean_transform(ests)
        views = [w for w, T in zip(views, ests) if eih.corner_distance_mm(T, m) < 5.0]
    return views


def load_pose0_campaign_gt(s19_2: Path, holes_cfg: dict, grasps_cfg: dict, max_mad: float = 0.65) -> dict:
    views = load_views(s19_2, "calibrate/6_bundle", max_mad=max_mad, drop_cal_outliers=True)
    holes_out, z_out = [], []
    for h in ["round_c3mm", "round_c0p03mm", "rectangle_c3mm", "rectangle_c0p03mm", "triangle_c0p2mm"]:
        t = json.loads((s19_2 / "targets" / f"{h}.json").read_text())
        q_raw = np.asarray(t["source"]["q_command_rad"], float)
        cad_b = hole_cad_board(holes_cfg, grasps_cfg, h)
        gt_base = (T_GT_19_2 @ np.r_[cad_b, 1.0])[:3]
        tip_off = tip_in_tcp_from_grasps(grasps_cfg, holes_cfg[h]["shape"])
        holes_out.append({
            "hole": h, "cad_b": cad_b, "gt_xy_at_dqbase": gt_base[:2],
            "q_raw": q_raw, "tip_in_tcp": tip_off,
        })
        z_out.append({
            "xy_at_dqbase": gt_base[:2], "z_at_dqbase": float(gt_base[2]),
            "q_raw": q_raw, "tip_in_tcp": tip_off,
        })
    B_init = np.asarray(json.loads((s19_2 / "board_pose.json").read_text())["T_base_board"], float)
    return {"name": "2026-11-19_eye_in_hand_2", "views": views, "holes": holes_out, "zs": z_out, "B_init": B_init}


def load_locate_tactile_session(sname: str, holes_cfg: dict, grasps_cfg: dict,
                                dq_base: np.ndarray, apply_dtcp: bool = True, max_mad: float = 0.65) -> dict:
    sdir = SESSIONS_ROOT / sname
    views = load_views(sdir, "locate/5_fit", max_mad=max_mad, drop_cal_outliers=False)
    holes_out, z_out = [], []
    for rdir in sorted((sdir / "insert").glob("20*")):
        plan = yaml.safe_load((rdir / "plan.yaml").read_text())
        if abs(float(plan.get("arm_angle_deg") or 0.0)) >= 1.0:
            continue
        summ = yaml.safe_load((rdir / "summary.yaml").read_text())
        fnd = summ.get("found") or {}
        if "wall touches" not in str(fnd.get("source", "")):
            continue
        lr = json.loads((rdir / "lift_release.json").read_text())
        peck = json.loads((rdir / "peck.json").read_text())
        h = plan["hole"]
        cad_b = hole_cad_board(holes_cfg, grasps_cfg, h)
        fxy = np.asarray(fnd["found_xy"], float)
        R_tcp = np.asarray(summ["release"]["tip_pose"], float).reshape(4, 4)[:3, :3]
        tip_off = np.asarray(summ["release"]["tip_offset_tcp_m"], float)
        q_raw = np.asarray(lr["start_q"], float)
        # Verify q_raw convention against lift_release start_pose
        pose_p = np.asarray(lr["start_pose"], float).reshape(4, 4)[:3, 3]
        if np.linalg.norm((panda.fk(q_raw + dq_base, "panda_hand_tcp") @ np.r_[tip_off, 1.0])[:3] - pose_p) > 1e-4:
            q_raw = q_raw - dq_base
        if apply_dtcp and holes_cfg[h]["shape"] != "l_shape":
            fxy = fxy + (R_tcp @ D_TCP_SYMMETRIC)[:2]
        holes_out.append({
            "hole": h, "cad_b": cad_b, "gt_xy_at_dqbase": fxy,
            "q_raw": q_raw, "tip_in_tcp": tip_off,
        })
        for pt in peck.get("touch_points") or []:
            pt = np.asarray(pt, float)
            z_out.append({
                "xy_at_dqbase": pt[:2], "z_at_dqbase": float(pt[2]),
                "q_raw": q_raw, "tip_in_tcp": tip_off,
            })
    B_init = np.asarray(json.loads((sdir / "board_pose.json").read_text())["T_base_board"], float)
    return {"name": sname, "views": views, "holes": holes_out, "zs": z_out, "B_init": B_init}


def simulate_locate(views: list[dict], X: np.ndarray, dq: np.ndarray, scale: float, sag: np.ndarray,
                    max_spread_mm: float | None = 1.5) -> tuple[np.ndarray, dict[str, float], int]:
    """Exact replica of eye_in_hand.py solve_locate (mean_transform + optional spread pruning)."""
    kept = {w["name"]: eih.camera_in_base(w["q"], X, dq, sag) @ eih.scaled(w["cam_board"], scale) for w in views}
    while True:
        mean = eih.mean_transform(list(kept.values()))
        spread = {k: eih.corner_distance_mm(T, mean) for k, T in kept.items()}
        if max_spread_mm is None or len(kept) <= 2:
            break
        worst = max(spread, key=spread.get)
        if spread[worst] <= max_spread_mm:
            break
        del kept[worst]
    return mean, spread, len(kept)


def evaluate_pose(pose: dict, X: np.ndarray, dq: np.ndarray, dq_base: np.ndarray,
                  scale: float, sag: np.ndarray, locate_prune_mm: float | None = 1.5) -> dict:
    B_loc, spreads, n_kept = simulate_locate(pose["views"], X, dq, scale, sag, max_spread_mm=locate_prune_mm)
    xy_errs = []
    for ho in pose["holes"]:
        d_fk = (panda.fk(ho["q_raw"] + dq, "panda_hand_tcp") @ np.r_[ho["tip_in_tcp"], 1.0])[:3] - \
               (panda.fk(ho["q_raw"] + dq_base, "panda_hand_tcp") @ np.r_[ho["tip_in_tcp"], 1.0])[:3]
        gt_xy = ho["gt_xy_at_dqbase"] + d_fk[:2]
        pred_xy = (B_loc @ np.r_[ho["cad_b"], 1.0])[:2]
        xy_errs.append((pred_xy - gt_xy) * 1e3)
    xy_errs = np.asarray(xy_errs, float)

    z_errs = []
    n_b = B_loc[:3, 2]
    o_b = B_loc[:3, :3] @ np.array([0.0, 0.0, SURF_Z]) + B_loc[:3, 3]
    for zt in pose["zs"]:
        d_fk = (panda.fk(zt["q_raw"] + dq, "panda_hand_tcp") @ np.r_[zt["tip_in_tcp"], 1.0])[:3] - \
               (panda.fk(zt["q_raw"] + dq_base, "panda_hand_tcp") @ np.r_[zt["tip_in_tcp"], 1.0])[:3]
        pt_xy = zt["xy_at_dqbase"] + d_fk[:2]
        gt_z = zt["z_at_dqbase"] + d_fk[2]
        pred_z = float(o_b[2] - (n_b[0] * (pt_xy[0] - o_b[0]) + n_b[1] * (pt_xy[1] - o_b[1])) / n_b[2])
        z_errs.append((pred_z - gt_z) * 1e3)
    z_errs = np.asarray(z_errs, float)
    return {
        "B_loc": B_loc,
        "views_kept": n_kept,
        "views_total": len(pose["views"]),
        "spread_med_mm": float(np.median(list(spreads.values()))),
        "spread_max_mm": float(max(spreads.values())),
        "xy_mean_mm": xy_errs.mean(axis=0).tolist(),
        "xy_2d_rms_mm": float(np.sqrt(np.mean(np.sum(xy_errs ** 2, axis=1)))),
        "z_mean_mm": float(z_errs.mean()) if len(z_errs) else None,
        "z_rms_mm": float(np.sqrt(np.mean(z_errs ** 2))) if len(z_errs) else None,
    }


def fit_multipose(train_poses: list[dict], X0: np.ndarray, dq_base: np.ndarray,
                  use_scale: bool = True, use_sag: bool = False,
                  free_dq_idx: tuple[int, ...] = (1, 2, 3, 4, 5),
                  dq_prior_mrad: float | None = 5.0, sag_prior_mrad: float | None = 3.0,
                  sigma_vis_mm: float = 1.0, sigma_xy_mm: float = 0.2, sigma_z_mm: float = 0.3):
    K = len(train_poses)
    n_sc = 1 if use_scale else 0
    n_sg = 3 if use_sag else 0
    n_dq = len(free_dq_idx)

    def unpack(v):
        X = panda.from_vec(v[:6])
        idx = 6
        Bs = [panda.from_vec(v[idx + 6 * k: idx + 6 * (k + 1)]) for k in range(K)]
        idx += 6 * K
        s = (1.0 + v[idx]) if use_scale else 1.0
        idx += n_sc
        sag = v[idx: idx + 3] if use_sag else np.zeros(3)
        idx += n_sg
        dq = dq_base.copy()
        for j, ji in enumerate(free_dq_idx):
            dq[ji] += v[idx + j]
        return X, Bs, dq, s, sag

    v0 = np.concatenate([panda.to_vec(X0)] + [panda.to_vec(p["B_init"]) for p in train_poses]
                        + [np.zeros(n_sc + n_sg + n_dq)])

    def residuals(v):
        X, Bs, dq, s, sag = unpack(v)
        out = []
        for k, p in enumerate(train_poses):
            B = Bs[k]
            B_pts = (B @ eih.POINTS)[:3]
            vw = 1e3 / (sigma_vis_mm * math.sqrt(5.0 * len(p["views"]) / 10.0))
            for w in p["views"]:
                P = (eih.camera_in_base(w["q"], X, dq, sag) @ eih.scaled(w["cam_board"], s) @ eih.POINTS)[:3]
                out.append(vw * (P - B_pts).ravel())
            hw = 1e3 / (sigma_xy_mm * math.sqrt(len(p["holes"]) / 2.0))
            for ho in p["holes"]:
                d_fk = (panda.fk(ho["q_raw"] + dq, "panda_hand_tcp") @ np.r_[ho["tip_in_tcp"], 1.0])[:3] - \
                       (panda.fk(ho["q_raw"] + dq_base, "panda_hand_tcp") @ np.r_[ho["tip_in_tcp"], 1.0])[:3]
                gt_xy = ho["gt_xy_at_dqbase"] + d_fk[:2]
                pred_xy = (B @ np.r_[ho["cad_b"], 1.0])[:2]
                out.append(hw * (pred_xy - gt_xy))
            if p["zs"]:
                zw = 1e3 / (sigma_z_mm * math.sqrt(len(p["zs"]) / 3.0))
                n_b = B[:3, 2]
                o_b = B[:3, :3] @ np.array([0.0, 0.0, SURF_Z]) + B[:3, 3]
                for zt in p["zs"]:
                    d_fk = (panda.fk(zt["q_raw"] + dq, "panda_hand_tcp") @ np.r_[zt["tip_in_tcp"], 1.0])[:3] - \
                           (panda.fk(zt["q_raw"] + dq_base, "panda_hand_tcp") @ np.r_[zt["tip_in_tcp"], 1.0])[:3]
                    pt_xy = zt["xy_at_dqbase"] + d_fk[:2]
                    gt_z = zt["z_at_dqbase"] + d_fk[2]
                    pred_z = float(o_b[2] - (n_b[0] * (pt_xy[0] - o_b[0]) + n_b[1] * (pt_xy[1] - o_b[1])) / n_b[2])
                    out.append(np.array([zw * (pred_z - gt_z)]))
        if dq_prior_mrad is not None and n_dq > 0:
            out.append((dq[list(free_dq_idx)] - dq_base[list(free_dq_idx)]) / (dq_prior_mrad * 1e-3))
        if sag_prior_mrad is not None and use_sag:
            out.append(sag / (sag_prior_mrad * 1e-3))
        return np.concatenate(out)

    sol = least_squares(residuals, v0, loss="linear", x_scale="jac")
    return unpack(sol.x)


def main() -> None:
    parser = argparse.ArgumentParser(description="Option A multi-pose eye-in-hand + joint-offset calibration")
    parser.add_argument("--base-session", default="2026-11-19_eye_in_hand_2")
    parser.add_argument("--extra-sessions", nargs="+", default=["board_pose1", "board_pose2"])
    parser.add_argument("--with-sag", action="store_true", help="Also fit 3-axis gravity mount sag")
    parser.add_argument("--dq-prior-mrad", type=float, default=5.0)
    parser.add_argument("--out", default=None,
                        help="Output calibration JSON path (default: sessions/<base>/calibration_multipose_refined.json)")
    args = parser.parse_args()

    holes_cfg = yaml.safe_load(HOLES_YAML.read_text())["holes"]
    grasps_cfg = yaml.safe_load(GRASPS_YAML.read_text())
    base_dir = SESSIONS_ROOT / args.base_session
    cal_file = base_dir / "calibration.json"
    cal_raw = json.loads(cal_file.read_text())
    dq_base = np.array([cal_raw["joint_offsets_rad"][n] for n in panda.JOINT_NAMES])
    X0 = np.asarray(cal_raw["T_link6_camera"], float)

    poses = [load_pose0_campaign_gt(base_dir, holes_cfg, grasps_cfg)]
    for sname in args.extra_sessions:
        poses.append(load_locate_tactile_session(sname, holes_cfg, grasps_cfg, dq_base, apply_dtcp=True))

    # Load 4 unseen older November sessions for zero-leakage view-consistency validation
    nov_unseen = ["2026-11-05_eye_in_hand", "2026-11-05_eye_in_hand_4",
                  "2026-11-12_eye_in_hand_2", "2026-11-19_eye_in_hand"]
    unseen_views = {nm: load_views(SESSIONS_ROOT / nm, "calibrate/6_bundle", 0.70, True) for nm in nov_unseen}

    def eval_unseen(X, dq, s, sag):
        out = {}
        for nm, vs in unseen_views.items():
            ests = [eih.camera_in_base(w["q"], X, dq, sag) @ eih.scaled(w["cam_board"], s) for w in vs]
            m = eih.mean_transform(ests)
            out[nm] = round(float(np.median([eih.corner_distance_mm(T, m) for T in ests])), 3)
        return out

    print("=== BASELINE (exact solve_locate with max_view_spread_mm=1.5) ===")
    base_evals = {}
    for p in poses:
        ev = evaluate_pose(p, X0, dq_base, dq_base, 1.0, np.zeros(3), locate_prune_mm=1.5)
        base_evals[p["name"]] = ev
        z_s = f"Z={ev['z_mean_mm']:+.2f}mm" if ev["z_mean_mm"] is not None else "Z=n/a"
        print(f"  {p['name']:24s}: kept={ev['views_kept']}/{ev['views_total']}, sp_med={ev['spread_med_mm']:.2f}mm | "
              f"XY=({ev['xy_mean_mm'][0]:+.2f},{ev['xy_mean_mm'][1]:+.2f})mm, 2D_rms={ev['xy_2d_rms_mm']:.2f}mm | {z_s}")
    base_unseen = eval_unseen(X0, dq_base, 1.0, np.zeros(3))
    print(f"  4 unseen Nov sessions spread (mm): {base_unseen} (mean={np.mean(list(base_unseen.values())):.2f}mm)")

    # Run LOPO CV with exact solve_locate pruning (1.5 mm) for BOTH M4 (no sag) and M6 (with sag)
    results_summary = {}
    for model_name, use_sag in [("M4_X_scale_dq", False), ("M6_X_scale_sag_dq", True)]:
        print(f"\n=== LOPO CV [{model_name}] (exact solve_locate pruning=1.5mm) ===")
        lopo_rows = {}
        for hold in range(len(poses)):
            tr = [poses[i] for i in range(len(poses)) if i != hold]
            te = poses[hold]
            X, _, dq, s, sag = fit_multipose(tr, X0, dq_base, use_scale=True, use_sag=use_sag,
                                             dq_prior_mrad=args.dq_prior_mrad)
            ev = evaluate_pose(te, X, dq, dq_base, s, sag, locate_prune_mm=1.5)
            lopo_rows[te["name"]] = ev
            z_s = f"Z={ev['z_mean_mm']:+.2f}mm" if ev["z_mean_mm"] is not None else "Z=n/a"
            print(f"  HELD-OUT {te['name']:24s}: kept={ev['views_kept']}/{ev['views_total']}, sp_med={ev['spread_med_mm']:.2f}mm | "
                  f"XY=({ev['xy_mean_mm'][0]:+.2f},{ev['xy_mean_mm'][1]:+.2f})mm, 2D_rms={ev['xy_2d_rms_mm']:.2f}mm | {z_s}")
        mean_xy = float(np.mean([v["xy_2d_rms_mm"] for v in lopo_rows.values()]))
        mean_z = float(np.mean([abs(v["z_mean_mm"]) for v in lopo_rows.values() if v["z_mean_mm"] is not None]))

        # Final all-pose fit
        X_f, Bs_f, dq_f, s_f, sag_f = fit_multipose(poses, X0, dq_base, use_scale=True, use_sag=use_sag,
                                                    dq_prior_mrad=args.dq_prior_mrad)
        all_evals = {p["name"]: evaluate_pose(p, X_f, dq_f, dq_base, s_f, sag_f, locate_prune_mm=1.5) for p in poses}
        unseen_f = eval_unseen(X_f, dq_f, s_f, sag_f)
        dXt = (X_f[:3, 3] - X0[:3, 3]) * 1e3
        dXr = math.degrees(Rotation.from_matrix(X_f[:3, :3] @ X0[:3, :3].T).magnitude())
        print(f"  >> LOPO mean 2D_rms={mean_xy:.2f} mm, mean |Z|={mean_z:.2f} mm")
        print(f"  >> ALL-3 exact locate: " + ", ".join(
            f"{k}: kept={v['views_kept']}/{v['views_total']} 2D={v['xy_2d_rms_mm']:.2f}mm"
            + (f" Z={v['z_mean_mm']:+.2f}mm" if v["z_mean_mm"] is not None else "")
            for k, v in all_evals.items()))
        print(f"  >> 4 unseen Nov sessions spread (mm): {unseen_f} (mean={np.mean(list(unseen_f.values())):.2f}mm)")
        print(f"  >> dX=({dXt[0]:+.2f},{dXt[1]:+.2f},{dXt[2]:+.2f})mm {dXr:.3f}deg | scale={s_f:.6f} | "
              f"sag={np.round(sag_f*1e3,2)}mrad/g | dq(mrad)={np.round(dq_f*1e3,2)}")
        results_summary[model_name] = {
            "X": X_f, "Bs": Bs_f, "dq": dq_f, "scale": s_f, "sag": sag_f,
            "lopo_mean_2d_mm": mean_xy, "lopo_mean_abs_z_mm": mean_z,
            "lopo": {k: {kk: vv for kk, vv in v.items() if kk != "B_loc"} for k, v in lopo_rows.items()},
            "all3": {k: {kk: vv for kk, vv in v.items() if kk != "B_loc"} for k, v in all_evals.items()},
            "unseen_nov_spread_mm": unseen_f,
        }

    chosen_key = "M6_X_scale_sag_dq" if args.with_sag else "M4_X_scale_dq"
    ch = results_summary[chosen_key]
    out_path = Path(args.out) if args.out else (base_dir / "calibration_multipose_refined.json")

    cal_out = {
        "setup": "eye_in_hand",
        "parent_frame": cal_raw["parent_frame"],
        "child_frame": cal_raw["child_frame"],
        "model": ["off", "scale"] + (["sag"] if args.with_sag else []),
        "T_link6_camera": ch["X"].tolist(),
        "joint_offsets_rad": {name: float(ch["dq"][k]) for k, name in enumerate(panda.JOINT_NAMES)},
        "camera_translation_scale": float(ch["scale"]),
        "mount_sag_rad_per_g": [float(v) for v in ch["sag"]],
        "intrinsics": cal_raw["intrinsics"],
        "rim_bias": cal_raw["rim_bias"],
        "T_base_board_during_calibration": ch["Bs"][0].tolist(),
        "quality": {
            "method": f"multipose_option_a ({chosen_key})",
            "poses_used": [p["name"] for p in poses],
            "lopo_mean_2d_rms_mm": round(ch["lopo_mean_2d_mm"], 4),
            "lopo_mean_abs_z_mm": round(ch["lopo_mean_abs_z_mm"], 4),
            "lopo_per_pose": ch["lopo"],
            "all_poses_locate": ch["all3"],
            "unseen_nov_sessions_spread_mm": ch["unseen_nov_spread_mm"],
            "loo_median_mm": round(ch["all3"][poses[0]["name"]]["spread_med_mm"], 4),
        },
        "source": {
            "base_calibration": str(cal_file),
            "base_calibration_sha256": sha256(cal_file),
            "extra_sessions": args.extra_sessions,
            "d_tcp_symmetric_m": D_TCP_SYMMETRIC.tolist(),
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
        },
    }
    out_path.write_text(json.dumps(cal_out, indent=2) + "\n")
    print(f"\nWrote refined calibration to: {out_path}")
    # Also test loading it with eye_in_hand.Calibration!
    cal_check = eih.Calibration.load(out_path)
    print(f"Verified eye_in_hand.Calibration.load() OK: scale={cal_check.scale:.6f}, |dq|={math.degrees(np.linalg.norm(cal_check.dq)):.3f} deg")


if __name__ == "__main__":
    main()
