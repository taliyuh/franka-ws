"""Export a path-yaw RL policy (rl_manip peg_board_env/path_yaw/rl.py, stage 1 or 2) to a per-hole path table for
`pipeline insert --path-policy` (insert.path_policy).

The policy is a contextual bandit: per hole (5 shapes x 0.2 / 1 mm) and hole error radius it gives one action, taken
once per insert. This evaluates its deterministic mean at the robot's error (--error-mm, the study's 1.25 mm) and maps
it exactly as the training env did (PathBanditEnv.paths: the same caches, quantization and caps):

  yaw    -> the slide direction: ONE lead in config/tilt_leads.yaml's format at exactly the commanded hole-frame
            direction (no symmetric copies: the policy never tried them, and on the robot the base frame breaks the
            symmetry), so insert.slide_dir_base_deg does not choose among copies; geometry by
            path_yaw/geometry.lead_geometry_d at the robot's 4 deg tilt (the study's caches). The round hole: a
            BASE-frame slide direction.
  inset  -> insert.start_in_hole_m (the corner-in lead's start inside the near rim; the same quantity), stage 2.
  push   -> recorded only: the robot's tilt_slide funnel has no feed-forward push (tilt_slide.h), so it stays as is.

Run on the training machine with rl_manip's interpreter (like extract_tilt_leads.py):

    cd ~/rl_manip_rl
    JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python <workspace>/pipeline/tools/export_path_policy.py \\
        --checkpoint logs/path_yaw_2026-12-14/rl2_s0/model_34.pt > <workspace>/pipeline/config/path_policy_rl2_s0_34.yaml
"""

import argparse
import datetime
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from peg_board_env.build_xml import build_xml
from peg_board_env.config import PegBoardConfig
from peg_board_env.insertion_rl import InsertionRLConfig
from peg_board_env.path_yaw import config as study
from peg_board_env.path_yaw.geometry import TILT_DEG, depth_of, direction, effective_band, lead_geometry_d, load_caches
from peg_board_env.path_yaw.rl import HOLES, PathBanditEnv
from peg_board_env.tilt_insertion import lead_local_point
from peg_board_env.tilt_search import TILT_SLIDE_PRELOAD, TiltSearchConfig

# The lead kind of today's lead per shape (insert.lead_kind: corner-in vs edge-in rules, line spacing caps).
KIND = {"rectangle": "corner", "triangle": "corner", "l_shape": "corner", "hexagon": "flat"}


def robot_hole(shape: str, clearance_mm: float) -> str:
    return f"{shape}_c{clearance_mm:g}mm".replace(".", "p")


def actor_mean(state: dict, obs: np.ndarray) -> np.ndarray:
    """rsl_rl MLPModel actor (Linear-ELU-Linear-ELU-Linear, no obs normalization): the deterministic action."""
    x = torch.from_numpy(obs)
    layers = sorted({int(k.split(".")[1]) for k in state if k.startswith("mlp.") and k.endswith(".weight")})
    for i, idx in enumerate(layers):
        x = x @ state[f"mlp.{idx}.weight"].T + state[f"mlp.{idx}.bias"]
        if i < len(layers) - 1:
            x = torch.nn.functional.elu(x)
    return x.detach().numpy().astype(np.float64)


def outline_text(polygon, tolerance: float = 2.0e-5) -> str:
    xy = np.asarray(polygon.simplify(tolerance).exterior.coords)[:-1]
    return "[" + ", ".join(f"[{x:.6f}, {y:.6f}]" for x, y in xy) + "]"


def geometry(scene, phi_deg: float, cfg: TiltSearchConfig):
    d = direction(phi_deg)
    lead_local = lead_local_point(scene.peg_profile, d[None])[0]
    g, region = lead_geometry_d(scene, d, depth_of(TILT_DEG, TiltSearchConfig(tilt_deg=TILT_DEG)),
                                math.radians(cfg.band_yaw_margin_deg), lead_local=lead_local)
    return d, lead_local, g, region



def lead_line(scene, shape: str, phi_deg: float, error_m: float, cfg: TiltSearchConfig) -> str:
    """One tilt_leads.yaml lead entry (extract_tilt_leads.py's fields) at hole-frame direction phi_deg."""
    d, lead_local, g, region = geometry(scene, phi_deg, cfg)
    across = np.array([-d[1], d[0]])
    head = (f"{{lead: 'dir@{phi_deg % 360.0:.1f}', kind: {KIND[shape]}, group: 0, "
            f"d_deg: {math.degrees(math.atan2(d[1], d[0])):.2f}, peg_radius_m: {float(lead_local[:2] @ d):.5f}, "
            f"lead_across_m: {float(lead_local[:2] @ across):.5f}, near_m: {g.near:.5f}, far_m: {g.far:.5f}")
    if g.band is None:
        return head + ", dips: false}"
    eff = effective_band(region, d) if region is not None else None
    width = g.band[1] - g.band[0]
    spacing_sim = min(cfg.line_spacing, cfg.band_fraction * width)
    spacing = min(cfg.line_spacing, cfg.band_fraction * (eff[1] - eff[0])) if eff else spacing_sim
    pitch = min(cfg.line_spacing, cfg.band_fraction * min(width, g.along[1] - g.along[0]))
    run_up = error_m + g.near + cfg.line_margin
    slide = run_up + error_m + g.far + cfg.line_margin - TILT_SLIDE_PRELOAD
    eff_text = f"[{eff[0]:.5f}, {eff[1]:.5f}]" if eff else "null"
    return (head + f", band_m: [{g.band[0]:.5f}, {g.band[1]:.5f}], along_m: [{g.along[0]:.5f}, {g.along[1]:.5f}], "
            f"eff_band_m: {eff_text}, lead_run_up_m: {run_up:.5f}, slide_length_m: {slide:.5f}, "
            f"line_spacing_m: {spacing:.5f}, line_spacing_sim_m: {spacing_sim:.5f}, "
            f"lines: {1 + 2 * math.ceil(error_m / spacing)}, spiral_pitch_m: {pitch:.5f}, "
            f"spiral_radius_m: {error_m + max(g.near, g.far) + cfg.line_margin:.5f}, "
            f"dip_region_m: {outline_text(region) if region is not None else 'null'}}}")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--geometric", action="store_true",
                       help="export Arm E (shortest geometric funnel with dip band >= 1 mm; omits round)")
    parser.add_argument("--error-mm", type=float, default=study.SAMPLED_ERROR_M * 1e3,
                        help="hole error radius the policy is evaluated at (default the study's 1.25 mm)")
    args = parser.parse_args()

    caches = load_caches(Path(study.OUT) / "geometry")
    cfg = TiltSearchConfig()
    error_m = InsertionRLConfig().error_radius(1.0)

    if args.geometric:
        from peg_board_env.path_yaw.final import E_MIN_BAND_MM, geometry_shortest

        print("# Generated by pipeline/tools/export_path_policy.py --geometric -- do not edit.")
        print("# Arm E (shortest geometric funnel with dip band >= 1 mm) for `pipeline insert --path-policy`:")
        print("# non-round leads replace tilt_leads.yaml's; round is omitted (keeps random base slide);")
        print("# corner-in inset and funnel push stay at pipeline defaults. Leads: path_yaw/geometry.lead_geometry_d "
              f"at {TILT_DEG:g} deg.")
        print("policy:")
        print("  mode: geometric")
        print(f"  min_band_mm: {E_MIN_BAND_MM:g}")
        print(f"  export_script_sha256: {sha256(Path(__file__))}")
        print(f"  exported: {datetime.datetime.now().isoformat(timespec='seconds')}")
        print("holes:")
        for shape, clearance in HOLES:
            if shape == "round":
                continue
            name = robot_hole(shape, clearance)
            phi, _ = geometry_shortest(shape, clearance, caches)
            yaw = float(caches[(shape, clearance)].quantize(phi))
            scene = build_xml(PegBoardConfig(nworld=1, shape=shape, target_clearance_mm=clearance))
            print(f"  {name}:")
            print(f"    sim_hole: {shape}_{clearance:g}mm")
            print("    dips: true")
            print(f"    yaw_hole_deg: {yaw:.2f}")
            print(f"    error_m: {error_m:.4f}")
            print("    leads:")
            print(f"      - {lead_line(scene, shape, yaw, error_m, cfg)}")
        return

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = {k: v for k, v in ckpt["actor_state_dict"].items() if k.startswith("mlp.")}
    out_dim = state[f"mlp.{max(int(k.split('.')[1]) for k in state)}.bias"].shape[0]
    stage = {1: 1, 3: 2}[out_dim]
    holes = np.arange(len(HOLES))
    shim = SimpleNamespace(caches=caches, stage=stage)
    obs = PathBanditEnv.observe(shim, holes, np.full(len(HOLES), args.error_mm))
    a = np.clip(actor_mean(state, obs), -1.0, 1.0)
    paths = PathBanditEnv.paths(shim, a, holes)  # the training env's own mapping

    print("# Generated by pipeline/tools/export_path_policy.py -- do not edit.")
    print("# A path-yaw RL policy's per-hole path for `pipeline insert --path-policy` (insert.path_policy): the slide")
    print("# direction (non-round: these leads replace tilt_leads.yaml's; round: slide_dir_base_deg, no random slide)")
    print("# and the corner-in start_in_hole_m. push_scale is the policy's funnel push factor: NOT applied (the robot's")
    print("# funnel has no feed-forward push). Leads: path_yaw/geometry.lead_geometry_d at the robot's tilt "
          f"{TILT_DEG:g} deg.")
    print("policy:")
    print(f"  checkpoint: {args.checkpoint}")
    print(f"  checkpoint_sha256: {sha256(args.checkpoint)}")
    print(f"  iteration: {int(ckpt.get('iter', -1))}")
    print(f"  stage: {stage}")
    print(f"  error_mm: {args.error_mm:g}")
    print(f"  export_script_sha256: {sha256(Path(__file__))}")
    print(f"  exported: {datetime.datetime.now().isoformat(timespec='seconds')}")
    print("holes:")
    for h, (shape, clearance) in enumerate(HOLES):
        name = robot_hole(shape, clearance)
        print(f"  {name}:")
        print(f"    sim_hole: {shape}_{clearance:g}mm")
        print(f"    action: [{', '.join(f'{v:.6f}' for v in a[h])}]")
        print(f"    dips: {str(bool(paths['dips'][h])).lower()}")
        if stage == 2:
            print(f"    start_in_hole_m: {paths['inset'][h]:.5f}")
            print(f"    push_scale: {paths['push'][h]:.4f}")
        if shape == "round":
            print(f"    slide_dir_base_deg: {paths['base'][h]:.2f}")
            continue
        yaw = float(paths["yaw"][h])
        print(f"    yaw_hole_deg: {yaw:.2f}")
        scene = build_xml(PegBoardConfig(nworld=1, shape=shape, target_clearance_mm=clearance))
        print(f"    error_m: {error_m:.4f}")
        print("    leads:")
        print(f"      - {lead_line(scene, shape, yaw, error_m, cfg)}")


if __name__ == "__main__":
    main()
