"""Nominal Panda kinematics and the arm angle (the elbow's posture), same as controller/arm_angle.h.

  python3 posture.py logs/a.csv logs/b.csv ...   per log: the arm angle at the start and at the first
                                                 settle on the board, and the tip height there
  python3 posture.py --probes logs/posture_probe_*_psi*.csv
                                                 per log: every settled probe point (the tip at the end of each
                                                 tilt-slide settle, phase 14), the plane through them, and
                                                 each run's height at the first log's points

The arm angle psi: the angle about the shoulder-wrist line between the plane through it and the elbow and
the vertical plane through it; 0 = elbow straight up, + = counter-clockwise looking from the shoulder to the
wrist. A 7-joint arm holding a tip pose has one free motion (the elbow turning about that line), and psi
measures it. Shoulder: joint 2's frame origin, elbow: joint 4's, wrist: joint 6's.

The FK is checked against each log's tip p (O_T_EE from libfranka's model) and fails if they differ.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# Craig (modified) DH, Franka's documentation: a_{i-1}, d_i, alpha_{i-1}; then the flange (d 0.107).
DH = np.array([[0.0, 0.333, 0.0], [0.0, 0.0, -np.pi / 2], [0.0, 0.316, np.pi / 2], [0.0825, 0.0, np.pi / 2],
               [-0.0825, 0.384, -np.pi / 2], [0.0, 0.0, np.pi / 2], [0.088, 0.0, np.pi / 2]])
FLANGE_D = 0.107
# peg_search's --tcp tip default: the hand frame is the flange turned -45 deg about z, tip at (0, y, z) in it.
PEG_AXIS_Y, PEG_TIP_Z = -0.01649, 0.1424  # peg_search's default TCP (+0.01649 before 2026-11-21)


def _link(a: float, d: float, alpha: float, theta: np.ndarray) -> np.ndarray:
  """(n, 4, 4) RotX(alpha) TransX(a) RotZ(theta) TransZ(d)."""
  n = theta.shape[0]
  ca, sa = np.cos(alpha), np.sin(alpha)
  ct, st = np.cos(theta), np.sin(theta)
  t = np.zeros((n, 4, 4))
  t[:, 0, 0], t[:, 0, 1], t[:, 0, 3] = ct, -st, a
  t[:, 1, 0], t[:, 1, 1], t[:, 1, 2], t[:, 1, 3] = st * ca, ct * ca, -sa, -sa * d
  t[:, 2, 0], t[:, 2, 1], t[:, 2, 2], t[:, 2, 3] = st * sa, ct * sa, ca, ca * d
  t[:, 3, 3] = 1.0
  return t


def frames(q: np.ndarray) -> list[np.ndarray]:
  """q (n, 7) -> [O_T_1 ... O_T_7, O_T_F], each (n, 4, 4)."""
  t = np.broadcast_to(np.eye(4), (q.shape[0], 4, 4))
  out = []
  for i, (a, d, alpha) in enumerate(DH):
    t = t @ _link(a, d, alpha, q[:, i])
    out.append(t)
  out.append(t @ _link(0.0, FLANGE_D, 0.0, np.zeros(q.shape[0])))
  return out


def flange_to_tip(peg_axis_y: float = PEG_AXIS_Y, peg_tip_z: float = PEG_TIP_Z) -> np.ndarray:
  c, s = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
  hand = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
  tip = np.eye(4)
  tip[:3, 3] = [0.0, peg_axis_y, peg_tip_z]
  return hand @ tip


def tip_pose(q: np.ndarray) -> np.ndarray:
  return frames(q)[-1] @ flange_to_tip()


def arm_angle(q: np.ndarray) -> np.ndarray:
  """(n,) rad; fails where the shoulder-wrist line is near vertical or the arm near straight."""
  f = frames(q)
  s, e, w = f[1][:, :3, 3], f[3][:, :3, 3], f[5][:, :3, 3]
  u = w - s
  u /= np.linalg.norm(u, axis=1, keepdims=True)
  z = np.array([0.0, 0.0, 1.0])
  if np.any(np.abs(u @ z) > 0.95):
    raise ValueError("shoulder-wrist line within 18 deg of vertical: the arm angle is undefined")
  v = z - (u @ z)[:, None] * u
  v /= np.linalg.norm(v, axis=1, keepdims=True)
  el = e - s
  el -= np.sum(el * u, axis=1, keepdims=True) * u
  if np.any(np.linalg.norm(el, axis=1) < 0.05):
    raise ValueError("elbow within 5 cm of the shoulder-wrist line (arm near straight): the arm angle is undefined")
  return np.arctan2(np.sum(u * np.cross(v, el), axis=1), np.sum(v * el, axis=1))


def load(path: Path) -> dict[str, np.ndarray]:
  with path.open() as f:
    names = f.readline().strip().split(",")
  data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
  return {n: data[:, i] for i, n in enumerate(names)}


def joints(log) -> np.ndarray:
  return np.stack([log[f"q{i}"] for i in range(7)], axis=1)


def check_fk(log, path: Path, tolerance: float = 2e-5) -> None:
  """The nominal FK must reproduce the logged tip (O_T_EE): the logged tip is one fixed point on the flange,
  whatever TCP the run had (+y 16.49 mm before 2026-11-21, -y since; pipeline insert: the held peg's)."""
  idx = np.linspace(0, len(log["time"]) - 1, 50).astype(int)
  flange = frames(joints(log)[idx])[-1]
  logged = np.stack([log["p_x"], log["p_y"], log["p_z"]], axis=1)[idx]
  local = np.einsum("nji,nj->ni", flange[:, :3, :3], logged - flange[:, :3, 3])  # the tip in the flange frame
  err = np.abs(local - local.mean(axis=0)).max()
  if err > tolerance:
    raise SystemExit(f"{path}: nominal FK differs from the logged tip by {err * 1e3:.3f} mm (the TCP changed in the run?)")


def settles(log) -> np.ndarray:
  """(n, 3) the tip at the last sample of each contiguous tilt-slide settle (phase 14)."""
  idx = np.flatnonzero(log["phase"] == 14)
  if idx.size == 0:
    raise SystemExit("no settle (phase 14) in the log")
  ends = idx[np.r_[np.diff(idx) > 1, True]]
  return np.stack([log["p_x"][ends], log["p_y"][ends], log["p_z"][ends]], axis=1)


def probes(paths: list[Path]) -> None:
  reference = None
  for path in paths:
    log = load(path)
    check_fk(log, path)
    pts = settles(log)
    psi = np.degrees(arm_angle(joints(log)[np.flatnonzero(log["phase"] == 14)]))
    if len(pts) < 3:
      print(f"{path.name}: arm angle {psi.mean():+.2f} deg, only {len(pts)} settled points (no plane): " +
            " ".join(f"({q_[0] * 1e3:.2f}, {q_[1] * 1e3:.2f}, z {q_[2] * 1e3:.3f})" for q_ in pts))
      continue
    a = np.c_[pts[:, :2], np.ones(len(pts))]
    coef, *_ = np.linalg.lstsq(a, pts[:, 2], rcond=None)
    off = pts[:, 2] - a @ coef
    tilt = np.degrees(np.arctan(np.hypot(coef[0], coef[1])))
    print(f"{path.name}: arm angle {psi.mean():+.2f} deg (settles {psi.min():+.2f} .. {psi.max():+.2f}), {len(pts)} points")
    print(f"  plane: dz/dx {coef[0] * 1e3:+.2f} dz/dy {coef[1] * 1e3:+.2f} um/mm ({tilt:.3f} deg off level); "
          f"off the plane (um): " + " ".join(f"{v * 1e6:+.0f}" for v in off))
    for q_, v in zip(pts, off):
      print(f"    ({q_[0] * 1e3:7.2f}, {q_[1] * 1e3:7.2f})  z {q_[2] * 1e3:7.3f} mm")
    if reference is None:
      reference = (path.name, pts)
    else:
      at = np.c_[reference[1][:, :2], np.ones(len(reference[1]))] @ coef
      dz = at - reference[1][:, 2]
      print(f"  this plane minus {reference[0]}'s points (um): " + " ".join(f"{v * 1e6:+.0f}" for v in dz) +
            f"  (mean {dz.mean() * 1e6:+.0f})")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--probes", action="store_true", help="the probe points per log (posture_session.sh's runs)")
  parser.add_argument("logs", nargs="+", type=Path)
  args = parser.parse_args()
  if args.probes:
    probes(args.logs)
    return
  print(f"{'log':28s} {'psi start':>9s} {'psi settle':>10s} {'tip z settle':>12s}  xy settle (mm)   q0 q2 at settle (deg)")
  for path in args.logs:
    log = load(path)
    check_fk(log, path)
    q = joints(log)
    psi = np.degrees(arm_angle(q))
    # First settle on the board: tilt-slide phase 14 (settle), else the run's end.
    settle = np.flatnonzero(log["phase"] == 14)
    # The last sample of the first contiguous settle.
    i = settle[np.argmax(np.diff(np.r_[settle, settle[-1] + 2]) > 1)] if settle.size else len(q) - 1
    print(f"{path.name:28s} {psi[0]:9.2f} {psi[i]:10.2f} {log['p_z'][i] * 1e3:12.3f}  "
          f"{log['p_x'][i] * 1e3:7.1f} {log['p_y'][i] * 1e3:7.1f}   {np.degrees(q[i, 0]):6.2f} {np.degrees(q[i, 2]):6.2f}")


if __name__ == "__main__":
  main()
