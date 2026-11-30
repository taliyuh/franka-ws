"""Summary and plots of a peg_search log (1 kHz CSV).

  python3 analyse_log.py logs/friction_log.csv [--stiffness 3000 3000 100]

Prints, by what the log contains:
  holds      target still, no press (e.g. tcp-check in the air): the tip offset from the target.
             Times the stiffness it is the force the controller does not know about, mostly a
             load (gravity) model error in z: 100 N/m * 5 mm = 0.5 N goes straight into the press.
  slides     target moving at constant velocity with the press on (friction): per direction and
             speed the steady lag along the slide (times the stiffness = the friction force),
             the sideways offset, the z force estimate and the tilt.
  captures   peg_search phases 1 (captured) and on: the depth below the contact, time to insert.
  tilt-slide phases 10-21: per line the phases, the slide travel and the depth reached.
and writes <log>.png: xy tip vs target, z, press and f_ext_fz, tilt.

f_ext is libfranka's O_F_ext_hat_K (estimated external wrench, base frame, at the TCP); its
offset in the air is the model error, so the z force is reported relative to the first second.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

TILT_PHASES = {10: "move", 11: "tilt", 12: "descend", 13: "press", 14: "settle", 15: "preload", 16: "slide",
               17: "upright", 18: "hold", 19: "release", 20: "lift", 21: "done", 22: "tare", 23: "spiral", 24: "retry",
               25: "funnel"}
TRAJ_PHASES = {0: "follow", 1: "captured", 2: "release", 3: "lift", 4: "move", 5: "hold"}


def load(path: Path) -> dict[str, np.ndarray]:
  with path.open() as f:
    names = f.readline().strip().split(",")
  data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
  if data.shape[0] < 10:
    raise SystemExit(f"{path}: only {data.shape[0]} samples")
  return {n: data[:, i] for i, n in enumerate(names)}


def vec(log, name: str) -> np.ndarray:
  return np.stack([log[f"{name}_{a}"] for a in "xyz"], axis=1)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
  """[start, end) index ranges where mask is true."""
  edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
  return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def holds(log, k: np.ndarray, dt: float) -> None:
  p, p_d = vec(log, "p"), vec(log, "p_d")
  target = np.concatenate([p_d, vec(log, "r_d")], axis=1)
  still = np.r_[True, np.all(np.abs(np.diff(target, axis=0)) < 1e-9, axis=1)] & (log["press"] == 0.0)
  rows = []
  for a, b in runs(still):
    if (b - a) * dt < 0.8:
      continue
    a2 = a + (b - a) // 2  # the second half: settled
    e = (p[a2:b] - p_d[a2:b]).mean(axis=0)
    rows.append((log["time"][a], (b - a) * dt, e))
  if not rows:
    return
  print("holds (target still, press 0): tip - target [mm] and x stiffness [N]")
  for t, d, e in rows:
    print(f"  t {t:6.1f} s ({d:4.1f} s): {e[0]*1e3:+7.3f} {e[1]*1e3:+7.3f} {e[2]*1e3:+7.3f} mm"
          f"   -> {e[0]*k[0]:+5.2f} {e[1]*k[1]:+5.2f} {e[2]*k[2]:+5.2f} N")
  ez = np.median([e[2] for _, _, e in rows])
  print(f"  median z: {ez*1e3:+.2f} mm = {ez*k[2]:+.2f} N unmodelled (+: the tip floats above the target, the "
        f"load is over-compensated; -: it sags). Over 0.3 N: fix the load (Desk end effector or --load-mass).")


def slides(log, k: np.ndarray, dt: float) -> None:
  p, p_d = vec(log, "p"), vec(log, "p_d")
  v_d = np.gradient(p_d, dt, axis=0)
  speed = np.linalg.norm(v_d[:, :2], axis=1)
  moving = (speed > 2e-4) & (log["press"] > 0.0) & (np.abs(v_d[:, 2]) < 1e-5)
  fz0 = log["f_ext_fz"][: int(1.0 / dt)].mean()
  rows = []
  for a, b in runs(moving):
    if (b - a) * dt < 1.0:
      continue
    a2 = a + (b - a) // 2
    d = v_d[a2:b, :2].mean(axis=0)
    d /= np.linalg.norm(d)
    e = (p_d[a2:b, :2] - p[a2:b, :2]).mean(axis=0)
    lag, side = e @ d, e @ np.array([-d[1], d[0]])
    tilt = np.degrees(np.linalg.norm(vec(log, "r")[a2:b], axis=1).mean())
    fz = log["f_ext_fz"][a2:b].mean() - fz0
    stick = np.std(np.linalg.norm(np.gradient(p[a2:b, :2], dt, axis=0), axis=1)) / speed[a2:b].mean()
    rows.append((log["time"][a], speed[a2:b].mean(), d, lag, side, fz, tilt, log["press"][a2:b].mean(), stick))
  if not rows:
    return
  print("slides (press on): lag along / offset across [mm], lag x k_lat [N], f_ext_fz - first 1 s [N], tilt [deg],"
        " tip speed std / target speed (stick-slip)")
  for t, s, d, lag, side, fz, tilt, press, stick in rows:
    print(f"  t {t:6.1f} s v {s*1e3:4.1f} mm/s dir ({d[0]:+.0f},{d[1]:+.0f}) press {press:4.1f} N: lag {lag*1e3:6.3f}"
          f" across {side*1e3:+6.3f} -> {lag*k[0]:5.2f} N, fz {fz:+5.2f} N, tilt {tilt:4.2f}, stick-slip {stick:4.2f}")
  print("  The lag x stiffness is the friction (contact mu*press + the arm); the simulation assumed ~0.5-1 x"
        " JOINT_FRICTION. Large stick-slip or a lag that differs a lot by direction: search slower.")


def captures(log, dt: float) -> None:
  phase, p = log["phase"].astype(int), vec(log, "p")
  if not np.any(phase == 1):
    print("captures: none")
    return
  print("captures (phase 1): depth below the tip height when the guard came on")
  for a, b in runs(phase == 1):
    # contact height: the tip about 0.5 s before the capture (on the board, sliding)
    z0 = p[max(0, a - int(0.5 / dt)), 2]
    depth = z0 - p[a:b, 2]
    f = np.linalg.norm(np.stack([log[f"f_ext_f{a_}"] for a_ in "xyz"], axis=1)[a:b], axis=1).max()
    print(f"  t {log['time'][a]:6.1f} s at {p[a, 0]*1e3:+7.2f} {p[a, 1]*1e3:+7.2f} mm (from start): depth after"
          f" {(b - a) * dt:4.2f} s {depth[-1]*1e3:5.2f} mm, max |f_ext| {f:5.1f} N, segment {int(log['segment'][a])}")


def tilt_slide(log, dt: float, peg_radius: float) -> None:
  phase, line, p = log["phase"].astype(int), log["segment"].astype(int), vec(log, "p")
  tilt = np.degrees(np.linalg.norm(vec(log, "r"), axis=1))
  for n in np.unique(line):
    m = line == n
    idx = np.flatnonzero(m)
    seq = []
    changes = idx[np.r_[True, np.diff(phase[idx]) != 0]]
    for i, c in enumerate(changes):
      end = changes[i + 1] if i + 1 < len(changes) else idx[-1] + 1
      seq.append(f"{TILT_PHASES.get(phase[c], phase[c])} {(end - c) * dt:.1f}s")
    settle = idx[phase[idx] == 14]
    text = f"line {n}: " + ", ".join(seq)
    if len(settle):
      board = p[settle[-1], 2] - peg_radius * np.sin(np.radians(tilt[settle[-1]]))
      slide = idx[np.isin(phase[idx], (16, 25))]  # slide and funnel
      travel = np.linalg.norm(p[slide[-1], :2] - p[slide[0], :2]) * 1e3 if len(slide) else 0.0
      depth = (board - p[idx, 2].min()) * 1e3
      text += f"\n    slide {travel:.1f} mm (tip), deepest tip {depth:.2f} mm below the board top"
      if len(slide):
        f = np.linalg.norm(np.stack([log[f"f_ext_f{a}"] for a in "xyz"], axis=1)[idx], axis=1).max()
        text += f", max |f_ext| {f:.1f} N"
    print(text)


def plot(log, path: Path, dt: float) -> None:
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  p, p_d, t = vec(log, "p") * 1e3, vec(log, "p_d") * 1e3, log["time"]
  p0 = p[0]
  fig, ax = plt.subplots(2, 2, figsize=(13, 9))
  ax[0, 0].plot(p_d[:, 0] - p0[0], p_d[:, 1] - p0[1], color="0.7", lw=0.8, label="target")
  ax[0, 0].plot(p[:, 0] - p0[0], p[:, 1] - p0[1], lw=0.8, label="tip")
  ax[0, 0].set_aspect("equal")
  ax[0, 0].set_title("xy from start [mm]")
  ax[0, 0].legend()
  ax[0, 1].plot(t, p_d[:, 2] - p0[2], color="0.7", label="target z")
  ax[0, 1].plot(t, p[:, 2] - p0[2], label="tip z")
  ax[0, 1].set_title("z from start [mm]")
  ax[0, 1].legend()
  ax[1, 0].plot(t, log["press"], label="press feed-forward [N]")
  ax[1, 0].plot(t, log["f_ext_fz"] - log["f_ext_fz"][: int(1.0 / dt)].mean(), lw=0.6, label="f_ext_fz - first 1 s [N]")
  ax[1, 0].plot(t, log["phase"], lw=0.8, label="phase")
  ax[1, 0].legend()
  ax[1, 1].plot(t, np.degrees(vec(log, "r")), lw=0.8)
  ax[1, 1].plot(t, np.degrees(vec(log, "r_d")), lw=0.6, ls="--")
  ax[1, 1].set_title("rotation vector from start [deg] (dashed: target)")
  for a in ax.flat[1:]:
    a.set_xlabel("time [s]")
  fig.suptitle(path.name)
  fig.tight_layout()
  out = path.with_suffix(".png")
  fig.savefig(out, dpi=110)
  print(f"wrote {out}")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("log", type=Path)
  parser.add_argument("--stiffness", type=float, nargs=3, default=[3000.0, 3000.0, 1000.0], help="x y z, N/m")
  parser.add_argument("--peg-radius", type=float, default=0.006)
  parser.add_argument("--no-plot", action="store_true")
  args = parser.parse_args()
  log = load(args.log)
  dt = float(np.median(np.diff(log["time"])))
  k = np.array(args.stiffness)
  print(f"{args.log}: {len(log['time'])} samples, {log['time'][-1]:.1f} s, dt {dt*1e3:.2f} ms")
  phases = np.unique(log["phase"].astype(int))
  names = {**TRAJ_PHASES, **TILT_PHASES}
  print("phases: " + ", ".join(f"{names.get(int(ph), ph)} {np.sum(log['phase'] == ph) * dt:.1f}s" for ph in phases))
  holds(log, k, dt)
  if phases.min() >= 10:
    tilt_slide(log, dt, args.peg_radius)
  else:
    slides(log, k, dt)
    captures(log, dt)
  f = np.linalg.norm(np.stack([log[f"f_ext_f{a}"] for a in "xyz"], axis=1), axis=1)
  print(f"max |f_ext| {f.max():.1f} N at t {log['time'][f.argmax()]:.1f} s (raw, including the model offset)")
  if not args.no_plot:
    plot(log, args.log, dt)


if __name__ == "__main__":
  main()
