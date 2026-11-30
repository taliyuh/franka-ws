"""Trajectories (CSV) for peg_search.cpp.

  python3 make_trajectory.py spiral --radius-mm 3 --pitch-um 24 -o spiral.csv
  python3 make_trajectory.py spiral --radius-mm 3 --pitch-um 24 --start-depth-mm 15 --offset-mm 1 0.5 -o spiral.csv
  python3 make_trajectory.py passes --start-depth-mm 5 --offsets-um -45 -30 -15 0 15 30 45 -o passes.csv
  python3 make_trajectory.py friction -o friction.csv
  python3 make_trajectory.py tcp-check -o tcp_check.csv

Columns: t, dx, dy, dz, rx, ry, rz (target relative to the TCP pose at program start, base
axes), press (0..1 of peg_search --press), guard (capture detection armed), segment.

  spiral     start: the peg tip touching the board (or up to approach_mm above it). Descend,
             press, arm the guard, then an Archimedean spiral of the given pitch out to the
             radius. On capture peg_search holds xy and presses the peg in.
             With --start-depth-mm D --offset-mm dx dy: start with the peg in the hole, tip D
             below the board top; lift, move to (dx, dy) from the hole and spiral about there
             (the hole is then a known -(dx, dy) from the spiral centre).
  passes     start: the peg in the hole, tip start_depth_mm below the board top (put it in by
             hand). Per offset b: lift, move to (-run_up, b), descend, press, guard, target pass
             along +x to +run_out (the lagging tip crosses x = 0 sliding), release, lift. Gives
             the capture width on the robot. On a capture peg_search presses the peg in, lifts it
             out and goes on with the next offset.
  friction   start: tip touching the board. Press and slide +x, -x, +y, -y at a slow and a fast
             speed with the guard off: the lag and the press change measure the controller
             stiffness, the arm and contact friction and the axis coupling. Also from the hole
             (--start-depth-mm, --offset-mm >= length + 15 mm, on flat board: mind the other holes).
  tcp-check  start: peg in the air. Hold still 5 s (the load check), then rotate about the TCP z axis by +-10 deg and tilt by +-5 deg
             about x and y; with the TCP at the peg tip the tip stays put (watch it, or film it).

Rows: one per straight move or hold (peg_search interpolates linearly), spirals every 10 ms.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

DT = 0.002  # shortest move
SPIRAL_DT = 0.01  # spiral rows: 20 um apart at 2 mm/s, the chord is < 1 nm off the arc beyond 0.1 mm radius
COLUMNS = "t,dx,dy,dz,rx,ry,rz,press,guard,segment"


class Builder:
  def __init__(self) -> None:
    self.rows: list[list[float]] = [[0.0] * 10]

  @property
  def pose(self) -> np.ndarray:
    return np.array(self.rows[-1][1:7])

  @property
  def press(self) -> float:
    return self.rows[-1][7]

  def add(self, pose, press: float, guard: int, segment: int, duration: float) -> None:
    """Linear move from the last row to `pose` / `press` over `duration` (one row: peg_search interpolates).

    A change of guard or segment takes effect from the last row on, as peg_search reads them from the
    row before the current time: the previous row is repeated with the new flags first."""
    last = self.rows[-1]
    if (last[8], last[9]) != (guard, segment):
      self.rows.append([last[0] + DT, *last[1:8], guard, segment])
    t0 = self.rows[-1][0]
    self.rows.append([t0 + max(duration, DT), *np.asarray(pose, float), press, guard, segment])

  def move(self, xyz, speed: float, press: float, guard: int, segment: int) -> None:
    pose = self.pose.copy()
    pose[:3] = xyz
    distance = float(np.linalg.norm(pose[:3] - self.pose[:3]))
    self.add(pose, press, guard, segment, max(distance / speed, DT))

  def hold(self, duration: float, press: float, guard: int, segment: int) -> None:
    self.add(self.pose, press, guard, segment, duration)

  def write(self, path: Path) -> None:
    rows = np.array(self.rows)
    if np.any(np.diff(rows[:, 0]) <= 0.0):
      raise RuntimeError("times must increase")
    speed = np.linalg.norm(np.diff(rows[:, 1:4], axis=0), axis=1) / np.diff(rows[:, 0])
    if speed.max() > 0.05:
      raise RuntimeError(f"faster than 50 mm/s: {speed.max()}")
    with path.open("w") as f:
      f.write(COLUMNS + "\n")
      for r in rows:
        f.write(f"{r[0]:.6f},{r[1]:.9f},{r[2]:.9f},{r[3]:.9f},{r[4]:.9f},{r[5]:.9f},{r[6]:.9f},"
                f"{r[7]:.4f},{int(r[8])},{int(r[9])}\n")
    print(f"wrote {len(rows)} rows, {rows[-1, 0]:.1f} s, to {path}")


def begin(args) -> tuple[Builder, float, np.ndarray]:
  """Start state: the board top height and the work centre (xy) relative to the program start.

  From above the board (approach_mm, default): top -approach, centre 0. From the hole
  (--start-depth-mm): lift to lift_mm above the top and move to the offset."""
  b = Builder()
  if args.start_depth_mm is None:
    if args.offset_mm is not None:
      raise SystemExit("--offset-mm needs --start-depth-mm (start in the hole)")
    return b, -args.approach_mm * 1e-3, np.zeros(2)
  if args.offset_mm is None:
    raise SystemExit("--start-depth-mm needs --offset-mm (where to search, from the hole)")
  top = args.start_depth_mm * 1e-3
  safe = top + args.lift_mm * 1e-3
  centre = np.array(args.offset_mm) * 1e-3
  lift_out(b, safe, args, 0)
  b.move([*centre, safe], args.move_speed_mm_s * 1e-3, 0.0, 0, 0)
  return b, top, centre


def lift_out(b: Builder, z: float, args, segment: int) -> None:
  """Straight up at approach speed and wait: the soft z axis (100 N/m) lags ~1 mm at 2 mm/s
  (~6 mm at 10 mm/s); peg_search fails if the tip is > --lift-tolerance below the target while it
  moves sideways."""
  b.move([*b.pose[:2], z], args.approach_speed_mm_s * 1e-3, 0.0, 0, segment)
  b.hold(1.0, 0.0, 0, segment)


def finish(b: Builder, top: float, args) -> None:
  """Release the press and go back up: to the start height, or lift_mm above the board from the hole."""
  b.hold(args.press_ramp_s, 0.0, 0, b.rows[-1][9])
  z = 0.0 if args.start_depth_mm is None else top + args.lift_mm * 1e-3
  b.move([*b.pose[:2], z], args.approach_speed_mm_s * 1e-3, 0.0, 0, b.rows[-1][9])


def press_and_settle(b: Builder, z: float, args, segment: int) -> None:
  """Descend to z at approach speed, ramp the press in, settle, arm the guard."""
  b.move([*b.pose[:2], z], args.approach_speed_mm_s * 1e-3, 0.0, 0, segment)
  b.hold(args.press_ramp_s, 1.0, 0, segment)
  b.hold(args.settle_s, 1.0, 0, segment)


def spiral(args) -> Builder:
  b, top, centre = begin(args)
  contact = top - 1e-3  # 1 mm below the board: the press, not the spring, sets the force
  press_and_settle(b, contact, args, 0)
  pitch, radius, speed = args.pitch_um * 1e-6, args.radius_mm * 1e-3, args.speed_mm_s * 1e-3
  bb = pitch / (2.0 * math.pi)
  phi = 0.0
  b.hold(0.2, 1.0, 1, 0)
  while bb * phi < radius:
    # d(arc)/d(phi) = bb sqrt(1 + phi^2)
    phi += speed * SPIRAL_DT / (bb * math.sqrt(1.0 + phi * phi))
    r = bb * phi
    pose = b.pose.copy()
    pose[:2] = centre + [r * math.cos(phi), r * math.sin(phi)]
    b.add(pose, 1.0, 1, 0, SPIRAL_DT)
  b.hold(1.0, 1.0, 1, 0)
  finish(b, top, args)
  return b


def passes(args) -> Builder:
  if args.start_depth_mm is None or args.offset_mm is not None:
    raise SystemExit("passes: --start-depth-mm is required (start in the hole); no --offset-mm (the passes cross the hole)")
  b = Builder()
  top = args.start_depth_mm * 1e-3  # board top above the start (tip in the hole)
  safe = top + args.lift_mm * 1e-3
  contact = top - 1e-3
  move = args.move_speed_mm_s * 1e-3
  lift_out(b, safe, args, 0)
  for segment, offset in enumerate(args.offsets_um):
    y = offset * 1e-6
    b.move([-args.run_up_mm * 1e-3, y, safe], move, 0.0, 0, segment)
    press_and_settle(b, contact, args, segment)
    b.hold(0.2, 1.0, 1, segment)
    b.move([args.run_out_mm * 1e-3, y, contact], args.speed_mm_s * 1e-3, 1.0, 1, segment)
    b.hold(0.5, 1.0, 1, segment)
    b.hold(args.press_ramp_s, 0.0, 0, segment)
    # Each segment ends (and so the next starts) above the board: after a capture peg_search
    # lifts the peg straight up to the next segment's first height before it moves sideways.
    lift_out(b, safe, args, segment)
  return b


def friction(args) -> Builder:
  b, top, centre = begin(args)
  if args.start_depth_mm is not None and np.linalg.norm(centre) < args.length_mm * 1e-3 + 0.015:
    raise SystemExit("friction from the hole: --offset-mm at least length + 15 mm away (peg and hole radius 6 mm,"
                     " and the lag); check that no other hole is within reach of the slides")
  contact = top - 1e-3
  press_and_settle(b, contact, args, 0)
  length = args.length_mm * 1e-3
  for speed in (1e-3, args.speed_mm_s * 1e-3):
    for direction in ([1, 0], [-1, 0], [0, 1], [0, -1]):
      start = b.pose[:3].copy()
      b.move([*(start[:2] + length * np.array(direction)), contact], speed, 1.0, 0, 0)
      b.hold(1.0, 1.0, 0, 0)
      b.move(start, speed, 1.0, 0, 0)
      b.hold(1.0, 1.0, 0, 0)
  finish(b, top, args)
  return b


def tcp_check(args) -> Builder:
  b = Builder()
  b.hold(5.0, 0.0, 0, 0)  # still: the z offset of the tip from the target is the load model error / z stiffness
  for axis, angle in ((5, 10.0), (5, -10.0), (3, 5.0), (3, -5.0), (4, 5.0), (4, -5.0)):
    pose = np.zeros(6)
    pose[axis] = math.radians(angle)
    b.add(pose, 0.0, 0, 0, abs(angle) / 5.0)
    b.hold(1.0, 0.0, 0, 0)
    b.add(np.zeros(6), 0.0, 0, 0, abs(angle) / 5.0)
    b.hold(0.5, 0.0, 0, 0)
  return b


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  sub = parser.add_subparsers(dest="kind", required=True)
  common = argparse.ArgumentParser(add_help=False)
  common.add_argument("-o", "--output", type=Path, required=True)
  common.add_argument("--press-ramp-s", type=float, default=1.0)
  common.add_argument("--settle-s", type=float, default=0.5)
  common.add_argument("--approach-mm", type=float, default=0.0, help="tip height above the board at start")
  common.add_argument("--approach-speed-mm-s", type=float, default=2.0)
  common.add_argument("--start-depth-mm", type=float, help="start with the peg in the hole, tip this deep")
  common.add_argument("--offset-mm", type=float, nargs=2, help="from the hole: work centre (dx dy) from it")
  common.add_argument("--lift-mm", type=float, default=3.0, help="from the hole: lift this far above the board")
  common.add_argument("--move-speed-mm-s", type=float, default=10.0)
  p = sub.add_parser("spiral", parents=[common])
  p.add_argument("--radius-mm", type=float, required=True)
  p.add_argument("--pitch-um", type=float, required=True)
  # 5 mm/s crosses a 0.03 mm clearance hole too fast for the peg to drop in against the arm's joint
  # friction (simulation); 2 mm/s captures.
  p.add_argument("--speed-mm-s", type=float, default=2.0)
  p = sub.add_parser("passes", parents=[common])
  p.add_argument("--offsets-um", type=float, nargs="+", required=True)
  p.add_argument("--speed-mm-s", type=float, default=2.0)
  # The tip lags the target by the friction over the lateral stiffness (~1-2 mm at 6 N, 3000 N/m):
  # the target runs past the hole by run_out so the tip crosses it while sliding steadily.
  p.add_argument("--run-up-mm", type=float, default=5.0)
  p.add_argument("--run-out-mm", type=float, default=5.0)
  p = sub.add_parser("friction", parents=[common])
  p.add_argument("--length-mm", type=float, default=10.0)
  p.add_argument("--speed-mm-s", type=float, default=10.0)
  sub.add_parser("tcp-check", parents=[common])
  args = parser.parse_args()
  builder = {"spiral": spiral, "passes": passes, "friction": friction, "tcp-check": tcp_check}[args.kind](args)
  builder.write(args.output)


if __name__ == "__main__":
  main()
