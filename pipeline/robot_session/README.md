# Robot session: peg search on the Panda (system 4.2.2, libfranka 0.9.2)

Everything for the robot in one folder: the Docker image with libfranka, the controller, ready
trajectories, the log analyser, and the simulation results they come from.

Moved into franka-ws (`pipeline/robot_session`, the pipeline's `insert.robot_session`) from
`rl_manip/robot_session` on 2026-11-30: the source, Docker setup, scripts and notes. `policies/`,
`trajectories/` and `logs/` stayed in `~/rl_manip/robot_session` (data, not used by the pipeline); copy
or link them here to run the README's manual sessions. Build (`--user`: the compose file's UID default is 1000):
`docker compose run --rm --user "$(id -u):$(id -g)" robot bash -c 'cmake -S controller -B build && cmake --build build -j'`.

| path | what |
|---|---|
| `docker-compose.yml`, `docker/Dockerfile` | Ubuntu 22.04 + libfranka 0.9.2 (with its examples) + Python/numpy/matplotlib |
| `controller/peg_search.cpp` | your `cartesian_impedance_control_inertia_shaped.cpp` (kept as `controller/impedance_control.cpp`) turned into a trajectory runner + the tilt-slide search; built and linked against 0.9.2 in the image |
| `controller/tilt_slide.h`, `tilt_slide_test.cpp` | the tilt-slide state machine and its toy-plant test (51 cases) |
| `make_trajectory.py` | writes trajectories; `trajectories/` has the ones for tomorrow |
| `controller/policy.h`, `policy_episode.h`, `policy_test.cpp` | the RL policy (LSTM actor) in C++, the episode around it (approach, level, settle, run), and the test against the simulated rollout |
| `policies/hexagon_849.txt`, `hexagon_849_reference.csv` | the exported hexagon policy and a simulated rollout to check it against (section 4d) |
| `controller/level_pose.cpp` | levels the peg about its tip with libfranka's internal Cartesian controller |
| `first_hole.sh` | load check + level + spiral for a first capture |
| `analyse_log.py` | summary and plot of a run's 1 kHz log |
| `controller/arm_angle.h`, `posture_test.cpp`, `posture.py` | the arm angle (the elbow's free posture), nominal Panda FK, self-motion; its test; the same in Python |
| `posture_session.sh` | the board probed at fixed arm angles (section 2c) |
| `sim_results/` | the simulation reports these settings come from |

What changed against your controller (all from simulation on the exact peg/hole model,
`peg_board_env/controller_compare.py`, `tilt_insertion.py`):

- Decoupled stiffness at the **peg tip**: K = 3000 3000 1000 N/m, 200 200 5 Nm/rad (z was 100 in simulation; on the robot joint friction sagged it 2–10 mm while the wrist pitched, so 1000 since 2026-11-02; a captured peg is pressed in with the z target following 1 mm below the tip), D = 2 sqrt(K Lambda).
  Your accel law (`Lambda G`) couples the axes. At 0.03 mm clearance it inserted 0 % in every
  condition: the peg tilts into the hole and jams. `--law accel --tcp asis` still runs it.
- The press is a feed-forward force (`--press`, N, along base -z), and the z target sits only 1 mm
  below the board. On capture the press ramps to `--insert-press` (6 N at 30 N/s).
- Capture detection (the tip drops `--guard-depth` 0.5 mm), insertion (`--insert-depth` 15 mm),
  multi-segment trajectories, and a 1 kHz log.
- Safety limits:
  - `--max-lateral-error` 30 mm and `--max-descent` 30 mm;
  - collision thresholds of 40;
  - before any sideways move after a lift, the tip must have followed the lift to within 5 mm;
  - outside a capture or insertion, the tip must never be more than 5 mm (`--lift-tolerance`)
    below its target. That catches a press with no board under it, which would otherwise drop the
    tip until the 30 mm descent limit.

  A violation ends the run with a message, and the log is still written.
- Tilt-slide mode, for 0.03 mm clearance: no trajectory file, it reacts to the contact.
- `--from-hole` / `--offset-mm`: the peg starts in the hole and moves to a known offset itself.
  Every search then has ground truth, and a run that inserts leaves the peg ready for the next one.

## 0. Setup (once)

The host needs a PREEMPT_RT kernel (`uname -v` shows `PREEMPT_RT`; this laptop has it) and a wired
link to the robot's control box. In Desk: joints unlocked, FCI active. Set the end effector to the
Franka Hand. The printed fingers and the peg (~0.1 kg) are corrected in step 2.

```bash
cd ~/rl_manip/robot_session
docker compose build
docker compose run --rm robot
```

Inside the container (`/ws` is this folder; logs land in `logs/` on the host):

```bash
cmake -S controller -B build && cmake --build build -j && ./build/tilt_slide_test && ./build/posture_test
./build/policy_test policies/hexagon_849.txt policies/hexagon_849_reference.csv
mkdir -p logs && export ROBOT=172.16.0.2
```

All three tests must print `all passed`. Set `ROBOT` to your FCI address.

For a robot PC without internet, carry the image over:

```bash
docker save peg-search-libfranka-0.9.2 | gzip > peg_image.tgz
```

Then on the robot PC: `docker load < peg_image.tgz`.

Before running anything that moves, check it with `--dry-run`: it parses everything and prints
the plan without connecting. Every motion asks for Enter first. Keep the user stop in your hand.
After each run, send me the program's printout and the log CSV.

## 1. Connection (no motion)

```bash
ping -c 3 $ROBOT
echo_robot_state $ROBOT
communication_test $ROBOT
```

`communication_test` runs a short control loop and must report almost no lost packets. If it
fails on real-time permissions, check the kernel; the compose file already sets `rtprio` and
`memlock`.

## 2. In the air: TCP, stiffness, load (~5 min)

Peg at least 5 cm above anything. `tcp_check.csv`:
- holds still for 5 s;
- rotates ±10° about z and ±5° about x and y, about the TCP (the peg tip).

Raise the gains in steps and stop at the first buzz or oscillation. `--lift-tolerance 0.01` lets
an unknown load sag the z axis (1000 N/m) by up to 10 mm without stopping the run, because
measuring that sag is the point here. Use it only in the air, without a press.

```bash
T=trajectories/tcp_check.csv
./build/peg_search $ROBOT $T logs/tcp_1500_50.csv --lift-tolerance 0.01 --stiffness 1500 1500 1000 50 50 5
./build/peg_search $ROBOT $T logs/tcp_3000_50.csv --lift-tolerance 0.01 --stiffness 3000 3000 1000 50 50 5
./build/peg_search $ROBOT $T logs/tcp_3000_100.csv --lift-tolerance 0.01 --stiffness 3000 3000 1000 100 100 5
./build/peg_search $ROBOT $T logs/tcp_default.csv --lift-tolerance 0.01
python3 analyse_log.py logs/tcp_default.csv
```

Check:
- **The tip stays put** while the hand rotates. Film it, or hold a pencil point next to the tip.
  If it circles, the TCP is wrong:
  - the peg offset sign: the default is hand -y (`--peg-axis-y -0.01649`, as franka_ws grasps, confirmed 2026-11-21; runs before that used +0.01649);
  - or Desk's end effector differs from the `F_T_NE` the program prints.
- **Load.** The analyser's `holds` line gives the z offset of the tip from the target.
  - Times 1000 N/m, that is the force the controller does not model, and it goes straight into
    the press. It also trips the lift checks above 5 mm (5 N at 1000 N/m).
  - If the tip sags (−), add load and repeat until |z| < 1 mm, e.g. `--load-mass 0.1 --load-com 0 0 0.12`
    (flange frame; m ≈ sag[m] × 1000 / 9.81, so 1 mm ≈ 100 g).
    The default `--lift-tolerance` of 5 mm needs |z| well under 5 mm. On the robot (2026-11-02) joint stiction alone held the tip up to ~2.4 mm off in z, and 9 mm while the wrist pitched about base y: tilt about base x (`--slide-dir-deg 90`).
  - If the z offsets of the holds differ by more than ~1 mm, that is z stiction against the soft
    z spring: Coulomb friction / 1000 N/m. Lifts then lag by about that much.
    - If a lift check trips while the peg is visibly out and following, raise `--lift-tolerance`
      to 0.004.
    - The search target sits 1 mm below the board, so the z spring adds ~1 N to the press at
      1000 N/m (use `--press 5` for 6 N in total, as simulated). A captured peg is pressed in with
      the target following 1 mm below the tip, so the spring never pulls back against the press.
  - If it floats (+), Desk's end effector is too heavy.
  - From then on, pass the same `--load-mass/--load-com` to every run.
- 200 Nm/rad is stiff for the wrist. The simulation needs it: at 50 Nm/rad the upright peg jams.
  - If 200 buzzes, use the highest gain that is quiet, and tell me.
  - The flat search at 0.03 mm also works at 1500 N/m; the tilt-slide needs ~3000 N/m.

Then a tilt-slide dry run in the air, to test the motion and the fail path. The peg tilts 3° and
descends by up to 7 mm. It must stop with "no board contact", or with "below the target before
the slide" if the descent stalled on friction and the press then pulled the tip down:

```bash
./build/peg_search $ROBOT tilt-slide logs/tilt_air.csv --approach 0.002 --force-sign -1
```

## 2b. Level the peg (before every board test)

Every run keeps the orientation it starts with, so a tilted start tilts the whole search. The
program prints `peg axis tilt from vertical at start` each time. The jam angle at 0.03 mm is
clearance / depth, about 0.1°.

```bash
./build/peg_search $ROBOT level logs/level_1.csv $LOAD
```

This rotates about the tip at 2°/s until the peg axis is vertical, then prints the tilt before and
after (stiction leaves ~0.5-1°). Run it after any hand guiding. `./build/level_pose $ROBOT $LOAD`
does the same with libfranka's internal Cartesian controller instead of the torque controller.

## 2c. Elbow posture: the same board read differently (~10 min)

The arm has 7 joints for a 6-number tip pose, so at any tip pose the elbow can still turn about the
shoulder-wrist line. The arm angle measures that turn: 0 is elbow straight up, which is also joint 3 at 0.
The robot computes the tip from the joint angles through its kinematic model. If that model is off, the
error depends on the joint angles, so the same tip pose reached with another elbow is reported somewhere else.

Robot logs 2026-11-21 (`python3 posture.py logs/ts21_*.csv`): after hand guiding, the arm angle ranged
from -61 to +1 deg between runs. At one rectangle spot the board top read 11.52 / 11.76 / 12.16 mm
with the arm angle at -24.2 / -24.6 / -27.6 deg.

**The fix, now the default:** `--posture arm-angle --arm-angle-deg 0`. Before any mode starts, the arm
lifts the tip `--posture-lift 0.02` m, moves along the self-motion to arm angle 0 and lowers it again,
with libfranka's internal joint position controller. The tip pose ends where it started in the model; it
asks for Enter first, and the move is logged (phases 90/91/92: up, turn, down). The run's null-space joint impedance then
pulls toward that posture (`--nullspace-scale 0.05`, as before). The posture becomes a function of the tip
pose only, whatever hand guiding (or later a vision move) left.
- **The tip must be free, with 20 mm clear above it.** The move is stiff, and the elbow's turn moves the
  real tip by the model's error: a 25 deg turn 1.7 mm above the board ran into it, hence the lift. The
  program fails if the external force is above `--posture-max-force 5` N before the move; during it, if the
  reported tip is more than `--posture-max-error 0.0015` m off the commanded one (contact holds it back) or the
  force changes by more than `--posture-max-force-change 15` N (the estimate drifts ~5 N in a free move);
  or if the peg starts seated in a hole
  (tilt-slide `--from-hole`, policy without `--board-z`). For those, seat it at the right arm angle, or pass
  `--posture start` to skip the move and pull toward the start joint angles as before.
- **Read a board z by hand only after a peg_search run** (e.g. `level`) has set the posture.

Result (2026-11-21, `posture_probe_092609`, one spot near (565, -10) mm, same board, only the elbow changed):

| arm angle | board height (4 points) | slope dz/dx, dz/dy | points off the plane |
|---|---|---|---|
| 0 | 6.84-7.43 mm | +2.2, -19.4 um/mm | +-2 um |
| -25 deg | 9.12-9.88 mm | +14.3, -14.5 um/mm | +-87 um |

The board reads 2.44 mm higher (~0.1 mm per deg), tilted 0.70 deg more about y and 0.28 deg more about x, and
no longer flat. That is the "different tilt on the same flat board". During the -25 deg probe the arm
angle drifted to -28.1 deg (0.5 deg at 0): part of the +-87 um may be that drift.

The first try (same day) held the arm angle with a null-space torque task. Joint friction stalled the
elbow 4-7 deg short, and the leftover torque pushed the tip 3 mm and 1.4 deg off on the board. In a hole
it pushed the peg out of the fingers. That is why the move now uses the internal position controller.

**The test:** the 4-point probe (`--probe-only`: probe, then a joint move back to the start joint angles, done) at several fixed arm
angles, all from one start.

1. Level the peg (`./build/level_pose $ROBOT $LOAD`). Place the tip ~5 mm (4-7 mm) above flat board, with
   nothing within 45 mm in base +x. The probe circle is 20 mm about a point 20.5 mm from the start
   along base +x.
2. Run:
   ```bash
   ./posture_session.sh
   ```
   It probes at arm angles 0, -25, 0, -25, 15 and 0, with two Enters each (the posture move, then the probe).
   The summary lists each run's `probe: board slope` and points.
   - **Same slope and height at every angle:** the posture isn't the cause.
   - **Values that differ between angles but repeat at the same angle:** the posture is the cause, and
     fixing it (the default) removes the run-to-run difference.
   Other angles: `./posture_session.sh 0 -30 0`. Another peg: `PROBE_OPTS="--peg-radius 0.0095" ./posture_session.sh`.

## 3. On the board: friction (~2 min)

Pick a flat spot with no hole within 25 mm: the slides are ±10 mm in x and y. Guide the peg
down by hand until the tip rests on the board, then:

```bash
./build/peg_search $ROBOT trajectories/friction.csv logs/friction.csv
python3 analyse_log.py logs/friction.csv
```

The run presses 6 N and slides ±x and ±y, 10 mm at 1 mm/s and then at 10 mm/s. For each slide
the analyser reports:
- the lag behind the target (× 3000 N/m = the friction force);
- the offset across the slide;
- the z force;
- the tilt;
- stick-slip.

How to use the result:

- **Search speed.** Capture at 0.03 mm is a race between the window (2 × gap / v) and the drop of
  the arm's ~8 kg z inertia against joint friction. Simulation, 6 N:
  - 1 mm/s captures up to 2× the assumed friction;
  - 2 mm/s up to 1×;
  - 3 mm/s up to 0.5×;
  - 5 mm/s needs friction under 0.25×.

  Large stick-slip (> 0.5), or a lag that differs by more than 2× between directions: use 1 mm/s.
- **Spiral radius.** The tip draws a spiral smaller than the target by the lag. So the spiral
  radius = the hole uncertainty + the lag.
- Optional, for the record: the same with your original controller, `--law accel --tcp asis`.
  Simulation: its press shifts the tip ~5 mm and tilts it ~2°.

## 4. The peg in the hole: teach once, then every test starts from there

Mark the peg 15 mm from the tip. Guide the peg into the hole by hand to the mark: the tip is
then 15 mm deep, the depth every trajectory below assumes. If it ends at another depth:
- for tilt-slide, pass `--from-hole <m>`;
- for spirals, regenerate them with `--start-depth-mm`.

Each search below starts in the hole and moves to a known offset. When it inserts, the program
prints `end: tip X mm below ...`. That is the start depth for the next run.

### 4a. Flat passes: the capture width on the robot (~3 min each)

There are 10 passes across the hole at offsets −40 … +40 µm, then 0 again. The last pass is at
0, so the run usually ends with the peg back in the hole.
- On a capture the press ramps to 6 N, the peg goes in 15 mm, lifts out, and the next pass starts.
- The run-up is 5 mm on either side in x: no other hole within ~12 mm in ±x.

```bash
./build/peg_search $ROBOT trajectories/passes_c0.03_1mms.csv logs/passes_c0.03_1mms.csv
./build/peg_search $ROBOT trajectories/passes_c0.03_2mms.csv logs/passes_c0.03_2mms.csv
python3 analyse_log.py logs/passes_c0.03_1mms.csv
```

Simulation at 0.03 mm, 6 N, 3000 N/m:
- capture half-width 16–20 µm: ±0 and ±10 capture, ±20 borderline, ±30 and ±40 miss;
- every capture inserts, in ~0.4 s, with peaks of 3–18 N.

On a 0.2 mm hole: `passes_c0.2_5mms.csv`, offsets ±250 µm. The half-width is ~110 µm.

### 4b. Tilt-slide: the 0.03 mm strategy (~20–25 s per line)

The peg:
1. lifts out of the hole;
2. goes to 14.5 mm before it along `--slide-dir-deg` (0 = base +x), offset `--hole-offset`
   across the slide (the search defaults until 2026-11-19; to repeat these runs pass
   `--lead-run-up 0.0085 --slide-length 0.018 --lines 1 --line-spacing 0.00075 --located-radius 0`);
3. tilts 3° and slides toward the hole at 2 mm/s, pressing 6 N;
4. the lead edge dips in and the far wall stops it;
5. it uprights about that edge and presses in.

The 20 mm (with the 5 mm error defaults since 2026-11-19: 30 mm) before the hole along −d must be flat board. If they are not, pick another
`--slide-dir-deg`.

```bash
for off in 0 0.0003 -0.0003 0.0005 -0.0005 0.0007; do
  ./build/peg_search $ROBOT tilt-slide logs/tilt_off${off}.csv --approach 0.003 --force-sign -1 --from-hole 0.015 --hole-offset $off
done
python3 analyse_log.py logs/tilt_off0.csv
```

Each run prints the line outcome and the end depth. If it did not insert, guide the peg back in
before the next run.
- If the end depth is not about 15 mm, change `--from-hole`.
- Then several lines, for a larger error: line offsets 0, +0.75, −0.75, +1.5, −1.5 mm, about 20 s each.

```bash
./build/peg_search $ROBOT tilt-slide logs/tilt_5lines_1.2mm.csv --approach 0.003 --force-sign -1 --from-hole 0.015 --hole-offset 0.0012 --lines 5
```

What the simulation predicts and what the outcomes mean:
- **Simulation** (0.03 mm, 3000 N/m, 200 Nm/rad, joint friction 0–1×): one line inserts holes
  within about ±0.6 mm across; peaks 8–16 N within ±0.5 mm.
- **missed**: no stall within the slide.
- **shallow**: a stall on the flat board.
  - stick-slip: try `--stall-fraction 0.1`;
  - an unlevel board: raise `--trust-depth`.
- **jammed**: upright but not in.

### 4b-2. Tilt-slide on our arm (2026-11-12)

Settings that worked (hexagon 3 mm: 5/7 inserted, 1 mm: 1/1, placed by hand 14.5 mm before the hole
along -y, flats aligned by eye, the board clamped):
`--slide-dir-deg 90` (tilting about base y vibrates at ~45 Hz in the wrist), `--stiffness 3000 3000 2000 200 200 5`
and `--contact-force 6` (at 1000 N/m z stiction stalls the descent in the air and passes for contact),
`--load-mass 0.68 --load-com 0.02 -0.10 -0.12`. Start the tip within `--approach` of the board.

Tight round holes, from the hole (seat the peg by hand, `--from-hole` = its depth):

```bash
./build/peg_search $ROBOT tilt-slide logs/r02_fh_1.csv --from-hole 0.015 --approach 0.004 --lift-tolerance 0.002 \
  --start-upright --tilt-deg 4 --lines 5 --line-spacing 0.0005 --slide-dir-deg 90 --force-sign -1 \
  --stiffness 3000 3000 2000 200 200 5 --contact-force 6 $LOAD
```

The commanded tilt is only about half tracked against the wrist's stiction (3 deg gave ~1.5 deg), hence 4.

### 4b-3. Tilt-slide with the simulation teacher's hold (test 2026-11-19)

New since 4b-2 (`tilt_slide.h`, from `peg_board_env/tilt_search.py`, which in simulation with yaw errors up
to ±1° and the hole anywhere within 5 mm of where it is believed inserts the L-shape 0.97 / 0.97 / 0.88 at
3 / 1 / 0.2 mm and the hexagon, triangle and rectangle every time, `logs/radius`):
the upright levels the measured tilt before the hold, the hold's yaw target follows the measured yaw, a
stalled hold wiggles the tilt (0.5° circle at 1 Hz, phase 18), then sweeps the yaw, then retries; jam
depth 1 mm (was 3), shallow time 4 s (was 2), hold timeout 40 s (was 20). See Reference > Tilt-slide mode.
None of it has run on the robot. The toy plant (`./build/tilt_slide_test`, 51 cases) passes.

The search covers a 5 mm hole error (2026-11-19; the robot's is 1-3 mm): per shape, the line start before
the expected hole (`--lead-run-up`), the line length (`--slide-length`) and the lines or spiral are the
simulation's, `python -m peg_board_env.tilt_search --shape <s> --clearances-mm <c> --screen` (columns
run-up, slide, spacing, lines, pitch, radius of the lead's row; values below are the 1 mm hole's or the
0.2 mm hole's, whichever searches more). The defaults are the round peg's. `--hole-offset <m>` (across the
slide) and `--hole-offset-along <m>` (along it, +: the expected hole is closer than the hole) place the
start as if the hole were believed off by that much; the cases below go up to 5 mm.

After a jammed line (the peg reached the hold, so the hole is where the tip held) the next lines, or the
spiral, search only `--located-radius 0.002` m about the tip's position at the hold's start: line offsets
from 0 again (the first line goes through it), run-up, slide length and spiral radius each shortened by
`--hole-error 0.005` minus that (the error they were sized for). If those lines all miss (the spiral passes
its radius), the 5 mm search starts again. The end line prints the located searches and how many missed.
`--located-radius 0`: the next line of the 5 mm search, as before. Simulation (`tilt_search.py`
`located_radius`, L-shape and round at 3 / 1 / 0.2 mm): the same success as without it (it started in 4
of 192 episodes, all deep jams that did not free); it is for the time the robot's jams cost.

A spiral now starts with an approach along the slide from the lines' start to its centre (as in
simulation since 2026-11-15): the board reference is taken on the board there, not in the hole, which a
descent at the centre lowered the lead into (the located spiral always starts over the hole).

Always pass a yaw stiffness the sweep can use: `--stiffness 3000 3000 2000 200 200 30` (5 Nm/rad, as in
4b-2, does not move joint 7). Dry-run each command first (`--dry-run`).

**1. Hexagon (the 4b-2 setup), from the hole, offset 0.** The line goes straight back in, so this checks
the levelling and the hold. Then repeat with offsets.

```bash
H="--from-hole 0.015 --approach 0.004 --lift-tolerance 0.002 --start-upright --tilt-deg 4 --slide-dir-deg 90 \
  --peg-radius 0.0085 --force-sign -1 --stiffness 3000 3000 2000 200 200 30 --contact-force 6 $LOAD \
  --spiral-pitch 0.0043 --spiral-radius 0.017 --lead-run-up 0.017 --slide-length 0.033 --lines 3"
./build/peg_search $ROBOT tilt-slide logs/ts19_hex1_off0.csv $H --hole-offset 0
./build/peg_search $ROBOT tilt-slide logs/ts19_hex1_off05.csv $H --hole-offset 0.0005
./build/peg_search $ROBOT tilt-slide logs/ts19_hex02_off0.csv $H --hole-offset 0      # 0.2 mm hole
# The robot's 1-3 mm hole error, then the 5 mm the search covers:
./build/peg_search $ROBOT tilt-slide logs/ts19_hex02_off3.csv $H --hole-offset 0.003
./build/peg_search $ROBOT tilt-slide logs/ts19_hex02_off3a.csv $H --hole-offset-along 0.003
./build/peg_search $ROBOT tilt-slide logs/ts19_hex02_off3b.csv $H --hole-offset -0.002 --hole-offset-along -0.002
./build/peg_search $ROBOT tilt-slide logs/ts19_hex02_off5.csv $H --hole-offset 0.004 --hole-offset-along -0.003
```

**2. L-shape.** Geometry (the simulation's, `tilt_search.py` lead `corner@225`):
- The TCP must be the L's area centroid: 5.5 mm from the long arm's outer edge and 10.7 mm from the
  short arm's outer edge (outer arms 25 and 15 mm, widths 8 and 7). Set `--peg-axis-y` / `--peg-tip-z`
  for that grasp.
- `--slide-dir-deg`: the bisector, in the base frame, of the long arm's direction and the short arm's
  direction (each from the outer corner toward the arm's end).
- The lead is the inner corner at the end of the long arm: 11 mm ahead of the centroid along the slide
  (`--peg-radius 0.011`; 10.8-11.3 in simulation, by clearance) and 8.3 mm to its left, seen from above
  looking along the slide (`--lead-across 0.0083`; to the right: `-0.0083`).
- Simulation used lines for the L-shape (spiral was worse there): `--pattern lines`.

```bash
L="--from-hole 0.015 --approach 0.004 --lift-tolerance 0.002 --start-upright --tilt-deg 4 --slide-dir-deg <bisector> \
  --peg-radius 0.011 --lead-across 0.0083 --pattern lines --force-sign -1 --stiffness 3000 3000 2000 200 200 30 \
  --contact-force 6 $LOAD --lines 3 --line-spacing 0.005 --lead-run-up 0.0196 --slide-length 0.0386"
./build/peg_search $ROBOT tilt-slide logs/ts19_L1_off0.csv $L --hole-offset 0            # 1 mm hole
./build/peg_search $ROBOT tilt-slide logs/ts19_L1_off05.csv $L --hole-offset 0.0005
./build/peg_search $ROBOT tilt-slide logs/ts19_L02_off0.csv $L --hole-offset 0           # 0.2 mm hole
# The robot's 1-3 mm hole error, then the 5 mm the search covers (lines 5 mm apart: the corner dips over a
# ~20 mm wide band):
./build/peg_search $ROBOT tilt-slide logs/ts19_L02_off3.csv $L --hole-offset 0.003
./build/peg_search $ROBOT tilt-slide logs/ts19_L02_off3a.csv $L --hole-offset-along 0.003
./build/peg_search $ROBOT tilt-slide logs/ts19_L02_off3b.csv $L --hole-offset -0.002 --hole-offset-along -0.002
./build/peg_search $ROBOT tilt-slide logs/ts19_L02_off5.csv $L --hole-offset 0.004 --hole-offset-along -0.003
```

**3. The other shapes** (simulation, yaw error ±1°, 5 mm hole error, 3 / 1 / 0.2 mm: round 1.0 / 0.94 /
0.56 (the 0.2 mm hole: out of time searching, 0.33 with the hole 4-5 mm off), triangle 1.0, rectangle - /
1.0 / 1.0; the 3 mm rectangle hole is not in the simulation). As the hexagon's command, with:

| shape | TCP | `--slide-dir-deg` | lead | `--peg-radius` | `--lead-across` | `--pattern` |
|---|---|---|---|---|---|---|
| round | the centre | any | the rim along the slide | 0.006 | 0 | lines |
| hexagon | the centre | a flat's outward normal | that flat | 0.0085 | 0 | spiral |
| triangle | the centre | toward a corner | that corner | 0.009 | 0 | spiral |
| rectangle (16 x 12) | the centre | the bisector of a corner's two flat normals (45°, not the diagonal) | that corner, 1.4 mm right of the slide line | 0.0095 | -0.0014 | spiral |
| L-shape | the area centroid | see 2 | see 2 | 0.011 | 0.0083 | lines |

`--peg-radius` is the lead's distance from the TCP along the slide (simulation's, with the corner fillets);
left / right are seen from above looking along the slide. The 5 mm hole error search (m):

| shape | `--lead-run-up` | `--slide-length` | lines: `--line-spacing` x `--lines` | spiral: `--spiral-pitch`, `--spiral-radius` |
|---|---|---|---|---|
| round | 0.0145 (the default) | 0.028 (the default) | 0.00108 x 11 (the default) | - |
| hexagon | 0.017 | 0.033 | - | 0.0043, 0.017 |
| triangle | 0.0135 | 0.0305 | - | 0.005, 0.018 |
| rectangle | 0.0182 | 0.0354 | - | 0.005, 0.0182 |
| L-shape | 0.0196 | 0.0386 | 0.005 x 3 | - |

With a spiral `--lines` is the number of attempts (3 above). Searching a 5 mm error takes longer: a line is
`--slide-length` / 2 mm/s (14-19 s), a spiral out to its radius 1-2 min.

What to look at:
- The end line prints the wiggles, yaw sweeps and retries of the run and the final yaw target.
- In the log, during phase 18, `r_d` x/y circles ±0.5° at 1 Hz while wiggling, and `r_d` z follows `r` z
  (the yaw follow), except during a sweep, where it leads `r` z by up to 4.8° at 30 Nm/rad.
- Wrist vibration while wiggling (~30–45 Hz, as with tilts about base y): `--wiggle-amp-deg 0.25`, or 0
  to switch it off. A sweep that turns the peg against the walls too hard: `--sweep-range-deg 0`.
- To compare with the old hold: `--wiggle-amp-deg 0 --sweep-range-deg 0 --no-hold-yaw-follow
  --hold-tilt-leak 0 --upright-settle 0 --jam-depth 0.003 --post-upright 2`.

### 4c. Spiral from the hole (the fallback, for comparison)

The spiral is centred at the offset, and the hole is at minus the offset from it.

```bash
./build/peg_search $ROBOT trajectories/spiral_c0.03_r2_from_hole_0.5_-0.3.csv logs/spiral_r2.csv
./build/peg_search $ROBOT trajectories/spiral_c0.03_r3_from_hole_1.0_0.5.csv logs/spiral_r3.csv
```

- `spiral_c0.03_r2_from_hole_0.5_-0.3.csv`: 4.7 min.
- `spiral_c0.03_r3_from_hole_1.0_0.5.csv`: 10 min. Simulation: an R 3 mm spiral inserts 83–100 %
  of holes within 2 mm, after a median of ~6.5 min.

For the 0.2 mm hole (100 s). Search light and insert at 6 N: this is best for every controller
in simulation, 90–92 % with 3000 N/m.

```bash
./build/peg_search $ROBOT trajectories/spiral_c0.2_r5_from_hole_2_-3.csv logs/spiral_c0.2.csv --press 2 --insert-press 6
```

Other offsets:

```bash
python3 make_trajectory.py spiral --radius-mm 3 --pitch-um 24 --start-depth-mm 15 --offset-mm DX DY -o trajectories/my_spiral.csv
```

- Pitch: 24 µm at 0.03 mm, 160 µm at 0.2 mm, i.e. 1.6 × the radial gap.
- Speed: 2 mm/s; 1 mm/s if the friction test says so.
- Spirals and friction also run from above the board (no `--start-depth-mm`): start with the tip
  resting on the board. Those are `spiral_c0.03_r2.csv`, `spiral_c0.03_r3.csv`, `spiral_c0.2_r5.csv`
  and `friction.csv`.

### 4d. RL policy (hexagon), from above the hole: the recipe that inserts

The PPO policy trained in simulation (`peg_board_env/insertion_rl.py`, hexagon) runs in
`peg_search policy`. Its network (`policies/hexagon_849.txt`, from `peg_board_env/export_policy.py`)
runs in C++ at 15 Hz and sets the impedance target from the measured pose, velocity and tared force.

Robot result (2026-11-05, 1 mm hexagon hole, the command below): the peg went in 5 of 7 times when
placed within ~3 mm of the hole, 0 of 3 beyond 4 mm (the search reaches about +-2.5 mm on this arm).

**Once after a build** (no robot): the C++ observation, network and target must reproduce the
simulated rollout.

```bash
./build/policy_test policies/hexagon_849.txt policies/hexagon_849_reference.csv
```

It must print `all passed`. If it once fails with "the policy's previous step is still computing",
rerun it: the toy test runs faster than real time and is sensitive to a busy CPU.

**Once per robot:**

1. **Load** (section 2): `export LOAD="--load-mass <kg> --load-com <x> <y> <z>"` (flange frame, the
   mass beyond Desk's Franka Hand). Ours, with a wrist camera: `--load-mass 0.590 --load-com 0.0498 0.0012 0.0453`.
   With nothing beyond the hand, `export LOAD=""`.
2. **Force sign**: rest the tip on flat board, no hole within 10 mm; it prints `--force-sign +1` or `-1`
   (ours is `-1`):

   ```bash
   ./build/peg_search $ROBOT force-sign logs/force_sign.csv $LOAD
   ```

**Every hole:**

1. **Board z.** Hand-guide the tip onto flat board at least 1 cm from any hole edge (a touch near
   the hole dips in and reads low), let go, read the tip height:

   ```bash
   echo_robot_state $ROBOT | head -n1 | python3 -c "import json,sys; s=json.loads(sys.stdin.readline()); print('board z', s['O_T_EE'][14])"
   ```

   `O_T_EE` already includes peg_search's tip TCP once peg_search has run since the robot booted.
2. **Level** the peg (2b): `./build/peg_search $ROBOT level logs/level_1.csv $LOAD`.
   Under ~1 deg is good; if it stays above ~1.5 deg the peg is crooked in the fingers: re-grip.
3. **Place** by hand: the tip **5-15 mm above the board**, within **~2-3 mm of the hole centre**,
   hexagon flats lined up with the hole by eye. If the run says a joint is near its limit, turn
   the hand the other way (the hexagon repeats every 60 deg).
4. **Run** (put your board z and log name in):

   ```bash
   ./build/peg_search $ROBOT policy logs/rl_1.csv $LOAD --policy-file policies/hexagon_849.txt \
     --force-sign -1 --clearance-mm 3 --episode-steps 900 \
     --untrained-stiffness --stiffness 3000 3000 1000 200 200 30 --board-z <board z>
   ```

   It prints the believed hole and yaw, then waits for Enter. Ctrl+C at that prompt is safe
   (nothing moved). **Do not Ctrl+C during the run**: it kills the program before the log is
   written. Use the user stop: the run then fails and still writes the log.

What the run does: approach (target down at 3 mm/s with a 6 N press until the tip is 3 mm above
the board or stalls there), level (turn the target upright at the believed yaw), settle 1 s (tare
the force estimate in the air), bias (cancel the tare's z with a feed-forward press), then the
policy for `--episode-steps` x 66 ms, then hold 1 s. It prints the final depth and whether it
passed the simulation's success test (deeper than 14.4 mm).

Why each flag (all from robot runs on 2026-11-05):
- `--clearance-mm 3` on the 1 mm hole: it only sets the placement error the policy is told
  (1.5 mm RMS instead of 0.5); the policy then searches wider. Nothing else depends on it.
- `--episode-steps 900` (60 s instead of the trained 20 s): insertions took 6-45 s. The observation
  has no time in it.
- `--stiffness ... 30 --untrained-stiffness`: the trained yaw stiffness 5 Nm/rad never broke the
  last joint's stiction (yaw moved < 1 deg of the policy's +-4 deg). At 30 it follows.
- Defaults that matter: `--cutoff-hz 1000` (libfranka's torque filter off; 50 and 100 Hz made the
  wrist vibrate at ~30 Hz into the speed guard whenever it turned), the orientation target turns
  at most 0.15 rad/s, `--fixed-orientation` (keep the start orientation, drop the policy's tilt and
  yaw) is no longer needed.

The run stops (log written) on: tared force above `--max-force` (30 N), the tip below the policy's
box, tip or rotation speed above 50 mm/s / 0.3 rad/s, a joint within 0.15 rad of its limit at the
start, the tip more than 3 mm off the start height after the approach. Log phases: 35 approach,
36 level, 32 settle, 37 bias, 33 policy, 34 hold; `segment` is the policy step, `p_d` the target.

The older seated start (`--from-hole 0.015 [--hole-offset-xy dx dy] [--yaw-offset-deg a]` instead
of `--board-z`) lifts out of the hole to a known error first; it was not used for the result above.

## Suggested order and time

| # | test | time | go on if |
|---|---|---|---|
| 1 | connection | 5 min | `communication_test` clean |
| 2 | tcp-check ×4 + load | 15 min | the tip stays put, \|z\| < 1 mm, no buzz at the gains used |
| 3 | tilt-slide in the air | 2 min | "no board contact" after the descent |
| 4 | friction | 5 min | lag and stick-slip read, speed picked |
| 5 | passes 0.03, 1 then 2 mm/s | 10 min | captures near 0 insert |
| 6 | tilt-slide offsets 0 … ±0.7 mm | 15 min | insertion within ±0.5 mm |
| 7 | tilt-slide 5 lines, 1.2 mm off | 5 min | |
| 8 | spirals R 2 / R 3 | 15 min | for comparison |
| 9 | 0.2 mm hole: passes, spiral | 10 min | |

## Reference

### Trajectory mode

```
peg_search <robot-ip> <trajectory.csv> <log.csv> [options]
```

Options come after the log path. Defaults first:
- `--law stiffness|accel`, `--stiffness 3000 3000 1000 200 200 5` (N/m, Nm/rad),
  `--accel-gains 200 200 10 200 200 15` (1/s², your law), `--damping-ratio 1.0`
- `--tcp tip|asis`: the EE at the peg tip, from Desk's `F_T_NE` and `--peg-tip-z 0.1424
  --peg-axis-y -0.01649` (hand frame; +0.01649 until 2026-11-21), `--peg-axis-x 0`; or your `setEE` 0.16 m along NE z.
- `--press 6`, `--insert-press 6`, `--insert-press-rate 30` (N, N/s)
- `--load-mass`, `--load-com x y z` (beyond the Desk end effector)
- `--guard-depth 0.0005`, `--insert-depth 0.015`, `--capture-timeout 3`
- `--posture arm-angle|start` (default arm-angle, section 2c), `--arm-angle-deg 0` (or `start`: keep the
  start's), `--posture-joint-speed 0.15` (rad/s, peak), `--posture-max-force 5` (N, before the move),
  `--posture-max-error 0.0015` (m), `--posture-max-force-change 15` (N),
  `--posture-lift 0.02` (m)
- `--nullspace-scale 0.05`: the null-space joint stiffness as a fraction of impedance_control.cpp's (75 75 50 50 40 25 25 Nm/rad; damping kept). The full gains pulled the tip back toward the start pose on the robot.
- The log has two more columns: `psi`, `psi_d` (arm angle and the posture move's target, rad; NaN with `--posture start`).
- tilt-slide `--probe-only`: the probe, then a joint move (internal controller: up 10 mm, across, down) back to the start joint angles, done (section 2c). The torque controller's own return sagged 4-5 mm against joint friction.
- `--lift-tolerance 0.005`, `--max-lateral-error 0.03`, `--max-descent 0.03` (m),
  `--collision-force 40`, `--dry-run`

### Tilt-slide mode

```
peg_search <robot-ip> tilt-slide <log.csv> --approach <m> --force-sign <+-1> [options]
```

Options:
- Start:
  - `--force-sign` (required, from `force-sign`): before the first line the peg holds still 1 s in the air
    and the force estimate's z is cancelled by a bias press for the rest of the run (as in policy mode;
    above 8 N it fails: load model?).
  - Untilted is the peg axis straight down at the start yaw (the board top must be horizontal); a start
    tilt up to `--max-start-tilt 0.035` rad is turned out at the tilt rate, more fails (level first).
  - `--approach`: the tip face above the board at start, at most. The descent is guarded: it stops
    when the board holds the tip up by `--contact-detect 0.0025` m more than at the start and the external
    force estimate along z changed by `--contact-force 2` N (joint stiction alone stalls the tip in the air
    with a 3 mm lag but moves the estimate only ~1 N).
  - `--from-hole <depth>`, `--hole-offset <m>`, `--hole-offset-along <m>`: start in the hole instead, as if the
    expected hole were that far across / along the slide (+: closer) from it. `--start-upright` (from the hole
    only): the seated peg's orientation is upright, not the kinematics' vertical (0.5-1.5 deg off on our arm).
  - Lifts (out of the hole, between lines): up to `--lift-force 8` N feed-forward up while the tip lags the
    target by 0.5-1.5 mm, less as it rises faster (0 at 20 mm/s), slewed at 40 N/s (robot 2026-11-12: the
    z spring alone stalled 7 mm short on joint stiction). Before any sideways move the tip must be within
    `--lift-tolerance` of the lift height and 0.5 mm above the board top. Keep `--lift-tolerance` below
    `--approach` anyway (`--approach 0.004 --lift-tolerance 0.002`).
  - A tip 0.5 mm below the detected contact within the first 2 mm of the slide throws (a stiction stall
    taken for contact; or the lead started over the hole: start further back).
  - Otherwise, start with the tip centre `--lead-run-up` + `--peg-radius` (20.5 mm) before the expected hole
    along the slide. `--start-above-hole` (2026-11-19, restored 2026-11-21: the posture work had dropped it):
    the tip starts over the expected hole instead (within `--approach` above the board) and moves to the
    search itself, centred where the tip started. `--hole-xy <x> <y>` (base frame, m): the expected hole there,
    the tip anywhere above the board.
  - For franka_ws `pipeline insert` (2026-11-21), which runs several of these in a row:
    `--located-xy <x> <y>` starts with the located search (as after a jam) about an earlier run's belief,
    `--located-radius` about it, then the `--hole-error` disc about `--hole-xy`; `--board-plane <x> <y> <z>
    <dz/dx> <dz/dy>` takes an earlier run's probed plane instead of probing; `--lift-at-end` lifts a run that
    did not insert back to its start height; `--result <file.json>` writes the outcome, the tip at the last
    hold's start, the lead at the last dip, the plane and the plunge's result (also when the run fails);
    `--plunge <board z>` (`--plunge-in-depth 0.003`): after the tare, straight down at the start xy until contact:
    `--insert-depth` below that board z is inserted, a contact the in-depth below it the hold, else the board (back
    up to the start height, then the probe and the search); `--yes`: no Enter;
    `--board-z <z>` (vision's board top; else the `--plunge` z): a descent's contact (plunge, probe, lines)
    counts only with the tip stopped (its z speed below a quarter of the approach speed) and the lead within
    `--board-window 0.0025` above that board (the probed plane once known), or a lag beyond
    `--contact-lag-cap 0.008` anywhere. Robot 2026-11-21 (hexagon_c3mm, folded near the base): in free air the
    tip trailed a descending target by 3-5 mm (16 mm from 40 mm up) and the force estimate moved ~6 N with it,
    so lag + force change alone took the air for the board 15-40 mm above it. Since 2026-11-21 a descent ends on
    the tip's travel (approach + 10 mm), not the target's; the target runs at most `--descent-max-lead 0.009` below
    the tip, and a tip lagging it by `--air-push-lag 0.002` in the air gets a push down growing at
    `--air-push-rate 10` N/s to `--air-push-max 8` N (0: none; the simulation's air push), held until contact;
    a tip that does not move at that lead for `--descent-stall-time 3` s throws (the result's `air_push_peak_n`).
    Robot 2026-11-21, triangle_c1mm attempts 2-5: the target used up its 17.5 mm with the tip 9 mm behind it and
    1.9 mm above the board ("no board contact" four times);
    `--line-centre <m>`: the lines' (and the spiral's) centre across the slide from the expected hole (pipeline
    insert: the dip band's middle less `--lead-across`; the L-shape's lines sit 8.5 mm across); `--line-offsets
    a,b,c` (m, from that centre): the disc search's lines at these offsets in this order instead of 0, +s, -s, ...,
    the run ends once they are used (a jam's located search still runs in between; lines only) — pipeline insert's
    belief grid plans them;
    `peg_search $ROBOT lift <log> --lift-m 0.15 [--yes]`: the tip straight up with the internal joint position
    controller (stops if the reported tip falls 1.5 mm behind: held back); a negative `--lift-m` (to -0.05)
    goes down (insert: back to the start height after a failed run);
    `--peg-axis-x`: the tip's hand-frame x (rectangle and L pegs).
  - `peg_search $ROBOT centre <log> --board-z <z> --centre-dirs-deg a,b,c,... [--centre-reach 0.004]
    [--result f.json] [--yes]` (pipeline insert, 2026-11-21: after an insertion, before the release; not yet run on
    the robot): the peg in the hole (the tip at least `--centre-min-depth 0.005` below the board), the tip moves
    straight along each base direction (internal joint position controller, orientation kept) at `--centre-speed
    0.001` until it touches a wall: the torque-sensor wrench's change faster than its 0.25 s mean by
    `--centre-contact-force 5` N after `--centre-free-travel 0.0002`, or the tip `--centre-max-error 0.0003`
    behind the command along the move; then back to the start. The result's `touches` (each direction's contact
    and tip): pipeline insert fits the hole centre to them (board_pipeline/holefit.py). Logged as phase 95 (touch)
    and 94 (back). The thresholds are peck's, untested sideways: check centre.csv on the first runs.
  - `peg_search $ROBOT peck <log> --board-z <z> --hole-xy <x> <y> [--result f.json] [--yes]` (pipeline insert, holes
    with >= 2 mm clearance; 2026-11-21): position-controlled pecks (internal joint position controller, peg turned
    upright, straight-line moves) over a hexagonal grid `--peck-spacing 0.0017` within `--peck-radius 0.006` of the
    hole, nearest first: `--peck-hover 0.006` above the board, down at `--peck-speed 0.003` until contact (the force
    estimate's change faster than its 0.25 s mean by `--peck-contact-force 6` N after `--peck-free-travel 0.0025`,
    or the tip held back 1 mm) or the tip `--insert-depth` below the board (inserted: it stops there). A contact
    more than 2 mm above the board is taken for the estimate in the air (on down); one `--peck-in-depth` below it is
    stuck (up 2.5 mm, once more). Why: near the base with the arm folded (hexagon_c3mm) the Cartesian impedance
    lagged 3-11 mm in z and 2 deg in tilt in free air, the joint position controller 0.2-0.6 mm.
- Geometry: `--slide-dir-deg 0`, `--tilt-deg 3`, `--peg-radius 0.006` (round peg; the hexagon's apothem is 0.0085),
  `--lead-across 0` (an off-axis corner lead: its offset across the slide, along z x d; the L-shape's, below),
  `--lead-run-up 0.0145` (the lead point starts this far before the hole centre), `--lines 11`,
  `--line-spacing 0.00108`: the round peg's search of a 5 mm hole error (until 2026-11-19 8.5 mm, 1 line,
  0.75 mm; per shape in 4b-3)
  - The lead is the peg's point furthest along the slide direction: a flat's bottom edge when
    `--slide-dir-deg` is a hole flat's normal, a corner when it bisects a hole corner; `--peg-radius` is
    that point's distance from the peg axis (a hexagon's apothem or circumradius). Simulation 2026-11-14
    (`tilt_search.py`): a triangle or rectangle flat spans its hole and almost never dips; lead with a
    corner there, and with the corner along (-1, -1) on the L-shape; the hexagon's flat is fine.
- Pattern: `--pattern spiral` (the default since 2026-11-15; `lines` is the old search). After the settle
  the lead point slides on a spiral from the expected hole centre, `--spiral-pitch 0.00108` m between turns
  out to `--spiral-radius 0.0145` m (the round peg's, 5 mm hole error; 0.003 and 0.006 until 2026-11-19),
  after an approach along the slide from the lines' start to the centre (since 2026-11-19; the board
  reference is taken there and kept by the later descents); the board plane follows the lead while it is on
  the board, and a lead `--dip-depth 1e-4` m below it is over the hole: the slide along the slide
  direction starts there. Past the radius the line is "missed" and the program ends. After a shallow,
  missed or jammed line the spiral goes on from where it dipped; `--lines` is the number of such attempts.
  Take pitch and radius from `python -m peg_board_env.tilt_search --shape <s> --clearances-mm <c> --screen`
  (the lead's dip region; pitch at most 0.7 x its smaller width, radius = hole error + hole size).
  Simulation (yaw error +-3 deg, lines vs spiral at 3 / 1 / 0.2 mm): hexagon 0.91 / 0.91 / 0.25 vs
  1.00 / 0.97 / 0.28, rectangle - / 0.78 / 0.16 vs - / 0.81 / 0.31, triangle 0.53 / 0.88 / 0.06 vs
  0.59 / 0.94 / 0.19, L-shape 0.84 / 0.50 / 0.06 vs 0.69 / 0.41 / 0.06 (use `--pattern lines` there).
  Not yet run on the robot.
- Slide: `--slide-length 0.028` (0.018 until 2026-11-19), `--slide-speed 0.002`, `--preload 0.001`
- Probe (since 2026-11-20, the default): before the first line the lead touches the board at `--probe-points 4`
  points `--probe-radius 0.025` m from the expected hole centre (the first `--probe-angle-deg 45` from the slide
  direction toward its left, evenly spaced), each a move at the start height, tilt, descent, press and settle as a
  line's, then release and lift (~10 s per point). The plane through them is the board reference from then on
  (nothing else feeds it) and the upright, hold and retry level to its normal (as `--level-to-board`; not with
  `--start-upright`). Why local: the board is flat, but on 2026-11-19 the robot's slides along +y read −24 to +3 µm/mm
  in different places (under 0.4° at the hexagon holes, ~0.9° at the rectangle ones): its kinematic error. It
  throws if a point is more than `--probe-tolerance 5e-5` m off the plane (a hole, an edge or dirt under it: with
  4 points the 4th checks the other 3) or the plane is more than `--probe-max-tilt-deg 2` off level. **The circle
  must be flat board**: outside this hole and its 5 mm error disc (the L-shape hole reaches ~16 mm from its
  centre) and clear of the neighbouring holes; pick the radius and first angle per hole. The end of the run prints
  the probed slope and each point's distance from the plane. Simulation (`peg_board_env.insertion_rl`
  `board_probe`, boards tilted up to 1.5°, probe error up to 0.2°): see `logs/board_tilt/v4_probe*`.
  `--probe-points 0`: no probe, the plane below.
- Board reference without the probe (since 2026-11-19): the height under the lead (the tip, for its depths) of a plane fitted to
  the settles and the slides' leads on the board (`board_plane.h`, `--plane-memory 5` s of contact). Until
  then one height per settle: on 2026-11-19 the tip went 15–22 µm lower per mm of slide at the rectangle
  holes (`logs/ts21_rect*`: the board ~1° off level in the base frame), 0.1 mm (the dip depth) within 5–7 mm.
- Funnel (phase 25, since 2026-11-19, as `tilt_search.py`'s without its lag cap and push along the slide): a
  lead `--dip-depth` below the reference is over the hole and the slide goes on as the funnel; back to the
  slide with the lead within `--lost-depth 3e-5` of the reference; upright on the stall, after
  `--funnel-time 12` s, or at the line's end with the lead `--end-upright-depth 3e-4` m deep (on 2026-11-19
  `ts21_rect4` and `rect6_tight` slid on with the lead 0.5–1.1 mm in the hole and ended "missed").
- `--level-to-board` (off by default, 2026-11-19; the probe levels to its plane anyway): the upright's levelling and the hold's tilt integrator about the
  board plane's normal (vertical before the plane is known; with `--start-upright` the seated axis) instead of the
  vertical. Off because from one line the plane has only the slope along it (simulation: 0.56° median, 3.1° worst
  off the true normal on boards tilted up to 1.5°), and whether the robot's holes are along the board's normal is not
  known (the rectangle board fell ~1° along +y on 2026-11-19).
- Leads more than `--plane-above 3e-4` m above the reference stay out of the board plane.
- Moves: in the lift and the move a target more than `--max-move-force 18` N / lateral stiffness ahead of
  the tip sideways throws (`ts21_rect6_tight`: a peg caught 2.6 mm above the board, 14 mm behind the move's
  target, 37 N and rising; a normal move lags up to 3.5 mm, 10.6 N).
- Located search (since 2026-11-19): `--hole-error 0.005` (what run-up, slide length, lines and spiral radius
  are sized for), `--located-radius 0.002` (after a jammed line the search about where the tip held; 0: none)
- Stall: `--stall-window 0.2`, `--stall-fraction 0.2`, `--trust-depth 2e-5`
- Upright: `--wall-push 0.25`, `--upright-rate 0.1`; once the tilt target is 0 it levels: the hold's
  tilt integrator nulls the measured tilt until it is within `--upright-tilt-tol 0.0052` rad (0.3°), at
  most `--upright-settle 2` s (simulation 2026-11-17: joint stiction left 1.3–2.3°, the press dropped the
  tilted peg into the 0.2 mm L-hole and straightening it there locked it at the yaw limit).
- Hold (tilt_search.py, simulation 2026-11-11 to 2026-11-18): `--hold-tilt-gain 2` (1/s: the tilt target
  integrates against the measured tilt from vertical beyond `--hold-tilt-deadband 0.0026` rad, against
  joint stiction; frozen while the tip goes down faster than `--hold-tilt-freeze-speed 0.002` m/s; unwound
  from the release on), `--hold-tilt-limit 0.035` (rad), `--hold-tilt-leak 1` (1/s: deeper than the jam
  depth and level within the deadband, the integrated target leaks back to 0), `--hold-force 12` (N
  feed-forward, ramped over `--hold-ramp 0.5` s, to 0 at `--hold-max-speed 0.025` m/s down). Deeper than
  `--jam-depth 0.001` m (3 mm until 2026-11-18) the yaw target follows the measured yaw: the walls set it
  (`--no-hold-yaw-follow`: the start yaw, as before).
  A stall: not `--hold-progress 3e-4` m deeper for
  - `--wiggle-stall 1` s: the tilt target circles `--wiggle-amp-deg 0.5` at `--wiggle-hz 1` (ramped over
    0.25 s), still pressing; once per hold and after each retry. Simulation 2026-11-18: it freed an L-shape
    peg locked at the 0.2 mm hole's yaw limit 7 of 7 times; 0.2 mm L-shape 0.47 -> 0.91 with the other
    changes. 0: none.
  - `--hold-stall 3` s from the wiggle's start, deeper than the jam depth: the yaw sweeps (once per hold
    and after each retry): the target to the + wall, the - wall (a wall: no 0.02° gain for 0.5 s, or
    `--sweep-range-deg 4` from the start), then their midpoint, at `--yaw-rate-deg 6`, leading the
    measured yaw by at most min(8.6°, 2.5 Nm / the yaw stiffness); it ends when the tip goes deeper, at
    the midpoint, or after `--sweep-time 10` s. 0: none. Give it a yaw stiffness that moves joint 7
    (`--stiffness ... 30`: simulation 15–50 Nm/rad; at 5 Nm/rad the yaw barely moves).
  - `--hold-stall 3` s again: jam retry (phase 24: no press, `--retry-force 10` N up until the tip is
    `--retry-lift 0.002` m above where it stuck, for `--retry-time 0.7` s), then hold again (a wiggle and
    a sweep again), `--max-retries 3` times, then "jammed".
  - `--hold-shallow-stall 2` s above the jam depth: "jammed".
  Also "jammed" if not `--jam-depth` in after `--post-upright 4` s (2 until 2026-11-18; not while
  wiggling or sweeping), or not inserted after `--hold-timeout 40` s (20 until 2026-11-18).
  After a jammed line the yaw target turns back to the start yaw at the yaw rate once the tip is clear of
  the board, before any sideways move.
  In the log (phase 18) `r_d` x/y should settle, not sit at the limit (the hole stops the peg: the target
  levers on its walls); a sawtooth in `r` is stick-slip hunting (lower the gain). `r` and `r_d` are
  relative to the start orientation (the start's tilt from vertical is printed at start).

Log phases:
- 10 move, 11 tilt, 12 descend, 13 press, 14 settle, 15 preload, 16 slide, 17 upright, 18 hold,
  19 release, 20 lift, 21 done, 22 tare, 23 spiral, 24 retry;
- `segment` = the line.

### Logs

Logs are 1 kHz CSVs with these columns:
- `time, traj_time, phase, segment, press`
- `q, dq, tau_J, tau_d` (7 each)
- `p, r, p_d, r_d`: TCP position, rotation vector from start, and their targets
- `f_ext_*`: `O_F_ext_hat_K`

Trajectory-mode phases:
- 0 follow
- 1 captured
- 2 release
- 3 lift
- 4 move
- 5 hold

### Trajectory CSV

`t,dx,dy,dz,rx,ry,rz,press,guard,segment`:
- positions relative to the TCP pose at program start, base axes;
- `press` from 0 to 1, scaling `--press`;
- `guard` arms capture detection.

`python3 make_trajectory.py -h` lists the kinds: spiral, passes, friction, tcp-check.

### Simulation sources

`sim_results/hypotheses_report.md`:
- H1: capture by speed, press and friction;
- H2: dither;
- H3: arm pose;
- H4: spring vs feed-forward press;
- H5: spirals;
- H6: the accel law.

`sim_results/run_tails.txt`: the spiral reruns and the tilt-slide sweeps. The full runs are on
the lab PC under `~/rl_manip/logs/peg_board_*`.
