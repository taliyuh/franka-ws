# Board pipeline: details

The reference behind [README.md](README.md): what every step does, the files it
writes, and the settings. Start with the README.

## Setup

The camera is an Azure Kinect on the wrist (rigid to `panda_link6`); the board itself is the calibration target.
Robot: Franka Panda (FER, system 4.2.x), ROS Noetic, libfranka 0.9.2.

The `pipeline` command runs on the host; everything that touches the robot or
the cameras runs in the `franka_ros` container through `docker exec`. Start
the container with `docker compose up -d` (not `run`: the CLI finds it by the
name `franka_ros`). The board fitting uses the Python 3.12 venv of the
pose-refinement checkout next to the workspace (`../pose-refinement`); set
`paths.pose_refinement` in `config/pipeline.yaml` or `PIPELINE_POSE_REFINEMENT`
if it lives elsewhere. `alias pipeline=$PWD/pipeline/pipeline` saves typing.

### Launch files (in the container)

| launch | starts |
|---|---|
| `panda_calibration robot.launch robot_ip:=...` | franka_control (libfranka 0.9.2), franka_state_controller at 250 Hz, `position_joint_trajectory_controller`, the gripper, and MoveIt's move_group for IK (`moveit:=false` skips it; `use_rviz:=true` opens RViz) |
| `panda_calibration azure_4k.launch` | Azure Kinect under `/azure_camera`: 3840x2160 BGRA colour at 15 fps, NFOV unbinned depth registered to colour (`depth_to_rgb`), no point cloud |

### Robot checks

**Realtime kernel.** On the generic kernel franka_control dies with `Running
kernel does not have realtime capabilities`. GRUB hides its menu: hold Shift at
boot and pick the realtime kernel under *Advanced options*, or make it the
default in `/etc/default/grub`
(`GRUB_DEFAULT="Advanced options for Ubuntu>Ubuntu, with Linux <version>-realtime"`,
then `sudo update-grub`).

**`NE_T_EE`** must be the identity:
`rostopic echo -n1 /franka_state_controller/franka_states/NE_T_EE`. If it holds
the peg tip, every probe stops with `O_T_EE ... differs from the FK of
panda_hand_tcp by 42.34 mm`. Reset it (the services need the controller stopped):

```bash
rosservice call /controller_manager/switch_controller "{start_controllers: [], stop_controllers: [position_joint_trajectory_controller], strictness: 2}"
rosservice call /franka_control/set_EE_frame "NE_T_EE: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]"
rosservice call /controller_manager/switch_controller "{start_controllers: [position_joint_trajectory_controller], stop_controllers: [], strictness: 2}"
```

**Camera load.** The wrist camera is not in Desk's end-effector model. Enter
it the same way (controller stopped), mass in kg, centre of mass from the
flange in m, then check `.../franka_states/m_load`:

```bash
rosservice call /franka_control/set_load "{mass: 0.68, F_x_center_load: [0.02, -0.10, -0.12], load_inertia: [0.001,0,0, 0,0.001,0, 0,0,0.001]}"
```

With it, moves settle 0.3–0.6 mm from the target instead of 1.5–1.8 mm.

Every pipeline motion is a single
`FollowJointTrajectory` goal to `position_joint_trajectory_controller`; the
tools refuse to start if it is not running, if another command controller
(e.g. `effort_joint_trajectory_controller`) holds the joints, or if the robot
is in reflex or user-stop mode. After a reflex (collision, joint limit, a push
on the arm), franka_control stops the arm until it is recovered; the trajectory
controller keeps running, but no goal moves the arm. Recover with

```bash
rostopic pub -1 /franka_control/error_recovery/goal franka_msgs/ErrorRecoveryActionGoal "{}"
```

### Coming from the FR3 (ROS 2) setup

* Delete the Humble build products before the first Noetic build; the
  container sources `install/setup.bash` and a ROS 2 one breaks every command:
  `rm -rf build install log` (they are root-owned; run it in the container).
* `docker compose -f docker/compose.yaml build` builds the new image
  (`franka_ros:noetic`); stop the old `franka_ros2` container first, both use
  the host network.
* FR3 calibrations do not transfer (different arm, other joint names):
  start new sessions and run `calibrate`. `--calib-from` an FR3 session is
  refused.
* The ROS 2 checkouts in `src/` (franka_ros2, libfranka, OrbbecSDK_ROS2, ...)
  can stay; colcon only builds the paths in `colcon_defaults.yaml`.

## What each step does

### `calibrate`

Finds where the camera sits on the wrist, using the board
as the target. The board must stay still for the whole stage.

Camera parameters and joint offsets come from `eye_in_hand.base_calibration`
in `config/pipeline.yaml` (2026-11-19: AprilGrid intrinsics, fx 1848.9, and the
`tools/joint_offsets` result, J2–J6). A new session copies them into its
`config.yaml`, and `calibrate` keeps them fixed: `bundle` only refines the view
poses, `solve` fits only the camera mount and the board around them (scale and
sag are off by default; add them to `calibrate.model` to fit them).
`--fit-intrinsics` estimates fx fy cx cy from the board views instead
(`calibrate.bundle_free`), and `--fit-joint-offsets` estimates the joint 2-5
offsets (model term `off`). If those steps are already done, add `--from fit` or
`--from solve`. `calibration.json` → `source` says which was used. Sessions
without `base_calibration` (from before 2026-11-19) fit both, as before.

1. `look`: moves to the look pose (`config/azure_look_pose.yaml`) and grabs one RGB-D frame.
   `--here` skips the move and uses the current arm pose. The look pose comes
   from the FR3 cell; check the board is fully in view on the Panda and
   replace it if not.
2. `seed_fit`: finds the board in that frame from depth, with no prior pose. Check
   `calibrate/2_seed_fit/overlay.jpg`: the green dots must sit on the hole rims.
3. `plan`: plans 30 views around the board (joint limits, table clearance
   along every path, whole board in the image). They stay within `plan.box_deg`
   of the look pose, which sees the board from its far side, so they all look
   back towards the robot base. A bias along that direction then does not average
   out. Therefore 4 more views (`calibrate.robot_side_views`, 0 turns them off)
   look at the board from the robot's side. In those the camera is between the
   base and the board, looking away from the robot: 30–50° from vertical
   (oblique views pin down distance and scale), spread up to 80° left and right
   of the direction to the base. They stay within 40° of READY on joints 2-6
   (80° on joint 1, which turns the arm about the base), keep the camera at
   least 20 cm from the base and the upper arm, and the capture visits them
   first: READY → robot-side views → READY → look pose → the rest. READY sees
   the board too, so its image is one more robot-side view. The limits are
   the `ROBOT_SIDE_*` constants in `eye_in_hand.py`.
4. `capture`: drives through the views and stores image + measured joints for each.
   If a reflex stops it halfway, the views recorded so far are kept (at least
   10 are needed). There is no resume: `pipeline calibrate --from capture`
   drives through all views again.
5. `fit`: refines the board pose in every image, seeded from the robot.
6. `bundle`: refines the camera intrinsics over all views.
7. `solve`: fits the camera mount, joint 2-5 encoder offsets, scale and mount sag.
   It prints the leave-one-out board-corner error: Panda calibrations of
   2026-11-12…16 gave medians of 0.4–1.1 mm and p90 of 0.6–2.6 mm. Joints 1, 6
   and 7 cannot be estimated (a joint-6 offset is indistinguishable from the
   camera mount; joint 7 does not move the camera). The fitted offsets have
   been J3 ≈ 7–10 mrad and J5 ≈ 9–11 mrad; a value far from the earlier ones
   (J5 = 18 mrad on 2026-11-16) means the fit absorbed something else, so
   recalibrate. The board pose fitted along the way is
   written to `board_pose.json`, so `check`/`probe` can run straight away as
   long as the board has not moved.

Output: `sessions/<name>/calibration.json`. It stays valid until a camera
moves, which includes being bumped on its mount.

### `locate`

Measures the board where it currently lies. Run it after every board move.

The steps are `look`, `seed_fit`, `plan` (8 views), `capture`, `fit`, then
`solve`, which turns every view into one board pose with the calibration
held fixed. Views more than 1.5 mm from the mean are dropped. The printed
spread tells you how consistent the result is.
Output: `sessions/<name>/board_pose.json` holds `T_base_board`. The board
origin is the centre of its bottom face, and the top surface is at z = 25 mm.

### `grasp` / `release`

`grasp SHAPE` closes the Franka Hand on a peg: `round`, `hexagon`, `triangle`,
`rectangle` or `l_shape` (the shapes in `config/grasps.yaml`); `--hole round`
or `--hole round_c1mm` (a hole means its peg) work too. Hold the peg in
the V-block, then run it. The hand closes until the fingers clamp the peg
(robot_session's libfranka `gripper close`, as insert and extract; no robot.launch needed). It accepts any width up to the peg's width in
`config/grasps.yaml` plus 1 mm, because pegs sit deeper in the printed V than
the CAD says and the finger reading drifts. It prints the width it ended at.
Fingers that close on nothing (below 0.5 mm) count as a failed grasp. The hand
keeps squeezing with `--force N` (default 20 N) until it is released.
`--epsilon MM` gives the old check instead: the fingers must stop within MM of
the CAD width.

Release before switching pegs: otherwise the fingers are still on the old peg
and cannot close on the new one.

`release` opens the fingers to `--width MM` (default 30 mm, wider than every
peg's grasp; at most 80), so the peg drops
unless something holds it: keep a hand under it, or release it once it sits in
a hole. Fingers already open at least that wide are left alone.

Both move only the fingers, never the arm. Do not home the hand while holding a
peg: homing closes and reopens the fingers fully.

### `check` / `probe`

`check --hole NAME` validates the target and IK without moving. `probe --hole NAME`
approaches `probe.approach_height_m` above the hole with the peg
(`board_manipulation.yaml`), then descends in guarded steps:

* Enter approves the approach.
* Enter during the descent stops it.
* Enter again retracts.

It never brings the peg tip below the board surface. `--height MM` targets a
point above the surface instead. `--turn DEG` turns the hand further about the
peg axis than the automatic choice (below), to see whether an error turns with
the hand. Approach and descent settings are in
`src/panda_calibration/config/board_manipulation.yaml`: 20 mm approach height,
3 mm descent steps. Every move is checked against the robot's measured TCP and
corrected up to 3 times until it is within 0.2 mm.

Both print where the peg tip is now, from the robot's measured TCP plus the tip
offset: at the start, after the approach and at every descent step, as the
distance from the target in board axes (`x`/`y` beside it, height above it).
`tip --hole NAME` prints only that, without moving; `--watch` repeats it twice a
second until Ctrl-C, also while you guide the arm by hand.

**The held peg.** The gripper carries the printed V-block fingers
(franka_fr3_fingers v3: finger A, the V-block, on `panda_leftfinger`), which hold
every peg off the TCP axis. The peg is assumed to be the one of the hole's
shape, seated in the V with its top against the roof (gripper width as in
`config/grasps.yaml`). Where each peg sits relative to `panda_hand_tcp`:

| peg       | peg axis from the TCP (hand x, y) | tip below the TCP | turns allowed |
|-----------|-----------------------------------|-------------------|---------------|
| round     | 0, +12.0 mm                       | 39 mm             | any           |
| hexagon   | 0, +10.8 mm                       | 39 mm             | 60°           |
| triangle  | 0, +12.5 mm                       | 39 mm             | 120°          |
| rectangle | +0.5, +11.0 mm                    | 39 mm             | 180°          |
| L         | +4.5, +12.5 mm                    | 39 mm             | none          |

The peg frame is lined up with the hole frame, turned about the peg axis by
one of the allowed turns: they all fit the hole, but each puts the wrist
(joint 7) somewhere else. `check`/`probe` solve the IK for every allowed turn
(every 10° for the round peg) and use the one that turns joint 7 least from
where the arm stands now, among those that keep it at least 0.20 rad
(`WRIST_MARGIN_RAD` in `grasp.py`) inside its ±2.897 rad limits. Without a
robot state, joint 7 is kept as close to mid-range as possible. The candidates
are printed, the chosen one marked `->`. The L has no other turn: if its one
placement leaves joint 7 too close to a limit, `check` warns, and turning the
board on the table is the fix. `--turn DEG` turns the hand further from that
choice (it warns when joint 7 gets close to its limit). The resulting tool
(TCP orientation and TCP-to-peg-tip vector) is
written to `targets/<hole>_tool.yaml` and replaces the pen settings of
`board_manipulation.yaml` for that hole. The offsets are nominal CAD values
from `config/grasp_poses_v3.json`, registered onto the hole-frame convention by
`tools/extract_grasps.py` (run it in the rl_manip checkout, like
`extract_holes.py`).

**Measured tip instead of CAD.** `check` and `probe` accept `--tip-from FILE`,
a result of the pivot calibration (`rosrun panda_calibration pivot_calibration`,
see `src/panda_calibration/README.md`). For that one run it replaces the CAD
TCP-to-tip vector of the peg the file was measured on; other shapes keep their
CAD tip. The `held peg:` line prints both tips and how far apart they are, and
the run is refused if the measured tip is more than 5 mm from the CAD one in
distance from the TCP axis or along it (wrong file or wrong peg):

```bash
./pipeline/pipeline probe --hole round_c1mm --tip-from tool_calibration/pivot_2026-11-05_163155.yaml
```

The board pose is corrected for the calibrated joint
offsets at the chosen hole, because MoveIt plans with the nominal kinematics.
The corrected target is written to `targets/<hole>.json`, next to the
peg tool `targets/<hole>_tool.yaml`; the uncorrected board is kept in it as
`source.T_base_board_true_frame`. The correction (2–5 mm) is computed for the
arm configuration the host's IK picks. MoveIt, which the probe uses, solves
the same TCP pose from the arm's current joints and can pick another elbow
(on 2026-11-12 joint 1 differed by 25–117°), so at such a hole the correction
is only approximate. `--no-joint-correction` (`check`/`probe`/`tip`/`insert`/`extract`)
skips the correction and drives to the board pose as calibrated; it still
prints the shift it skipped.

`pipeline holes` lists the hole names (`<shape>_c<clearance>mm`, e.g.
`hexagon_c0p2mm`) with board coordinates. Once a session has a board pose, it
also lists their position in the base frame. The coordinates come from the
board STL (`config/holes.yaml`, regenerated by `tools/extract_holes.py`).

### `insert`

`insert --hole NAME` puts the held peg into the hole. Vision and the arm are a few mm off, so the peg is not simply
driven in: the robot touches the board, plunges, then searches. No key presses: every step is decided from what the robot
measures. The searches run in `peg_search` ([robot_session/README.md](robot_session/README.md)); its build must be
current. Settings, each with the reason and the robot runs behind it: the `insert` section of `config/pipeline.yaml`.

1. **Target.** The hole as vision sees it (as `probe`), moved by the board correction (below).
2. **Approach.** The tip goes to `start_height_mm` (6 mm) above the hole: `travel: libfranka` with peg_search's joint
   move, `travel: ros` with `probe_board`. `--here` skips it. Then robot.launch is stopped, because the robot takes only
   one FCI client.
3. **Plunge** (holes over `no_plunge_max_clearance_mm`, i.e. 1 and 3 mm). Straight down under position control until
   contact or in. In a 3 mm hole a miss goes on through the next points of a small grid.
4. **Tilt search**, up to `attempts` (5) runs. The peg is tilted so that one point leads, slides over the hole until that
   point drops in, is turned upright and pressed home. Before each later attempt it is turned upright at the start
   height. A run that cannot connect, or a reset that fails, ends the attempts.
5. **Centre** (`centre_after_insert`, `--no-centre`; holes over `centre_min_clearance_mm`). The peg in the hole touches
   the walls in 6 directions; the hole centre fitted to the contacts is recorded. In tight holes the seated tip is.
6. **Finish.** Inserted: the hand opens and goes up (`--no-release` keeps the peg held). Not inserted: up with the peg, and
   the command fails. Then robot.launch is started again in the background, log in `log/robot_launch/`. Do not run
   your own robot.launch next to it: stop that one first (`docker exec franka_ros pkill -INT -f roslaunch`).

`--method spiral` replaces steps 3 and 4 by one run of the upright spiral search, the simulation's baseline
(`insert.spiral`): out to a radius and back in, with the peg turned a little on each pass, for at most 60 s.

**Where the search looks.**

* *Lead and direction.* `config/tilt_leads.yaml`, generated from the simulation, lists for every hole which point of the
  peg can lead (a corner, or a flat edge), the slide direction and where it drops in. Of equivalent leads the one whose
  slide is nearest `slide_dir_base_deg` is taken (`--slide-dir`); the round peg slides in a random direction. The 3 mm
  rectangle hole is not in the simulation: it uses the 1 mm hole's.
* *Path policy.* `--path-policy FILE` (`insert.path_policy`, off by default) takes the slide direction and the start
  point per hole from a table instead: `config/path_policy_rl2_s0_34.yaml` (the trained policy) or
  `config/path_policy_geometric.yaml` (computed from the geometry).
* *Corner-in* (`corner_in`, `--corner-in`). The lead starts just inside the hole's near rim instead of sliding onto the
  hole across the board, which wears the board. It needs the board plane.
* *Belief grid* (`board_pipeline/beliefgrid.py`). A map of how likely the hole is at each spot, starting from vision
  within `error_m` (2 mm). Every attempt's log updates it: a line that found nothing makes its strip less likely, a drop or
  a jam makes that spot more likely. The next attempt's lines cover the likeliest strips first. After a jam, the same run
  first searches close about the spot where the peg held.

**Board height** (`board_pipeline/boardheight.py`). Every board touch is kept in `<session>/insert/board_heights.yaml`. The
difference between the robot's and vision's height is modelled as a plane over the board plus one offset per
peg's grasp (0.07 mm RMS over 9 runs). `board_touches` (`--touches`) says how many touches beside the hole each insert
makes: 0 uses the model alone, 1 measures this grasp's height, 3 the local plane, `auto` 1 once the model knows the
board's slope, else 3.

**Board correction** (`board_pipeline/holefit.py`; `--no-board-correction`). Found holes are kept in
`<session>/insert/found_holes.yaml`. One rigid shift of the board is fitted to those of the current board pose, plus a
smooth local part where neighbouring holes agree (`correction_local`), and every insert aims at the corrected hole.
`pipeline found` prints the holes, the correction and how well it predicts holes left out of the fit;
`pipeline found --import-runs` adds earlier runs.

`--dry-run` checks the target, IK and peg_search's options without connecting.

Results: `sessions/<name>/insert/<date>_<time>/`: `plan.yaml` (hole, lead, settings), `peck.json` / `.csv` (plunge and
touches), `attempt_<k>.json` / `.csv` (result and 1 kHz log), `grid_<k>.npz` (the belief before attempt k), `centre.json` /
`.csv`, `summary.yaml`. `tools/check_run.py` prints the main facts of a run.

### `extract`

`pipeline extract --hole H` pulls the peg out of hole H with the empty hand (`board_pipeline/extract.py`,
`pipeline/robot_session` `peg_search extract`). Settings: the config's `extract` section.

1. **Where the peg is.** The campaign's release record of the hole (or `--from-run RUN`, an insert run): the peg
   tip pose when the hand opened there, from `lift_release.json` (peg_search `lift --result`, written by every
   insert since 2026-11-23). Returning the hand to that pose is exact whatever the grasp. Without one (a peg placed
   by hand), the vision hole with the board correction and the CAD seat (`extract.mirrored_shapes`: the mirrored
   seat for pegs that are the CAD's mirror image; none are now).
2. **Approach.** probe_board to `approach_height_mm` above the hole (ROS), unless `--here` (the arm still over the
   released peg). robot.launch is then stopped.
3. **Pull** (one peg_search run, libfranka). The fingers open to the seat width + 2 x `open_margin_mm`; joint moves
   over the peg and down to `hover_mm` above where its tip was, where the fingers close to the descent width. Then a
   Cartesian impedance at the (would-be) peg tip, stiff in every axis until the roof is on the peg
   (`descent_stiffness`; soft from the start, the empty hand drifted 6 mm in free air on the model's ~2 N error);
   from the grasp on `stiffness` plus the stiff spring's
   mean wrench during the press held as a feed-forward: stiff in z, so the grasp height is set by the contact, soft
   in x, y and yaw, moderately soft in tilt. Down at `speed_mm_s` until the roof of finger A
   touches the peg top (the z force's change faster than its 0.25 s mean, `contact_force_n`, or the tip held back
   1 mm), as the fingers' README asks; pressing `press_n` the hand grasps at the seat width (`grasp_force_n`, accepted
   -3 / +1 mm): finger B pushes the peg into A's V, and since the hole holds the peg, the soft hand is pulled onto
   it. The press off and the targets moved to where the fingers put the hand, the pull goes along the seated peg axis
   (the hole's) at `pull_speed_mm_s`, the tilt held at the seated orientation (`pull_stiffness`: with
   the grasp's soft tilt the hand pitched up to 1.9 deg and jammed the 0.03 mm hole), wiggling the tilt
   (`wiggle_deg` at `wiggle_hz`) while the tip lags `wiggle_lag_mm`; lagging `pull_max_lag_mm` the target stops
   (the pull held) until the tip catches up, `stuck_time_s` without progress is stuck. Out when the tip is
   `clear_mm` above the board, then a joint move `lift_m` up. Contact is the tip held back 1 mm (the force change
   only past `contact_force_n`: a free-air blip was taken for the peg). Guards: the hand more than 6 mm from the
   vision hole or 12 deg about the peg until the pull, 6 mm off the pull's line while the tip is in the hole (not
   after: the held force lets go as the peg comes free), no peg top down to `max_depth_mm` below the board, the
   peg lost after the pull (gripper width).
4. **Failure in the hole** (no peg felt, grasp, stuck): the hand opens and goes back up over the hover, and
   up to `retries` (3) more attempts follow in place, aimed where the fingers seated on the peg if they got that
   far; after the last the hand lifts, the peg stays. After a successful pull the hand lifts `lift_m` (45 mm: the
   tip about a peg length over the board).

Nothing extract measures goes into the found holes, the board correction or the board heights.
Results: `sessions/<name>/extract/<date>_<time>/` (plan.yaml, extract.csv 1 kHz log with phases 97-98 the joint
moves, 1 descend, 2 press, 3 grasp, 4 settle, 5 pull, 99 lift; extract.json; outcome.yaml).

**Travel heights** (`insert.peg_travel_mm` 55, `insert.hand_travel_mm` 40; the peg tip, or where it would be,
above the vision board at the hole): extract ends and insert's probe approach starts at the first (holding a peg),
insert ends after the release and extract's approach starts at the second (empty hand), so the two hand over at
the same height. Both clear the pegs standing in holes (~28 mm out, ~46 if not fully in; the empty hand's
fingertips are ~30 mm above the tip). Without them: `lift_m` and the probe's 20 mm clearance.

### `campaign`

Full-board rounds, unattended (`board_pipeline/campaign.py`, the config's `campaign` section).

```bash
./pipeline/pipeline campaign start            # pegs in their 0.2 mm holes, hand empty
./pipeline/pipeline campaign run --dry-run    # the inserts left
./pipeline/pipeline campaign run              # resumable; --max-inserts N to stop early
./pipeline/pipeline campaign status           # where the pegs are, success per hole
```

Each round goes row-wise through c3mm -> c1mm -> c0p2mm across all shapes: extract from where the peg is, insert
into the next hole (robot.launch stays stopped for the campaign). A peg that does not go in is parked in its c3mm hole and taken from there for the
next clearance. A failed extract stops the campaign (`on_extract_failure: stop`; with skip_shape a peg left in its hole
blocks only its shape). Anything else that leaves a peg somewhere unknown, or a run stopped mid-action (Ctrl-C),
stops the campaign: look, then `campaign peg SHAPE --at HOLE|hand [--from-run RUN]` and run again.
`sessions/<name>/campaign/`: state.yaml, results.csv (one row per insert, park, extract, skip).

## Sessions, reruns and starting over

Every result lives in one folder, `sessions/<name>/`. The CLI keeps a
`sessions/current` link, so you never type paths:

```
sessions/2026-10-22_eye_in_hand/
  config.yaml          settings snapshot (copied from config/pipeline.yaml)
  calibrate/1_look/ 2_seed_fit/ ...   one folder per step
  locate/1_look/ ...
  calibration.json     board_pose.json     targets/
  insert/ extract/     one folder per run, plus found_holes.yaml, board_heights.yaml
  campaign/ submission/
```

Pivot calibrations go to `tool_calibration/` in the workspace: they belong to
the tool, not to a session.

| situation                                    | command                                   |
|----------------------------------------------|-------------------------------------------|
| a step failed or you pressed Ctrl-C          | rerun the same command; it continues at the failed step |
| redo one step and everything after it        | `pipeline locate --from fit`              |
| throw the stage away and start over          | `pipeline locate --fresh`                 |
| board moved, cameras did not                 | `pipeline locate --fresh` (same session)  |
| new day, keep yesterday's calibration        | `pipeline new --calib-from <old session>` |
| where am I / what is done                    | `pipeline status`, `pipeline sessions`    |
| go back to an older session                  | `pipeline use <name>` or `--session <name>` on any command |

Completed steps are skipped, and a rerun step invalidates everything after it.
Rerunning `calibrate` deletes the session's `locate` results and
`board_pose.json`, because they depended on the old calibration, then writes a
new `board_pose.json` from the calibration itself.

## Settings

`config/pipeline.yaml` holds the defaults: robot IP, container name, view
counts, speed scales, rejection thresholds, insert and campaign settings. A new
session copies it to `sessions/<name>/config.yaml`. To change one session,
edit that copy; to change future sessions, edit the template.

## Layout

| path | what |
|---|---|
| `pipeline` | entry point (bash; picks the pose-refinement interpreter) |
| `board_pipeline/cli.py` | commands |
| `board_pipeline/session.py` | session folders, resumable step runner |
| `board_pipeline/eye_in_hand.py` | Azure steps, chain model, view planner, hole correction |
| `board_pipeline/rimfit.py` | adapter to pose-refinement's rim fitter and bundle adjustment |
| `board_pipeline/ros.py` | `docker exec` bridge, host/container path mapping, controller check |
| `board_pipeline/panda.py` | Panda DH kinematics and IK |
| `ros_nodes/grab_azure_rgbd.py` | single RGB-D frame grabber (runs in the container) |
| `board_pipeline/grasp.py` | held peg: TCP pose and tool tip that put it on a hole |
| `board_pipeline/insert.py`, `extract.py` | `pipeline insert` and `extract` |
| `board_pipeline/campaign.py`, `submission.py`, `timeline.py` | the unattended runs; what each run spent its time on |
| `board_pipeline/boardheight.py` | the board height model |
| `config/tilt_leads.yaml`, `tools/extract_tilt_leads.py` | tilt-search lead and search size per hole, from rl_manip's simulation |
| `board_pipeline/holefit.py`, `board_pipeline/beliefgrid.py` | found holes, the wall-touch centre fit and the board correction; the hole's probability grid and the attempts' line plans |
| `tests/` | offline tests, no robot (`python -m pytest tests` with the pose-refinement interpreter; `PEG_SEARCH_BIN=` also dry-runs peg_search) |
| `tools/check_run.py` | summary of an insert run |
| `tools/cpu_performance.sh` | robot PC: keep the CPU at full speed (run once with sudo) |
| `tools/calibrate_azure_intrinsics.py`, `tools/calibrate_joint_offsets.py` | the camera parameters and joint offsets of `eye_in_hand.base_calibration` |
| `tools/extract_*.py`, `tools/export_path_policy.py` | regenerate the tables in `config/` from rl_manip |
| `robot_session/` | the libfranka programs peg_search and gripper ([README](robot_session/README.md)) |
| `config/` | settings template, hole, grasp and lead tables, path policies, look pose, prior hand-eye |

## Troubleshooting (all known messages)

* **`position_joint_trajectory_controller is stopped`** / **`... is running and
  claims the arm joints`**: the message prints the `switch_controller` call
  that fixes it.
* **`trajectory goal ended in state ABORTED`**: usually a reflex; check
  franka_control's output, recover, rerun.
* **`reflex mode after cartesian_reflex`**: something pressed on the arm, the
  camera or its cable, or a move collided. Free it, recover, rerun. If it keeps
  happening, enter the camera load (Robot checks).
* **`reflex mode after communication_constraints_violation`**: the PC missed the
  1 kHz control deadline; apply the network fix, recover, rerun.
* **`reflex mode after joint_motion_generator_position_limits_violation`**: a
  joint (often 7, with the rectangle or L peg) reached its limit. Recover; try
  the hole with `--turn` (a turn the peg's symmetry allows).
* **`Connection to FCI refused`**: FCI is off in Desk (the robot still answers
  ping). Desk turns it off when someone uses Desk or after a robot restart.
* **`O_T_EE ... differs from the FK of panda_hand_tcp by 42.34 mm`**: `NE_T_EE`
  holds the peg tip; reset it (Robot checks).
* **`Error in XmlRpcClient::writeRequest: write error (Connection refused)`**: a
  node exited without unregistering (e.g. a crashed camera driver). Harmless;
  `rosnode cleanup` clears it.
* **`seed fit failed`**: the board is not fully in view from the look pose. Jog
  the arm until it is, then `pipeline locate --here`.
* **A capture step times out waiting for images**: are the robot and camera
  launches running? Check with `rostopic hz` in the container.
