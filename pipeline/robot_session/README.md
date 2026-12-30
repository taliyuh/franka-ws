# Robot session: the peg_search controller

The libfranka programs the pipeline runs on the Panda (system 4.2.x, libfranka 0.9.2), and the Docker
image they are built in. `pipeline insert`, `extract`, `campaign`, `submission`, `grasp` and `release`
call them; you normally never do.

| path | what |
|---|---|
| `docker-compose.yml`, `docker/Dockerfile` | Ubuntu 22.04 + libfranka 0.9.2 with its examples (image `peg-search-libfranka-0.9.2`) |
| `controller/peg_search.cpp` | the program: options, safety limits, the 1 kHz impedance loop, the joint moves |
| `controller/tilt_slide.h` | the tilt search as a state machine; its header comment describes every phase |
| `controller/spiral_search.h` | the spiral search as a state machine, likewise |
| `controller/arm_angle.h`, `board_plane.h`, `modal_damping.h` | Panda kinematics and the elbow's self-motion; the board plane fit; the impedance's damping |
| `controller/gripper.cpp` | open / close / home the Franka Hand |
| `controller/*_test.cpp`, `tilt_slide_plant.h` | offline tests (no robot); the simulated board and hole they use |
| `policies/` | the trained path policy that `../tools/export_path_policy.py` turned into `../config/path_policy_*.yaml` |

## Build and test

Rebuild after every change here and after every sync of this folder: the pipeline and the program must match.

```bash
cd pipeline/robot_session
docker compose build    # once
docker compose run --rm --user "$(id -u):$(id -g)" robot bash -c 'cmake -S controller -B build && cmake --build build -j'
docker compose run --rm --user "$(id -u):$(id -g)" robot bash -c 'cd build && ./tilt_slide_test && ./spiral_search_test && ./modal_damping_test && ./posture_test'
```

Each test ends with exit code 0. For a PC without internet: `docker save peg-search-libfranka-0.9.2 | gzip > peg_image.tgz`
here, `docker load < peg_image.tgz` there.

First connection to a robot, no motion (inside `docker compose run --rm robot`): `echo_robot_state $ROBOT` and
`communication_test $ROBOT`, which must report almost no lost packets. The host needs a PREEMPT_RT kernel and a wired
link; in Desk the joints are unlocked, FCI is active and the end effector is the Franka Hand.

## Modes

```
peg_search <robot-ip> <mode> <log.csv> [options]
```

`--dry-run` checks the options and prints the plan without connecting. Every motion asks for Enter unless `--yes`.
`--result FILE` writes the outcome as JSON (also after a failure). The log file must not exist yet. The options and
their defaults are in `parseOptions` and `Options` in `peg_search.cpp`; `pipeline insert --dry-run` prints full
command lines.

| mode | what it does |
|---|---|
| `move` | joint move to `--target-q`, by way of the `--travel-z` height |
| `lift` | the tip straight up or down (`--lift-m`, `--to-z`), optionally `--upright` or to `--to-xy` |
| `peck` | position-controlled straight plunges on a grid about `--hole-xy` until contact or inserted; then board touches at `--peck-touch` points and a plane through them |
| `tilt-slide` | the tilt search (below) |
| `spiral` | the upright spiral search (`spiral_search.h`) |
| `centre` | the inserted peg touches the hole walls in `--centre-dirs-deg`; `insert` fits the hole centre to the contacts |
| `extract` | the empty hand pulls a peg out: compliant descent until the fingers' roof is on the peg, grasp, compliant pull |

`tilt-slide`, `spiral` and `extract` run a Cartesian impedance at the peg tip; the others use libfranka's internal
joint position controller, which tracks within 0.2-0.6 mm where the impedance lags by several mm.

### Tilt search

One line of it finds a hole within about 0.6 mm at 0.03 mm clearance, which a flat search does not:

1. tare the force estimate in the air, move to the line's start before the hole (`--hole-xy`);
2. tilt the peg `--tilt-deg` so that one point of it leads, go down until the board stops it, press;
3. slide towards the hole; over the hole the lead point drops in and the far wall stops it;
4. turn upright about that point, then hold: press down with the tilt, yaw and sideways position giving way;
5. a stalled hold wiggles the tilt, then sweeps the yaw, then backs off 2 mm and tries again.

A line that fails lifts and the next one starts beside it. A jam means that the hole was found: the next lines search
only about that spot (`--located-radius`). Each line ends as `inserted`, `missed` (no hole on the line), `shallow` (stopped
on the board) or `jammed` (upright, not in).

`--start-in-hole` starts the lead inside the near rim instead of on the board. `--board-plane` gives the measured board
plane; without it the plane is fitted to the contacts.

### Arm angle

At a fixed tip pose the elbow can still turn about the shoulder-wrist line. The arm angle measures that turn: 0 is the
elbow straight up. The robot's kinematic error depends on it: with the elbow at -25° the same board read 2.4 mm higher
and 0.7° tilted (2026-11-21), about 0.1 mm per degree. So `--posture arm-angle` (the default) first lifts the
tip 20 mm, turns the elbow to `--arm-angle-deg` (0) and comes back down. The tip must be free. `--posture start` skips
the move and keeps the elbow where it is; insert uses it once the elbow is at 0.

### What stops a run

Tip, rotation and joint speed limits (`--max-tip-speed`, `--max-rot-speed`, `--max-joint-speed`), the tip too far from its
target, too far below its start (`--max-descent`), no board where one is expected, a peg that does not follow a lift, a
sideways move that catches. The run ends with a message; the log and the result are still written.

## The log

A 1 kHz CSV, one row per sample:

- `time`, `phase`, `segment` (the line), `press` (N);
- `q`, `dq`, `tau_J`, `tau_d` (7 each); `p`, `r` (tip position, rotation from the start) and their targets `p_d`, `r_d`;
- `f_ext_*`: force and torque at the tip from the joint torque sensors, without gravity;
- `psi`, `psi_d` (arm angle and its target), `unix_time`.

| phase | tilt search and spiral | phase | joint moves and extract |
|---|---|---|---|
| 10-15 | move, tilt, descend, press, settle, preload | 1-5 | extract: descend, press, grasp, settle, pull |
| 16, 25 | slide, slide over the hole | 90-92 | elbow: up, turn, down |
| 17, 18 | upright, hold | 94, 95 | centre: back, touch; 95 also a free-air move |
| 19-21 | release, lift, done | 96, 99 | lift |
| 22, 23, 24, 26 | tare, spiral, retry, plunge | 97, 98 | move over the peg or point; peck descent |
