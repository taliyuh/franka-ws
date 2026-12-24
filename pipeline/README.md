# Board pipeline

Finds the NIST board in front of the Franka Panda with the wrist camera, then
puts the tip of a held peg into any of its holes. Details:
[DETAILS.md](DETAILS.md).

## Before you start

After every reboot of the PC or the robot:

1. The PC runs the **realtime kernel**: `uname -r` ends in `-realtime`.
2. **Network fix** (lost on reboot):
   ```bash
   echo 1 | sudo tee /sys/class/net/eno1/threaded
   sudo chrt -f -p 95 $(pgrep 'napi/eno1')
   ```
3. **Desk**: joints unlocked, FCI active, end effector = Franka Hand.
4. **Container and camera launch.** Every command that moves the arm starts robot.launch itself
   (`insert.robot_launch`, in the background, log in `log/robot_launch/`) when none answers; `grasp` and
   `release` drive the hand with libfranka and need no launch.
   ```bash
   docker compose -f docker/compose.yaml up -d
   docker exec -it franka_ros bash
   roslaunch panda_calibration azure_4k.launch
   ```
5. `NE_T_EE` is the identity and the camera load is entered:
   [DETAILS.md → Robot checks](DETAILS.md#robot-checks).

After changing code in `src/`, rebuild: `docker exec -it franka_ros bash -ic "cd /franka_ws && colcon build"`.

## Typical run

```bash
./pipeline/pipeline new                       # new session
./pipeline/pipeline calibrate                 # ~15 min, the arm moves
./pipeline/pipeline grasp round               # seat the peg in the V first
./pipeline/pipeline check --hole round_c3mm   # dry run, no motion
./pipeline/pipeline probe --hole round_c3mm   # peg tip onto the hole
./pipeline/pipeline release
```

Or, instead of `probe` and `release`, put the peg in:

```bash
./pipeline/pipeline insert --hole hexagon_c1mm --dry-run   # no motion
./pipeline/pipeline insert --hole hexagon_c1mm             # approach, search, release, lift
```

Keep the e-stop at hand whenever the arm moves.

## Commands

| command | what it does |
|---|---|
| `new` | start a session (a folder in `sessions/`) |
| `calibrate` | where the camera sits on the wrist; also measures the board. Camera parameters and joint offsets come from the config (`--fit-intrinsics`, `--fit-joint-offsets` estimate them instead) |
| `locate` | measure the board again after it moved |
| `holes` | list the hole names |
| `grasp SHAPE` / `release` | close the hand on a peg / open it |
| `check --hole H` | show the target, no motion |
| `probe --hole H` | move the peg tip onto the hole (Enter stops, Enter retracts) |
| `tip --hole H` | where the peg tip is now |
| `insert --hole H` | put the held peg into H: straight down first in the 3 and 1 mm holes, else up to 5 tilt searches, then open the hand and lift; no keys. `--method spiral` runs one spiral search instead |
| `extract --hole H` | the empty hand pulls the peg out of H: compliant descent until the fingers' roof touches the peg top, grasp (the soft hand fits the peg), compliant pull |
| `campaign start / run / status / peg` | unattended full-board rounds: every peg 3 -> 1 -> 0.2 mm (row-wise), extracted in between; failed inserts parked in the 3 mm hole |
| `submission start / run / status / peg` | one 20-hole ManipulationNet run: pegs from the feeder through 3 -> 1 -> 0.2 -> 0.03 mm |
| `fix-grasp SHAPE` | re-seat a held peg: into its 3 mm hole and out again |
| `found` | the holes insert has found, and the board correction they give |
| `status`, `sessions`, `use NAME` | what is done, list sessions, switch session |

Every command has `--help`.

## Results

Everything goes to `sessions/<name>/`: `calibration.json`, `board_pose.json`
(the board in the robot base frame), `targets/`, `insert/`, `extract/`, `campaign/`.

| situation | command |
|---|---|
| a step failed | run the same command again |
| redo a step and what follows | `--from STEP` |
| start a stage over | `--fresh` |
| the board moved | `locate --fresh` |

## When something goes wrong

| message | fix |
|---|---|
| `Running kernel does not have realtime capabilities` | reboot into the realtime kernel |
| `Connection to FCI refused` | activate FCI in Desk |
| `reflex mode after communication_constraints_violation` | network fix (step 2), then recover |
| `reflex mode after ...` (anything else) | free the arm, then recover |
| `O_T_EE ... differs ... by 42.34 mm` | reset `NE_T_EE` (DETAILS.md) |
| `grasp failed` | `release` first, seat the peg in the V |
| `container 'franka_ros' is not running` | `docker compose -f docker/compose.yaml up -d` |
| `no controller_manager answered` | robot.launch runs but does not answer: see `log/robot_launch/`, check FCI in Desk |
| `seed fit failed` | move the arm until the camera sees the board, then `locate --here` |

Recover from a reflex (in the container):

```bash
rostopic pub -1 /franka_control/error_recovery/goal franka_msgs/ErrorRecoveryActionGoal "{}"
```
