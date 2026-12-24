# panda_calibration

The ROS Noetic side of the board pipeline (`pipeline/`) for the Franka Panda (FER, system 4.2.x): it moves the arm with
franka_ros' joint position trajectory controller, records camera frames together with the measured joints, and probes
board holes. The pipeline calls these tools for you; this file is for running or changing them directly.

| executable | what | used by |
|---|---|---|
| `run_calibration_capture` | drive through a joint-pose list (`--reuse`), record images + measured joints | `calibrate` / `locate`: `look`, `capture` |
| `probe_board` | approach a board point and descend in guarded steps; `--where` prints the tip without moving | `check`, `probe`, `tip`, `insert`, `extract` |
| `pivot_calibration` | measure the held tool's tip by pivoting it in a dimple | `--tip-from` |
| `set_load` | enter the camera's load and reset `NE_T_EE`; `robot.launch` runs it | |

After changing code here: `docker exec -it franka_ros bash -ic "cd /franka_ws && colcon build"`.
Tests, no robot needed (in the container, this folder): `python3 -m pytest test`.

## Robot runtime

```bash
roslaunch panda_calibration robot.launch robot_ip:=172.16.0.2
```

starts franka_control (libfranka 0.9.2, the last release for this robot), franka_state_controller at 250 Hz, the
gripper, `position_joint_trajectory_controller` and MoveIt's move_group (for `/compute_ik`, group `panda_manipulator`),
and sets the load. `moveit:=false` leaves move_group out; the tools then use their own numeric IK.

Every motion is one `FollowJointTrajectory` goal to that controller: a single point with zero end velocity and
acceleration, so the controller interpolates a quintic and libfranka sees no acceleration jump. `probe_board` refuses any
other controller: the effort trajectory controller settles with a load-dependent error. Check before moving:

```bash
rosservice call /controller_manager/list_controllers   # position_joint_trajectory_controller: running
rostopic hz /franka_state_controller/joint_states      # ~250 Hz
```

A move counts as finished when the measured joints settle, not when the controller says so: franka_control's goal
tolerance (0.05 rad) is far too coarse for calibration. A reflex aborts the goal; recover with

```bash
rostopic pub -1 /franka_control/error_recovery/goal franka_msgs/ErrorRecoveryActionGoal "{}"
```

Cartesian checks use the robot's own measured end-effector pose (`O_T_EE`), which with the Franka Hand set in Desk is
`panda_hand_tcp`. Every tool compares the two once at startup and warns (`probe_board` refuses) when they differ by more
than 2 mm / 0.57°, usually because `NE_T_EE` is not the identity (`pipeline/DETAILS.md`, Robot checks).

## Camera

```bash
roslaunch panda_calibration azure_4k.launch     # wrist Azure Kinect, /azure_camera
```

3840x2160 colour with depth registered to it. `config/cameras_azure.yaml` names the topics.

## Probing

```bash
rosrun panda_calibration probe_board --board-pose board_pose.json --offset 0.05 0.0 0.0 --dry-run
```

`--offset` is in the board frame (origin at the centre of the bottom face). Without `--dry-run` it asks, moves 20 mm
above the point, then descends in 3 mm steps until Enter or the target. Each move is corrected up to 3 times until it is
within 0.2 mm of the measured TCP. The tip never goes below the board plane. Keep the e-stop at hand.

## Tool tip

```bash
rosrun panda_calibration pivot_calibration          # robot.launch running
```

It stops the trajectory controller so the arm can be guided by hand, and restarts it at the end. Put the tip in one fixed
point, ideally a small conical dimple so it cannot slide. Release the guiding buttons and press Enter to record a pose
(the arm must be still for 0.5 s), and repeat from other orientations: tilt 30-60° in different directions and turn
about the tool axis. After 4 poses every new one prints the current fit.

The fit solves `R_i · tip + t_i = pivot` for all poses by least squares. The result goes to
`tool_calibration/pivot_<date>_<time>.yaml` in the workspace: `tip_in_tcp_m` is the vector from the TCP to the tip in
`panda_hand_tcp` axes. The file also keeps the residuals, a leave-one-out error and every pose, so
`--resolve FILE --drop 3,7` solves again without poses that slipped. Only the tip position is measured, not the tool's
direction. `--shape` (default `round`) records which peg the tool stands in for; the pipeline's `--tip-from FILE` then
uses the measured tip for that shape only.

## Layout

| path | what |
|---|---|
| `panda_calibration/kinematics.py` | URDF chain, FK, Jacobian, numeric IK |
| `panda_calibration/context.py` | config loading; the chain from the live robot or, offline, from `franka_description` |
| `panda_calibration/trajectory_client.py` | trajectory goals, settle detection, measured TCP |
| `panda_calibration/capture_node.py` | `run_calibration_capture` |
| `panda_calibration/board_manipulation.py`, `board_pose.py` | `probe_board` |
| `panda_calibration/pivot_calibration.py` | `pivot_calibration` |
| `scripts/` | the `rosrun` executables |
| `launch/` | robot and camera |
| `config/calibration_hardware.yaml` | robot frames, motion limits, settle detection |
| `config/board_manipulation.yaml` | probe geometry and speeds |
