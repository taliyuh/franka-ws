<h1 align="center">franka-ws</h1>

<p align="center">A Franka Panda that finds holes by touch and puts pegs into them, down to a 0.03 mm gap.</p>

<p align="center">
  <img src="docs/media/hero.webp" width="100%" alt="Stop-motion of a robot arm putting 20 metal pegs into a clear board, with a scoreboard filling from 0 to 20">
  <br><sub>A full 20-peg benchmark run, filmed with a phone and cut down to the moments the pegs go in.</sub>
</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/numbers_dark.svg">
  <img src="docs/media/numbers_light.svg" width="100%" alt="400 of 400 test insertions, 94.8 percent on the first try, 28 seconds on average, 0.03 mm tightest gap">
</picture>
</p>

<p align="center">
  <a href="#how-it-works"><b>How it works</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#documentation"><b>Documentation</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/taliyuh/precise-manipulation"><b>All repositories</b></a>
</p>

This is the robot's side of [precise-manipulation](https://github.com/taliyuh/precise-manipulation): calibration, camera, grasping, the search by touch and the unattended runs.

## How it works

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/steps_dark.svg">
  <img src="docs/media/steps_light.svg" width="100%" alt="Five commands in order: calibrate, locate, grasp, insert, extract">
</picture>
</p>

<table>
<tr>
<td width="33%" valign="top">
<img src="docs/media/locate.webp" width="100%" alt="3D replay of the arm moving its wrist camera around the board">
<h3>Locate</h3>
The wrist camera photographs the board from several sides. <a href="https://github.com/taliyuh/pose-refinement">pose-refinement</a> turns the photos into its position.
</td>
<td width="33%" valign="top">
<img src="docs/media/slide.webp" width="100%" alt="Close-up of a tilted peg sliding until its edge catches the hole">
<h3>Search</h3>
The tilted peg slides lightly over the board until its leading corner drops into the hole.
</td>
<td width="33%" valign="top">
<img src="docs/media/extract.webp" width="100%" alt="3D replay of the gripper pulling a peg out of its hole">
<h3>Extract</h3>
The open hand comes down softly until it rests on the peg, closes, and pulls it straight out.
</td>
</tr>
</table>

### One insertion, as the robot feels it

<p align="center">
  <img src="docs/media/anatomy.webp" width="100%" alt="3D replay of a rectangular peg sliding into its hole, next to live curves of its height and of the force on the board">
  <br><sub>A rectangular peg with a 0.2 mm gap. When the corner finds the hole, the height curve drops. That drop tells the robot it has found the hole.</sub>
</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/insert_dark.svg">
  <img src="docs/media/insert_light.svg" width="100%" alt="Aim, touch, tilt and slide. If the peg dips into the hole it is straightened and pressed in. If not, the map is updated and the next slide is planned, up to 5 tries.">
</picture>
</p>

### Every miss is a clue

<p align="center">
  <img src="docs/media/belief.webp" width="100%" alt="A heat map of where the hole may be moves and shrinks after each failed slide">
  <br><sub>One run into an L-shaped hole with a 1 mm gap. Orange dots mark where the peg jammed. With each slide the map closes in on the hole, and the fifth goes in.</sub>
</p>

### What talks to what

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/system_dark.svg">
  <img src="docs/media/system_light.svg" width="100%" alt="The pipeline command starts the ROS container for camera and calibration moves, the peg_search controller for touch, and pose-refinement for the board position. rl_manip supplies the search paths.">
</picture>
</p>

## Results

**400 insertions, all 20 holes, 20 times each:**

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/first_try_dark.svg">
  <img src="docs/media/first_try_light.svg" width="100%" alt="In on the first try: 100 percent at 3 mm, 89 at 1 mm, 96 at 0.2 mm, 94 at 0.03 mm">
</picture>
</p>

**Three ways to search, same robot, same holes:**

<p align="center">
  <img src="docs/media/race.webp" width="100%" alt="Two robot searches replayed side by side above the same L-shaped hole. The learned tilt search is in after 12 seconds, the spiral after 58.">
  <br><sub>Two real insertions into the same L-shaped hole with a 0.03 mm gap, 5× speed, replayed from the robot's logs.</sub>
</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/compare_dark.svg">
  <img src="docs/media/compare_light.svg" width="100%" alt="Mean time and success of three searches at three gaps. At 0.03 mm: spiral 66 s, learned tilt 27 s, geometric tilt 28 s">
</picture>
</p>
<p align="center"><sub>Real robot, 20 insertions per hole and method, mean time of the successful ones. <b>Spiral</b> keeps the peg upright and circles outwards. <b>Learned tilt</b> uses paths trained in simulation. <b>Geometric tilt</b> uses the shortest paths computed from the hole's shape.</sub></p>

On the [ManipulationNet leaderboard](https://manipulation-net.org/leaderboards/peg_in_hole.html): 20 of 20 pegs in 17 min 56 s, team PUT LRM ([video](https://youtu.be/WX-CYBd0FgQ)).

## Quick start

You need a Franka Panda (system 4.2.x), a wrist-mounted Azure Kinect, the ManipulationNet peg board, and a PC with a realtime kernel. Clone [pose-refinement](https://github.com/taliyuh/pose-refinement) next to this repository.

```bash
docker compose -f docker/compose.yaml up -d                 # camera and calibration moves
./pipeline/pipeline new                                     # new session
./pipeline/pipeline calibrate                               # about 15 min, the arm moves
./pipeline/pipeline grasp hexagon                           # hold a peg
./pipeline/pipeline insert --hole hexagon_c1mm --dry-run    # check the plan, no motion
./pipeline/pipeline insert --hole hexagon_c1mm              # put it in
```

> [!WARNING]
> These commands move a real arm. Keep the emergency stop within reach, and work through [Before you start](pipeline/README.md#before-you-start) first.

<details>
<summary><b>Try other searches, or run the whole board unattended</b></summary>

```bash
./pipeline/pipeline insert --hole l_shape_c0p2mm --path-policy config/path_policy_rl2_s0_34.yaml   # learned paths
./pipeline/pipeline insert --hole l_shape_c0p2mm --path-policy config/path_policy_geometric.yaml   # geometric paths
./pipeline/pipeline insert --hole l_shape_c0p2mm --method spiral                                   # spiral
./pipeline/pipeline campaign --help                                                                # unattended rounds
./pipeline/pipeline submission --help                                                              # one 20-peg benchmark run
```
</details>

## Documentation

| I want to… | Go to |
|---|---|
| run the pipeline | [pipeline/README.md](pipeline/README.md) |
| know what each step does | [pipeline/DETAILS.md](pipeline/DETAILS.md) |
| understand the search | [`insert`](pipeline/DETAILS.md#insert) |
| build or change the realtime controller | [robot_session](pipeline/robot_session/README.md) |
| calibrate the camera and the arm | [panda_calibration](src/panda_calibration/README.md) |
| fix an error message | [Troubleshooting](pipeline/DETAILS.md#troubleshooting-all-known-messages) |

## Limits

- The holes and pegs must be known: shapes and positions on the board come from its CAD model.
- The search covers about 2 mm around the position the camera gives.
- Tuned for one arm, one hand and one board. Another setup needs its own calibration and settings.
