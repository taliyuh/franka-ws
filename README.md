<div align="center">

# franka-ws

**A Franka Panda that finds holes by touch and puts pegs into them, down to a 0.03 mm gap.**

[![ROS Noetic](https://img.shields.io/badge/ROS-Noetic-41667b?style=flat-square&labelColor=1f2328)](https://wiki.ros.org/noetic)
[![libfranka 1 kHz](https://img.shields.io/badge/libfranka-1_kHz-41667b?style=flat-square&labelColor=1f2328)](pipeline/robot_session/README.md)
[![Franka Panda](https://img.shields.io/badge/Franka-Panda-41667b?style=flat-square&labelColor=1f2328)](https://franka.de/)
[![Benchmark ManipulationNet](https://img.shields.io/badge/Benchmark-ManipulationNet-41667b?style=flat-square&labelColor=1f2328)](https://manipulation-net.org/leaderboards/peg_in_hole.html)

[How it works](#how-it-works) · [Results](#results) · [Quick start](#quick-start) · [Documentation](#documentation) · [Limits](#limits)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/hero-dark.webp">
  <img src="docs/media/hero-light.webp" width="100%" alt="A robot arm puts 20 metal pegs into a clear board, while a panel beside the photos fills with the shapes that are in">
</picture>

<div align="center">

*One full 20-peg run, filmed with a phone and cut down to the moments the pegs go in.*

</div>

This is the robot's side of [precise-manipulation](https://github.com/taliyuh/precise-manipulation): calibration, camera, grasping, the search by touch and the
unattended runs. In the last test it inserted **400 of 400 pegs**, 94.8% on the first try, in 28 s on average.

---

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/steps-dark.svg">
  <img src="docs/media/steps-light.svg" width="100%" alt="Five commands in order: calibrate, locate, grasp, insert, extract">
</picture>

<table>
<tr>
<td width="33%"><img src="docs/media/locate.webp" width="100%" alt="3D replay of the arm moving its wrist camera around the board"></td>
<td width="33%"><img src="docs/media/slide.webp" width="100%" alt="Close-up of a tilted peg sliding until its edge catches the hole"></td>
<td width="33%"><img src="docs/media/extract.webp" width="100%" alt="3D replay of the gripper pulling a peg out of its hole"></td>
</tr>
<tr>
<td valign="top"><b>Locate</b><br>The wrist camera photographs the board from several sides. <a href="https://github.com/taliyuh/pose-refinement">pose-refinement</a> turns the photos into its position.</td>
<td valign="top"><b>Insert</b><br>The tilted peg slides lightly over the board until its leading corner drops into the hole.</td>
<td valign="top"><b>Extract</b><br>The open hand comes down softly until it rests on the peg, closes, and pulls it straight out.</td>
</tr>
</table>

### One insertion, as the robot feels it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/anatomy-dark.webp">
  <img src="docs/media/anatomy-light.webp" width="100%" alt="3D replay of a rectangular peg sliding into its hole, next to the current step and live curves of its height and of the push on the board">
</picture>

A rectangular peg with a 0.2 mm gap. When the corner finds the hole, the height curve drops. That drop tells the robot it has found the hole.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/insert-dark.svg">
  <img src="docs/media/insert-light.svg" width="100%" alt="One insertion: aim, touch the board, tilt and slide. If the tip drops into the hole the peg is straightened, pressed in and released. If not, the map of likely positions is updated and the next slide is planned, up to five tries.">
</picture>

### Every miss is a clue

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/belief-dark.webp">
  <img src="docs/media/belief-light.webp" width="100%" alt="A map of where the hole may be moves and shrinks after each failed slide. The first slide misses, the next three jam, the fifth goes in">
</picture>

One run into an L-shaped hole with a 1 mm gap. With each slide the map closes in on the hole, and the fifth goes in.

### What talks to what

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/system-dark.svg">
  <img src="docs/media/system-light.svg" width="100%" alt="The pipeline command starts the ROS container for camera and calibration moves, pose-refinement for the position of the board, and the peg_search controller, which runs 1000 times a second. rl_manip supplies the search paths. Container and controller move the Franka arm.">
</picture>

---

## Results

**In on the first try**, 400 insertions, all 20 holes, 20 times each:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/first_try-dark.svg">
  <img src="docs/media/first_try-light.svg" width="100%" alt="In on the first try: 100 percent at 3 mm, 89 at 1 mm, 96 at 0.2 mm, 94 at 0.03 mm. All 400 went in.">
</picture>

**Three ways to search**, same robot, same holes:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/race-dark.webp">
  <img src="docs/media/race-light.webp" width="100%" alt="Two robot searches replayed side by side above the same L-shaped hole. The learned tilt search is in after 12 seconds, the spiral after 58">
</picture>

The quickest of 20 insertions for each method, into the same L-shaped hole with a 0.03 mm gap. 5× speed, replayed from the robot's logs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/compare-dark.svg">
  <img src="docs/media/compare-light.svg" width="100%" alt="Mean time per insertion and share inserted for three searches at three gaps. 1 mm: spiral 16.9 s 91 percent, learned tilt 26.5 s 100, geometric tilt 24.9 s 100. 0.2 mm: 21.6 s 97, 25.5 s 100, 31.5 s 97. 0.03 mm: 66.3 s 100, 27.4 s 100, 28.4 s 100.">
</picture>

20 insertions per hole and method on the real robot. **Spiral** keeps the peg upright and circles outwards. **Learned tilt** uses paths trained in simulation.
**Geometric tilt** uses the shortest paths computed from the shape of the hole.

On the [ManipulationNet leaderboard](https://manipulation-net.org/leaderboards/peg_in_hole.html): 20 of 20 pegs in 17 min 56 s, team PUT LRM ([video](https://youtu.be/WX-CYBd0FgQ)).

---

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

---

## Documentation

| I want to… | Go to |
|---|---|
| run the pipeline | [pipeline/README.md](pipeline/README.md) |
| know what each step does | [pipeline/DETAILS.md](pipeline/DETAILS.md) |
| understand the search | [`insert`](pipeline/DETAILS.md#insert) |
| build or change the realtime controller | [robot_session](pipeline/robot_session/README.md) |
| calibrate the camera and the arm | [panda_calibration](src/panda_calibration/README.md) |
| fix an error message | [Troubleshooting](pipeline/DETAILS.md#troubleshooting-all-known-messages) |

---

## Limits

- The holes and pegs must be known: shapes and positions on the board come from its CAD model.
- The search covers about 2 mm around the position the camera gives.
- Tuned for one arm, one hand and one board. Another setup needs its own calibration and settings.

---

<div align="center">

**Part of [precise-manipulation](https://github.com/taliyuh/precise-manipulation)**<br>
[pose-refinement](https://github.com/taliyuh/pose-refinement)

**More of my work**<br>
[drone-control](https://github.com/taliyuh/drone-control) · [semantic-grasp-sort](https://github.com/taliyuh/semantic-grasp-sort) · [moveit-servo-pose-tracking](https://github.com/taliyuh/moveit-servo-pose-tracking) · [tiago-collision-prediction](https://github.com/taliyuh/tiago-collision-prediction) · [swarm-herding-drone](https://github.com/taliyuh/swarm-herding-drone) · [lol-match-predictor](https://github.com/taliyuh/lol-match-predictor) · [ecg-signal-analyser](https://github.com/taliyuh/ecg-signal-analyser)

</div>
