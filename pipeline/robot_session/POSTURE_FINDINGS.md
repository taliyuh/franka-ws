# The same flat board read with different heights and tilts: the elbow posture (robot, 2026-11-21)

## Summary

- **Cause:** the Panda's reported tip pose depends on the elbow posture. The arm has 7 joints for a 6-number
  tip pose, so the elbow can turn about the shoulder-wrist line with the tip held. The arm angle ψ measures
  that turn (0 = elbow straight up = joint 3 at 0). The robot computes the tip from the joint angles through
  its kinematic model. The model's error depends on the joint angles, so the same real tip is reported
  elsewhere at another ψ.
- **Size:** at one spot, ψ 0 → −25° made the board read **2.44 mm higher**, **0.75° more tilted**, and
  **±87 µm out of flat** (±2 µm at ψ 0). That is about 0.1 mm and 0.03° per degree of arm angle.
- **Why it varied between runs:** hand guiding left ψ anywhere from −61° to +1°.
- **Fix (now the default in peg_search):** before every run, move the arm to ψ = 0 with the tip pose held.
  At the same spot and posture, the board then repeats within **6–24 µm** in height and **0.025°** in slope.
  Hand guiding gave 0.24–0.64 mm.
- **Repeatable, not accurate:** with a level board and a level robot base (iPhone, both 0°), the robot
  still reads the board **1.04–1.12° off level** at ψ 0, almost all about base x. That is the robot's own
  error at this posture. It is the same every run, so it matters only where something is compared across
  postures or against the real world (see "Open questions").

## Observations

### 1. Hand-guided runs (logs/ts21_*, `python3 posture.py logs/ts21_*.csv`)

The nominal Panda FK (posture.py, controller/arm_angle.h) reproduces libfranka's O_T_EE in every log.

| run | arm angle at the first settle | board top z | xy (mm) |
|---|---|---|---|
| rect2 | −24.6° | 11.76 mm | 489, −134 |
| rect4 | −24.2° | 11.52 mm | 489, −134 |
| rect5 | −27.6° | 12.16 mm | 489, −134 |
| hex_above3 / 4 / 5 | −48° / −55° / −61° | 11.89 / 11.98 / 11.32 mm | 586, 25 / 586, 25 / 534, 31 |
| hex1, hex2, tri1 | +0.7°, +0.3°, −9° | | |

The same rect spot read 0.64 mm apart. Postures differed by up to 60° between runs.

### 2. First attempt: hold ψ with a null-space torque task (failed, removed)

Joint friction stalled the elbow 4–7° short of its target. The leftover torque pushed the tip instead:
3 mm and 1.4° on the board, force swinging +2 to −11 N, and in a hole it pushed the peg out of the fingers.
Readings were up to 3.4 mm different at the same ψ depending on which way the elbow turned. Lesson: under
torque control, null-space motion against Panda joint friction leaks into the tip.

### 3. Posture move with libfranka's internal joint position controller (works)

Up 20 mm, along the self-motion to the target ψ, down 20 mm; each leg from rest to rest.
- Reported tip back within 0.34–0.54 mm, orientation within 0.02–0.08°.
- Tip off the commanded path ≤ 1.05 mm (internal controller tracking).
- `O_F_ext_hat_K` drifts 5–14 N during these free moves. It is useless as a contact signal while moving,
  so contact is detected by the tracking error (limit 1.5 mm), with 15 N as a backstop.
- Without the lift, turning 25° with the tip 1.7 mm above the board ran the peg into it: the real tip
  dropped by more than the clearance.

### 4. The board probed at fixed postures (posture_session.sh; logs/posture_probe_*)

4-point probe on a 20 mm circle, then a joint move back to the start.

| run | ψ during the probe | slope dz/dx, dz/dy (µm/mm) | off the plane | height vs 092609 ψ0 at its points |
|---|---|---|---|---|
| 092609 ψ0 | −0.48 … +0.46° | +2.2, −19.4 | ±2 µm | — |
| 093122_1 ψ0 (start within 0.7 mm) | −0.50 … +0.39° | +1.8, −19.2 | ±7 µm | +8, +24, +14, +6 µm |
| 093730_1 ψ0 (start 4–5 mm away) | −0.53 … +0.41° | +0.2, −18.1 | ±6 µm | −97, −38, −79, −131 µm |
| 092609 ψ−25 | −26.0 … −28.3° | +14.3, −14.5 | ±87 µm | +2.21 … +2.67 mm |

Other ψ0 probes on nearby spots: (−1.6, −20.4), (−0.2, −17.8), (+3.4, −19.3) µm/mm.

- **Posture changes the board:** +2.44 mm and +0.70° about y, +0.28° about x, between ψ 0 and −25°.
- **Fixed posture repeats** at one spot to about 10 µm and 0.025°.
- **Other spots at ψ 0** scatter by about ±2 µm/mm (±0.1°) in slope. Run 093730_1 also came after a −25°
  run that stopped hard, so the peg may have shifted in the fingers.

### 5. ψ is not held exactly during a run

The null-space pull (`--nullspace-scale 0.05`, toward the joint angles after the posture move) lets ψ
wander about ±0.5° during a probe at ψ 0, and drift 2–3° at ψ −25°. At about 0.1 mm per degree, that is
up to about 50 µm across a probe at ψ 0. It is the likely source of the ±0.1° slope scatter between
spots, and of most of the ±87 µm at −25°.

### 6. Joint friction against the torque controller (all postures, worse at −25°)

- At z 1000 N/m the tip rides 1.5–4.4 mm above, or sags 4–6 mm below, its target in 25 mm sideways moves.
- At ψ −25° the release was sudden twice: 91 mm/s (the tip-speed stop), and a drop read as contact.
- z 3000 N/m sags less, but a stalled descent then read as contact 0.7 mm above the board.
- The descent's contact detector read a sag below the target as contact (fixed, see below).

### 7. Level

iPhone Measure: the board 0°, the robot base 0°. The robot reads the board 1.04–1.12° off level at ψ 0
(dz/dy ≈ −19 µm/mm). The iPhone is good to a few tenths of a degree, well under that.

## Conclusions

1. **The different tilts on the same flat board come from the elbow posture,** which hand guiding left
   different every run. A bigger search tilt does not address it.
2. **A fixed posture rule removes the run-to-run difference.** ψ = 0 for every tip pose makes the joint
   angles a function of the tip pose only. The model's error then repeats, and a probe at that posture
   describes the board the search will see.
3. **The robot is still not accurate,** about 1° and some mm off in absolute terms at ψ 0. That is fine
   for anything measured and used at the same posture rule (probe → search, photo → search). It is not
   fine for anything that assumes the robot's world is the real one.
4. **ψ = 0 is the best choice tried:** least drift (0.5° vs 3° at −25°), the smallest friction ride-up,
   joint 3 at 0, and well inside the joint limits at all logged board spots (posture_test).

## What is implemented (uncommitted)

- `peg_search --posture arm-angle --arm-angle-deg 0` (default). Before any mode: up `--posture-lift 0.02`,
  self-motion to ψ, down, with the internal joint position controller. It needs Enter, prints the joint
  change and the elbow travel, is logged (phases 90/91/92), and stops if the reported tip leaves the
  command by more than `--posture-max-error 0.0015` m. It refuses to start with a force over 5 N, or with
  the peg seated in a hole (use `--posture start` there). `--posture start` keeps the old behaviour.
- The run's null-space pull targets the moved-to posture.
- tilt-slide `--probe-only`: probe, lift, done; peg_search then returns to the start joint angles with a
  joint move (phases 93/94/95).
- The tilt-slide descent ignores a tip sagged below its target when detecting contact.
- `posture_session.sh [angles]`: the probe at fixed arm angles. `posture.py`: arm angle per log,
  `--probes` for the probe points of any probe CSV.
- controller/arm_angle.h (nominal FK, arm angle, self-motion, lift paths) and posture_test.cpp (offline).
- README section 2c.

## Suggestions

### Now

1. **Use ψ = 0 for everything:** probes, searches, insertions, photos and calibration poses. Never start
   a run straight from hand guiding without the posture move (the default does it).
2. **Probe at the hole, at the posture you insert with,** as now. The probe and the search share the
   posture's error.
3. **Check whether the robot's peg orientation is right before trusting "level to the probed board".**
   The board reads 1.1° tilted although it is level. Either the reported tip *position* is off by a
   gradient (19 µm/mm along y) while the peg's *orientation* is right, or the orientation is off by the
   same 1.1°. At 0.03 mm clearance the jam angle is about 0.1°, so this decides the strategy. Test: after
   the posture move and `level_pose` (the robot believes the peg vertical), hold the iPhone against a flat
   face parallel to the peg axis (or the flange side) and read the true tilt.
   - **About 1.1° (about base x):** the orientation error matches the board. Levelling to the probed
     board is right; keep it.
   - **About 0°:** the probed tilt is a position artefact. Levelling to it tilts the peg 1.1° off the hole.
     Level to the robot's vertical instead (`--start-upright` after `level_pose`, or a probe used for
     height only).

### Hand-eye calibration and vision

4. **Redo the hand-eye calibration with every pose at ψ = 0,** near the working area, at the photo
   orientation. Take every photo at ψ = 0 too. The camera goes through the same model as the peg, so the
   errors repeat and largely cancel. With postures mixed, the posture-dependent error is averaged into the
   camera transform and comes back as millimetres at run time.
5. **Learn the remaining vision offset from insertions.** At a fixed posture the vision error at a given
   spot repeats. Each insertion tells you where the hole really was against where vision said. Store that
   per board position and correct the next estimate. No accurate calibration is needed.
6. A move-to-pose-at-ψ-0 command for the camera code: the posture move as its own peg_search mode (not
   built yet).

### Next for accuracy

7. **Hold ψ tighter during a run** (0.5° → under 0.1°, i.e. 50 µm → 10 µm). Try `--nullspace-scale 0.15–0.25`
   in `./posture_session.sh 0 0 0` and read the "arm angle: start … end …" line and the slope scatter.
   Watch for the tip being tugged on longer moves; that was the old problem with full gains. Cleaner but
   more work: a null-space target that follows the tip, i.e. the ψ = 0 posture for the current tip target
   instead of the start's joint angles.
8. **Joint friction:** the 1.5–6 mm ride-up and sag in sideways moves at z 1000 N/m is the main source of
   false contacts and stops. Moving between probe points with the joint position controller, like the
   return, would avoid it for the probe.
9. **Real kinematic calibration,** only if repeatability is not enough (e.g. moving to a hole seen far from
   where the error was measured). Data: the peg seated in tight holes at several postures (fixed points),
   known hole spacings, probe planes. Fit joint offsets and link lengths by least squares on the logged
   joint angles; apply the correction to both measurement and command.

## Open questions

- Is the 1.1° at ψ 0 in the peg's orientation or only in the tip position (suggestion 3)?
- How much of the ±0.1° slope scatter between spots at ψ 0 is ψ drift versus the board spot?
- Does the peg shift in the fingers after a hard stop (093730_1: about 100 µm lower)?
