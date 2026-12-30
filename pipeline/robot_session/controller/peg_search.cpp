// Peg search and insertion with a Cartesian impedance at the peg tip.
// libfranka 0.9.x (Panda system 4.2.x). Run by the pipeline (insert, extract).
//
//   peg_search <robot-ip> tilt-slide <log.csv> --approach <m> [--hole-xy <x> <y>] [--board-plane <x> <y> <z> <gx> <gy>]
//              [--plunge <board z>] [--board-z <vision board z>] [--lift-at-end] [--result <file.json>] [--yes]
//              [options]   (pipeline insert)
//   peg_search <robot-ip> spiral <log.csv> --approach <m> --spiral-pitch <m> --spiral-radius <m> [--hole-xy <x> <y>]
//              (--board-plane <x> <y> <z> <gx> <gy> | --board-z <z>) [--spiral-speed <m/s>] [--spiral-press-scale <s>]
//              [--lift-at-end] [--result <file.json>] [--yes] [options]   the classic upright spiral search
//              (spiral_search.h; the simulation's path_yaw/spiral.py baseline), pipeline insert --method spiral
//   peg_search <robot-ip> lift <log.csv> [--lift-m 0.15] [--yes]   the tip straight up (down if negative; internal
//              joint controller)
//   peg_search <robot-ip> extract <log.csv> --grasp-pose <16> --grasp-width <m> --open-width <m> --board-z <m>
//              --extract-hover-z <m> --extract-min-z <m> [--result <file.json>] [--yes]   pull a peg out of a hole
//              with the empty hand: roof onto the peg top (compliant descent), grasp, compliant pull (pipeline extract)
//   peg_search <robot-ip> peck <log.csv> --hole-xy <x> <y> --board-z <z> [--peck-touch <x> <y> ...]   position-controlled
//              plunges on a grid about the hole, then board touches beside it
//   peg_search <robot-ip> centre <log.csv> --board-z <z> --centre-dirs-deg <a,b,c,...>   touch the hole's walls with the
//              inserted peg
//   peg_search <robot-ip> move <log.csv> --target-q <q1..q7> [--travel-z <z>] [--target-z <z>]   joint move between holes
//   add --dry-run to check the options without connecting
// The log must not exist yet (no run overwrites another's log).
//
// tilt-slide: the tilted-peg slide search of tilt_slide.h (simulation: tilt_insertion.py);
// one slide line finds a hole within about +-0.6 mm of it at 0.03 mm clearance.
//
// Control law (base frame, at the TCP; e = (p - p_d, rotation error), twist = J dq):
//   wrench = -K (e_pos, 2 e_rot) - D (twist - twist_d) + f_press,
//   K in N/m and Nm/rad, D_i = 2 zeta sqrt(K_i Lambda_ii), or modal damping (modal_damping.h; --modal-damping, spiral)
// e_rot is the vector part of the error quaternion (sin(angle / 2) times the axis) as in
// libfranka's examples, hence the 2. The dynamically consistent null-space joint impedance and
// Coriolis are added.
//
// TCP: NE_T_EE is set so the EE frame is the peg tip on the peg axis
// (orientation of the Franka Hand frame), from F_T_NE as configured in Desk and the peg
// geometry (--peg-tip-z, --peg-axis-y in the hand frame, which is the flange frame rotated
// -45 deg about z).
//
// Posture (arm_angle.h): the arm has one free motion at a fixed tip pose (the elbow turning about the
// shoulder-wrist line), measured by the arm angle psi (0: elbow straight up, joint 3 at 0). --posture
// arm-angle (default): before any mode starts, the arm moves along that self-motion to --arm-angle-deg
// (default 0) with libfranka's internal joint position controller (tip in the
// air: the move is stiff), then the run's null-space joint impedance pulls towards that posture. The posture
// is then a function of the tip pose only, whatever hand guiding left. Robot 2026-11-21: after hand guiding,
// psi varied from -61 to +1 deg between runs; at one spot the board top read 0.6 mm apart with psi 3 deg
// apart. A null-space torque task on psi (the first try, same day) could not move the elbow against joint
// friction (stalled 4-7 deg short) and pushed the tip 3 mm / 1.4 deg off instead: a peg slid out of the
// fingers. --posture start: no move, the pull towards the start joint angles as before.
//
// The log (1 kHz) is written when the motion ends or fails.

#include <algorithm>
#include <atomic>
#include <limits>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>
#include <memory>

#include <franka/duration.h>
#include <franka/exception.h>
#include <franka/gripper.h>
#include <franka/model.h>
#include <franka/robot.h>

#include "arm_angle.h"
#include "modal_damping.h"
#include "spiral_search.h"
#include "tilt_slide.h"

namespace {

using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Matrix7d = Eigen::Matrix<double, 7, 7>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using Vector7d = Eigen::Matrix<double, 7, 1>;

struct Options {
  double press = 6.0;
  // 3000 N/m and 200 Nm/rad: what found and inserted the peg at 0.03 mm clearance under the arm's
  // joint friction in simulation (flat search and tilted slide; 50 Nm/rad jams). z 1000 N/m: on the
  // robot (2026-11-02) 100 N/m let joint friction sag the tip 2-10 mm while the wrist pitched.
  // The press is the feed-forward; the z target stays contact_depth below the tip.
  Vector6d stiffness = (Vector6d() << 3000.0, 3000.0, 1000.0, 200.0, 200.0, 5.0).finished();
  double damping_ratio = 1.0;
  // tilt-slide only: every coupled mode damped at this ratio (modal_damping.h) instead of 2 damping_ratio
  // sqrt(K_i Lambda_ii); the stiffness stays. Robot 2026-12-21: 29 of 50 tilt-search attempts rang on joint 6 at ~40 Hz
  // into the speed guards, as the spiral did (spiral_search_k_xy).
  // extract too: the pull out of the tight holes rang the same way (0.2 rad/s, +-36 N for 1-2 s) and the peg crept down
  // in the fingers; hanging low it met the board on the next approach (5 of 11 rung pulls, 0 of 18 quiet), once it
  // slipped out. <= 0: off, the diagonal damping.
  double modal_damping = 0.0;
  // Hz, libfranka's low-pass on the commanded torques (1000 = off, libfranka's default 100). Robot
  // 2026-11-05, 2 deg tilts at 200 Nm/rad: 50 and 100 vibrate at ~30 Hz into the
  // speed guard once the wrist breaks free; 1000 tracked them calmly (twice).
  double cutoff_hz = 1000.0;
  double peg_tip_z = 0.1424;
  double peg_axis_y = -0.01649;  // hand -y, as franka_ws grasps (confirmed 2026-11-21; +0.01649 until then)
  double peg_axis_x = 0.0;  // the rectangle and L pegs sit off the hand's y axis (pipeline grasps.yaml)
  std::string result_path;  // tilt-slide: --result FILE, the run's outcome and belief as JSON (written on failure too)
  double lift_m = 0.15;  // lift mode: straight up this far
  // peck mode (pipeline insert, holes with >= 2 mm clearance): position-controlled pecks on a hexagonal grid about
  // --hole-xy, nearest first: over the point at peck_hover above --board-z, down at peck_speed until contact (the
  // force estimate's fast change, or the tip held back) or the tip --insert-depth below the board (inserted).
  double peck_spacing = 0.0017;  // m between grid points (the allowed xy error is spacing / sqrt(3))
  double peck_radius = 0.006;    // m about --hole-xy
  double peck_hover = 0.006;     // m above the board for the moves between points
  double peck_speed = 0.003;     // m/s down
  double peck_contact_force = 5.0;   // N: the torque-sensor wrench's change faster than its 0.25 s mean
  double peck_free_travel = 0.0025;  // m down before the contact check (the estimate jumps when a move starts)
  double peck_in_depth = 0.0025;     // m: a contact this far below the board is the peg in the hole (stuck)
  // m: the reported tip off the commanded one (held back). The descent tracks within 0.05 mm (robot 2026-11-21);
  // 1 mm pressed hard (the force estimate read 0 N in free air and on some contacts).
  // m: the tip held back, i.e. above the command by this much more than when the contact check started (robot
  // 2026-11-21: the absolute offset reached 1.1 mm in free air, 0.5 mm and 1 mm thresholds stopped in the air).
  double peck_max_error = 0.0006;
  // m: within the free travel (no contact check yet), the tip held back this much more than at the descent's start
  // is a contact too (0: none). Robot 2026-11-23, round / hexagon 0.03 mm: the board 2.1 mm above vision's, the
  // contact taken for the estimate in the air, the retry's 1.5 mm free travel pressed into the board and tripped
  // posture_max_error (1.5 mm) before its check began. Free descents: at most 0.36 mm within their first 3 mm.
  double peck_early_held = 0.001;
  int peck_max_points = 60;
  // --peck-touch X Y (repeatable): after pecks that did not insert, touch the board at these points (base frame),
  // fit a local board plane when >= 3 points are given, then return over the first point and classify its contact.
  std::vector<Eigen::Vector2d> peck_touch_xy;
  // centre mode (pipeline insert, 2026-11-21: after an insertion, before the release): the peg in the hole, the tip
  // moves straight along each of --centre-dirs-deg (base frame, from +x towards +y) from where it is, at most
  // --centre-reach, at centre_speed, internal joint position controller, orientation kept, until it touches a wall
  // (the torque-sensor wrench's change faster than its 0.25 s mean by centre_contact_force after
  // centre_free_travel, or the tip held back centre_max_error behind the command along the move), then back to
  // the start. The result lists the touches (the tip there): pipeline insert fits the hole centre to them.
  std::vector<double> centre_dirs_deg;
  double centre_reach = 0.004;          // m
  double centre_speed = 0.001;          // m/s
  double centre_contact_force = 5.0;    // N
  double centre_free_travel = 0.0002;   // m
  double centre_max_error = 0.0003;     // m
  double centre_min_depth = 0.005;      // m: the tip at least this far below --board-z (in the hole)
  // lift mode: --to-z Z (the tip to that base z instead of --lift-m), --upright (the peg turned vertical, yaw kept)
  double lift_to_z = std::nan("");
  bool lift_upright = false;
  // lift mode: --to-xy X Y, the tip also to this base xy (pipeline extract: a peg put back over its seat), at most
  // lift_max_xy away
  double lift_to_x = std::nan("");
  double lift_to_y = std::nan("");
  double lift_max_xy = 0.02;
  // move mode (and merged approach for extract/peck/tilt-slide): joint-space move to --target-q
  bool has_target_q = false;
  Vector7d target_q = Vector7d::Zero();
  double travel_z = std::nan("");
  double target_z = std::nan("");
  // merged release + lift (for lift, centre, peck, tilt-slide): open gripper to --release-width and lift
  double release_width = std::nan("");
  double release_lift_to_z = std::nan("");
  double release_lift_m = std::nan("");
  // extract mode (pipeline extract / campaign, 2026-11-23): pull a peg out of a hole with the empty hand. The EE
  // frame is where the held peg's tip would be (--peg-axis-*, --peg-tip-z). Open the fingers to --open-width; joint
  // moves to --grasp-pose's xy and rotation (its z is ignored) and down to --extract-hover-z; then a Cartesian
  // impedance stiff in z, soft in x, y, tilt and yaw (--extract-stiffness): down at --extract-speed until the fingers'
  // roof touches the peg top (the force estimate's fast change, or the tip held back), press --extract-press N, grasp
  // (--grasp-width: finger B pushes the peg into A's V, which pulls the soft hand onto the peg), drop the press, pull
  // straight up at --extract-pull-speed until the tip is --extract-clear above --board-z, then a joint move
  // --extract-lift up.
  bool has_grasp_pose = false;
  Eigen::Matrix4d grasp_pose = Eigen::Matrix4d::Identity();
  double extract_hover_z = std::nan("");
  double extract_min_z = std::nan("");
  Vector6d extract_stiffness = (Vector6d() << 300.0, 300.0, 4000.0, 20.0, 20.0, 2.0).finished();
  // Until the roof is on the peg: stiff in every axis. Robot 2026-11-23: with the soft gains from the start the empty
  // hand drifted 6 mm (base -x) and tilted 0.8 deg in free air within 2 s (the model's ~2 N error on a 300 N/m spring).
  // The soft gains start at the grasp, with the stiff spring's mean wrench during the press as a feed-forward (the
  // model error, held) and the targets moved to where the hand is: nothing jumps, and the fingers move the hand.
  Vector6d extract_descent_stiffness = (Vector6d() << 3000.0, 3000.0, 4000.0, 200.0, 200.0, 20.0).finished();
  // 1/s: the descent's x / y spring force integrated into a feed-forward (at most extract_descent_ff_max), frozen at the
  // roof's contact. Robot 2026-12-21: at 1200 N/m the model's 4-6 N error left the hand 3-5 mm short along x at every
  // hole; the closing V pulls the hand back over ~4.5 mm, at 4.8 mm it caught on the L-shape (fingers at 25.3 instead of
  // 21.7 mm, 6 grasps in a row). Stiffer rang on joint 6 (2026-11-27). 0: off.
  double extract_descent_integral = 0.0;
  double extract_descent_ff_max = 10.0;  // N
  // m: only the offset beyond this is integrated. The closing V needs some: its slide presses the peg home (robot
  // 2026-12-21, offset cancelled whole: the peg seated 0.1-0.2 mm less deep, a binding rectangle slipped out of the
  // fingers, 1 of 18; at 2.5-4.5 mm none of ~130).
  double extract_descent_keep = 0.0035;
  double extract_speed = 0.003;          // m/s, the compliant descent
  double extract_contact_force = 4.0;    // N, upward z force change against tracked free-air mean when stalled
  double extract_free_travel = 0.003;    // m of descent before the contact check
  double extract_max_held = 0.001;       // m: the tip held above the z target beyond its tracked free-air lag while stalled
  double extract_press = 3.0;            // N down on the peg top while the fingers close
  double extract_pull_speed = 0.005;     // m/s
  double extract_pull_max_lag = 0.004;   // m: the tip below the rising z target (the peg stuck): fail
  double extract_clear = 0.005;          // m above --board-z: out of the hole
  double extract_lift = 0.10;            // m, joint move up at the end
  double extract_lift_to_z = std::nan("");  // m: instead, up to this tip z (pipeline: the travel height with a peg)
  // The pull (robot 2026-11-23, hexagon): with the 20 Nm/rad tilt of the grasp the hand pitched 0.6-1.9 deg while
  // pulling and jammed the peg in the 0.03 mm hole (15 N, stick-slip). The pull keeps the orientation the peg had
  // seated deep in the hole (its axis) with --extract-pull-stiffness, rises along that axis, and wiggles the tilt
  // (--extract-wiggle-deg at --extract-wiggle-hz, as the tilt search's wiggle) while the tip lags by more than
  // --extract-wiggle-lag. Lagging --extract-pull-max-lag the target stops rising (that pull held, the wiggle on) until
  // the tip catches up to half of it; stalled longer than --extract-stuck-time in a row: stuck.
  Vector6d extract_pull_stiffness = (Vector6d() << 300.0, 300.0, 4000.0, 200.0, 200.0, 2.0).finished();
  double extract_wiggle_deg = 0.25;
  double extract_wiggle_hz = 3.0;
  double extract_wiggle_lag = 0.0015;    // m
  double extract_stuck_time = 4.0;       // s
  // m: the hand pulled sideways from --grasp-pose (descent, grasp) or from the pull's line (in the hole) by more: fail.
  // Robot 2026-11-23: from the vision hole it tripped as the peg left the hole (the held force let go, 3 mm snap).
  double extract_max_xy = 0.006;
  double extract_max_yaw_deg = 12.0;     // deg: the hand turned about the peg axis by more: fail
  double extract_max_start_xy = 0.03;    // m: the start's tip from --grasp-pose's xy at most
  double open_width = std::nan("");      // m, fingers before the descent
  double grasp_width = std::nan("");     // m, the seat's width (grasps.yaml)
  double grasp_force = 35.0;             // N (fingers README: 30-40)
  double grasp_speed = 0.02;             // m/s
  double grasp_eps_inner = 0.003;        // m: narrower than --grasp-width accepted (pegs sit deeper in the print)
  double grasp_eps_outer = 0.001;        // m: wider accepted
  double grasp_timeout = 8.0;            // s
  double min_grasp_width = 0.0;          // m: if > 0, check gripper width >= this before peck / tilt-slide (detect dropped peg)
  bool yes = false;  // --yes: no Enter before the posture move and the run (pipeline insert, after its first attempt)
  double load_mass = 0.0;
  std::array<double, 3> load_com{{0.0, 0.0, 0.0}};
  // Payload mounted on panda_link6 (e.g. Azure Kinect + bracket; does not rotate with joint 7).
  // Transformed into the flange frame at the robot's initial q7 before calling robot.setLoad().
  double link6_load_mass = 0.0;
  std::array<double, 3> link6_load_com{{0.0, 0.0, 0.0}};
  // Calibrated joint encoder offsets (rad, true = measured + offset). When non-zero, FK, Jacobian, arm angle,
  // and position paths all run in the calibrated frame (q_true = q_meas + joint_offsets) while commanding q_meas.
  Vector7d joint_offsets = Vector7d::Zero();
  double insert_depth = 0.015;
  double max_lateral_error = 0.03;
  double max_descent = 0.03;
  double collision_force = 40.0;
  // Hard speed limits (fail, robot stops): every planned motion is <= 10 mm/s and a few deg/s; on the
  // robot (2026-11-02) a from-hole lift in the air moved fast enough to nearly hit the operator.
  double max_tip_speed = 0.05;    // m/s, measured
  double max_rot_speed = 0.3;     // rad/s, measured
  // tilt-slide upright only (the peg's lead already in the hole): the wall turns the peg upright faster than
  // upright_rate (2026-11-28, round_c0p03mm: 0.32-0.45 rad/s with the tip 3.5-3.9 mm in). <= 0: max_rot_speed.
  double max_upright_rot_speed = -1.0;  // rad/s, measured
  double max_joint_speed = 0.5;   // rad/s, any joint
  double move_speed = 0.01;
  double free_move_speed = 0.01;   // m/s, peak tip speed for free-air joint moves (lift, move, extract/peck transitions)
  double free_joint_speed = 0.3;   // rad/s, peak joint speed for free-air joint moves
  // 5 mm: on the robot (2026-11-02) joint stiction (>= 1.9 Nm on joint 4) held the tip up to ~2.4 mm
  // off in z at 1000 N/m after small moves and 9 mm while the wrist pitched about base y.
  double lift_tolerance = 0.005;  // the tip at most this far below the target (outside a capture)
  double lift_timeout = 5.0;
  double nullspace_scale = 0.05;  // fraction of the full joint gains (full_joint_gain), towards the start (or moved-to) joint angles
  std::string posture = "arm-angle";  // or "start"
  double arm_angle_deg = 0.0;
  double posture_joint_speed = 0.15;  // rad/s, peak joint speed of the posture move
  // --posture-fallback: a posture move that cannot be planned (arm_angle.h's walk) is skipped, as --posture start.
  bool posture_fallback = false;
  double posture_max_force = 5.0;  // N, before the posture move (at rest: the tip must be free)
  // During it: the reported tip off the commanded one (contact holds it back), and a loose force backstop
  // (robot 2026-11-21: O_F_ext_hat_K drifted 5 N within 0.5 s of a free lift under the internal controller).
  double posture_max_error = 0.0015;  // m
  double posture_max_force_change = 15.0;  // N
  double posture_lift = 0.02;  // m: the posture move turns the elbow this far above the start
  bool dry_run = false;  // check the options, print the plan, do not connect
  double force_sign = 0.0;  // of the force estimate (tilt-slide, spiral): +-1
  tilt_slide::Config tilt;  // tilt-slide mode; press, insert depth, move speed and stiffness set from above
  // spiral mode (spiral_search.h): its --spiral-* options; the start, board, insert depth, stiffness, force sign, bias
  // limit and lift settings from the shared options (copied after parsing).
  spiral_search::Config spiral;
  // The spiral's gains (robot 2026-12-21). On --stiffness (3000 3000 1000 N/m, 200 Nm/rad tilt) with the damping
  // sized from the diagonal task inertia at the tip (which inflates the wrist's ~4-5x), joint 6 saw ~30 Nms/rad; its
  // torque slewed 2200-2500 Nm/s into libfranka's 1000 Nm/s rate limit, the lag turned the damping into a drive, and the
  // peg rang at ~40 Hz (fx +-30 N) into the 0.3 rad/s rotation guard: in the hold in the 1 mm holes (0/5), in the
  // spiral on the 0.2 mm holes' rims. So the whole spiral run damps every coupled mode at its ratio
  // (D = 2 zeta (Lambda # K), the double diagonalisation, instead of 2 zeta sqrt(K_i Lambda_ii)); the press and the
  // spiral run on the search set, the hold on the hold set (it floats xy and z on the tip: their stiffness only sizes
  // the damping), the other phases on --stiffness / damping_ratio; the gains slew from where they are (a capture
  // lost after 10 ms does not snap them), the full stiffness per spiral_gain_ramp.
  double spiral_search_k_xy = 1500.0;  // N/m
  double spiral_search_k_z = 1000.0;   // N/m (the press is a z-spring offset: keep --stiffness's)
  double spiral_search_k_tilt = 80.0;  // Nm/rad, about base x and y (the yaw keeps --stiffness's)
  double spiral_search_zeta = 0.7;
  double spiral_hold_k_xy = 200.0;    // N/m
  double spiral_hold_k_z = 300.0;     // N/m
  double spiral_hold_k_tilt = 60.0;   // Nm/rad
  double spiral_hold_zeta = 0.7;
  double spiral_gain_ramp = 0.1;  // s
};

struct Sample {
  double time;
  int phase;
  int segment;
  std::array<double, 7> q, dq, tau_J, tau_d;
  std::array<double, 3> p, r, p_d, r_d;
  std::array<double, 6> f_ext;
  double press;
  double psi, psi_d;  // arm angle and the posture move's target (rad); psi_d NaN with --posture start
  double unix_time;   // wall clock when the sample was taken (s since the epoch): syncs the log with videos
};

// Wall-clock seconds since the epoch (system_clock: a vDSO read, cheap enough for the 1 kHz loop).
double unixNow() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error(message);
}

Vector6d readVector6(char** argv, int& i, int argc, const std::string& name) {
  if (i + 6 >= argc) {
    fail(name + " needs 6 values");
  }
  Vector6d v;
  for (int k = 0; k < 6; ++k) {
    v(k) = std::stod(argv[++i]);
  }
  return v;
}

Options parseOptions(int argc, char** argv) {
  Options o;
  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        fail(arg + " needs a value");
      }
      return argv[++i];
    };
    if (arg == "--stiffness") {
      o.stiffness = readVector6(argv, i, argc, arg);
    } else if (arg == "--modal-damping") {  // tilt-slide: modal damping at this ratio (0: the diagonal damping)
      o.modal_damping = std::stod(next());
    } else if (arg == "--peg-tip-z") {
      o.peg_tip_z = std::stod(next());
    } else if (arg == "--peg-axis-y") {
      o.peg_axis_y = std::stod(next());
    } else if (arg == "--load-mass") {
      o.load_mass = std::stod(next());
    } else if (arg == "--load-com") {
      for (int k = 0; k < 3; ++k) {
        o.load_com[k] = std::stod(next());
      }
    } else if (arg == "--link6-load-mass") {
      o.link6_load_mass = std::stod(next());
    } else if (arg == "--link6-load-com") {
      for (int k = 0; k < 3; ++k) {
        o.link6_load_com[k] = std::stod(next());
      }
    } else if (arg == "--joint-offsets") {
      for (int k = 0; k < 7; ++k) {
        o.joint_offsets(k) = std::stod(next());
      }
    } else if (arg == "--insert-depth") {
      o.insert_depth = std::stod(next());
    } else if (arg == "--max-tip-speed") {
      o.max_tip_speed = std::stod(next());
    } else if (arg == "--max-rot-speed") {
      o.max_rot_speed = std::stod(next());
    } else if (arg == "--max-upright-rot-speed") {
      o.max_upright_rot_speed = std::stod(next());
    } else if (arg == "--max-joint-speed") {
      o.max_joint_speed = std::stod(next());
    } else if (arg == "--max-descent") {
      o.max_descent = std::stod(next());
    } else if (arg == "--slide-dir-deg") {
      o.tilt.slide_dir_deg = std::stod(next());
    } else if (arg == "--tilt-deg") {
      o.tilt.tilt_deg = std::stod(next());
    } else if (arg == "--peg-radius") {
      o.tilt.peg_radius = std::stod(next());
    } else if (arg == "--approach") {
      o.tilt.approach = std::stod(next());
    } else if (arg == "--slide-length") {
      o.tilt.slide_length = std::stod(next());
    } else if (arg == "--lines") {
      o.tilt.lines = std::stoi(next());
    } else if (arg == "--line-spacing") {
      o.tilt.line_spacing = std::stod(next());
    } else if (arg == "--board-ref-travel") {  // tilt-slide: m of slide where the lead is on the board for certain
      o.tilt.board_ref_travel = std::stod(next());
    } else if (arg == "--contact-force") {
      o.tilt.contact_force = std::stod(next());
    } else if (arg == "--hole-error") {
      o.tilt.hole_error = std::stod(next());
    } else if (arg == "--located-radius") {
      o.tilt.located_radius = std::stod(next());
    } else if (arg == "--start-grace") {  // tilt-slide --start-in-hole: m of target travel a start stall is stiction
      o.tilt.start_grace = std::stod(next());
    } else if (arg == "--start-in-hole") {  // tilt-slide: the lead starts inside the near rim (needs --board-plane)
      o.tilt.start_in_hole = true;
    } else if (arg == "--hole-xy") {
      o.tilt.has_hole_xy = true;
      o.tilt.hole_xy.x() = std::stod(next());
      o.tilt.hole_xy.y() = std::stod(next());
    } else if (arg == "--board-plane") {
      o.tilt.has_board_plane = true;
      for (int k = 0; k < 3; ++k) {
        o.tilt.plane_point(k) = std::stod(next());
      }
      o.tilt.plane_slope.x() = std::stod(next());
      o.tilt.plane_slope.y() = std::stod(next());
    } else if (arg == "--lift-m") {
      o.lift_m = std::stod(next());
    } else if (arg == "--free-move-speed") {
      o.free_move_speed = std::stod(next());
    } else if (arg == "--free-joint-speed") {
      o.free_joint_speed = std::stod(next());
    } else if (arg == "--target-q") {
      o.has_target_q = true;
      for (int k = 0; k < 7; ++k) {
        o.target_q(k) = std::stod(next());
      }
    } else if (arg == "--travel-z") {
      o.travel_z = std::stod(next());
    } else if (arg == "--target-z") {
      o.target_z = std::stod(next());
    } else if (arg == "--release-width") {
      o.release_width = std::stod(next());
    } else if (arg == "--release-lift-to-z") {
      o.release_lift_to_z = std::stod(next());
    } else if (arg == "--release-lift-m") {
      o.release_lift_m = std::stod(next());
    } else if (arg == "--peck-spacing") {
      o.peck_spacing = std::stod(next());
    } else if (arg == "--peck-radius") {
      o.peck_radius = std::stod(next());
    } else if (arg == "--peck-hover") {
      o.peck_hover = std::stod(next());
    } else if (arg == "--peck-speed") {
      o.peck_speed = std::stod(next());
    } else if (arg == "--peck-contact-force") {
      o.peck_contact_force = std::stod(next());
    } else if (arg == "--peck-free-travel") {
      o.peck_free_travel = std::stod(next());
    } else if (arg == "--peck-max-points") {
      o.peck_max_points = std::stoi(next());
    } else if (arg == "--max-bias") {  // tilt-slide: N, the tare's limit (the torque-sensor wrench's offset at rest)
      o.tilt.max_bias = std::stod(next());
    } else if (arg == "--centre-dirs-deg") {  // centre: comma-separated directions, deg
      std::stringstream list(next());
      std::string item;
      while (std::getline(list, item, ',')) {
        o.centre_dirs_deg.push_back(std::stod(item));
      }
    } else if (arg == "--centre-reach") {
      o.centre_reach = std::stod(next());
    } else if (arg == "--peck-touch") {
      const double x = std::stod(next());
      const double y = std::stod(next());
      o.peck_touch_xy.emplace_back(x, y);
    } else if (arg == "--peck-max-error") {
      o.peck_max_error = std::stod(next());
    } else if (arg == "--to-z") {
      o.lift_to_z = std::stod(next());
    } else if (arg == "--upright") {
      o.lift_upright = true;
    } else if (arg == "--to-xy") {
      o.lift_to_x = std::stod(next());
      o.lift_to_y = std::stod(next());
    } else if (arg == "--grasp-pose") {  // extract: 16 values, row-major 4x4, the peg tip frame in base
      if (i + 16 >= argc) {
        fail("--grasp-pose needs 16 values");
      }
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          o.grasp_pose(r, c) = std::stod(argv[++i]);
        }
      }
      o.has_grasp_pose = true;
    } else if (arg == "--extract-hover-z") {
      o.extract_hover_z = std::stod(next());
    } else if (arg == "--extract-min-z") {
      o.extract_min_z = std::stod(next());
    } else if (arg == "--extract-stiffness") {
      o.extract_stiffness = readVector6(argv, i, argc, arg);
    } else if (arg == "--extract-descent-integral") {  // 1/s, the descent's x / y force error integrated (0: off)
      o.extract_descent_integral = std::stod(next());
    } else if (arg == "--extract-descent-stiffness") {
      o.extract_descent_stiffness = readVector6(argv, i, argc, arg);
    } else if (arg == "--extract-pull-stiffness") {
      o.extract_pull_stiffness = readVector6(argv, i, argc, arg);
    } else if (arg == "--extract-wiggle-deg") {
      o.extract_wiggle_deg = std::stod(next());
    } else if (arg == "--extract-wiggle-hz") {
      o.extract_wiggle_hz = std::stod(next());
    } else if (arg == "--extract-wiggle-lag") {
      o.extract_wiggle_lag = std::stod(next());
    } else if (arg == "--extract-stuck-time") {
      o.extract_stuck_time = std::stod(next());
    } else if (arg == "--extract-speed") {
      o.extract_speed = std::stod(next());
    } else if (arg == "--extract-contact-force") {
      o.extract_contact_force = std::stod(next());
    } else if (arg == "--extract-press") {
      o.extract_press = std::stod(next());
    } else if (arg == "--extract-pull-speed") {
      o.extract_pull_speed = std::stod(next());
    } else if (arg == "--extract-pull-max-lag") {
      o.extract_pull_max_lag = std::stod(next());
    } else if (arg == "--extract-clear") {
      o.extract_clear = std::stod(next());
    } else if (arg == "--extract-lift-to-z") {
      o.extract_lift_to_z = std::stod(next());
    } else if (arg == "--extract-lift") {
      o.extract_lift = std::stod(next());
    } else if (arg == "--extract-max-xy") {
      o.extract_max_xy = std::stod(next());
    } else if (arg == "--open-width") {
      o.open_width = std::stod(next());
    } else if (arg == "--grasp-width") {
      o.grasp_width = std::stod(next());
    } else if (arg == "--grasp-force") {
      o.grasp_force = std::stod(next());
    } else if (arg == "--grasp-eps-inner") {
      o.grasp_eps_inner = std::stod(next());
    } else if (arg == "--grasp-eps-outer") {
      o.grasp_eps_outer = std::stod(next());
    } else if (arg == "--min-grasp-width") {
      o.min_grasp_width = std::stod(next());
    } else if (arg == "--plunge") {
      o.tilt.plunge_board_z = std::stod(next());
    } else if (arg == "--plunge-in-depth") {
      o.tilt.plunge_in_depth = std::stod(next());
    } else if (arg == "--board-z") {  // vision's board top: descents take contact only near it
      o.tilt.board_z_hint = std::stod(next());
    } else if (arg == "--line-offsets") {  // tilt-slide: comma-separated line offsets (m), in order
      std::stringstream list(next());
      std::string item;
      while (std::getline(list, item, ',')) {
        o.tilt.line_offsets.push_back(std::stod(item));
      }
    } else if (arg == "--line-centre") {  // tilt-slide: m across the slide, the lines' centre from the expected hole
      o.tilt.line_centre = std::stod(next());
    } else if (arg == "--lift-at-end") {
      o.tilt.lift_at_end = true;
    } else if (arg == "--result") {
      o.result_path = next();
    } else if (arg == "--yes") {
      o.yes = true;
    } else if (arg == "--peg-axis-x") {
      o.peg_axis_x = std::stod(next());
    } else if (arg == "--spiral-pitch") {
      o.spiral.pitch = std::stod(next());
    } else if (arg == "--spiral-radius") {
      o.spiral.radius = std::stod(next());
    } else if (arg == "--spiral-speed") {  // spiral mode (spiral_search.h): m/s along the spiral
      o.spiral.speed = std::stod(next());
    } else if (arg == "--spiral-press-scale") {  // the search's press and feed-forward x this (the hold presses fully)
      o.spiral.press_scale = std::stod(next());
    } else if (arg == "--spiral-yaw-step-deg") {  // the passes' yaw offsets 0, +, -
      o.spiral.yaw_step_deg = std::stod(next());
    } else if (arg == "--spiral-timeout") {  // s from the descent's start
      o.spiral.timeout = std::stod(next());
    } else if (arg == "--lead-across") {
      o.tilt.lead_across = std::stod(next());
    } else if (arg == "--wiggle-amp-deg") {
      o.tilt.wiggle_amp_deg = std::stod(next());
    } else if (arg == "--lead-run-up") {
      o.tilt.lead_run_up = std::stod(next());
    } else if (arg == "--lift-tolerance") {
      o.lift_tolerance = std::stod(next());
    } else if (arg == "--posture") {
      o.posture = next();
    } else if (arg == "--arm-angle-deg") {
      o.arm_angle_deg = std::stod(next());
    } else if (arg == "--posture-max-force-change") {
      o.posture_max_force_change = std::stod(next());
    } else if (arg == "--posture-fallback") {
      o.posture_fallback = true;
    } else if (arg == "--posture-max-force") {
      o.posture_max_force = std::stod(next());
    } else if (arg == "--force-sign") {
      o.force_sign = std::stod(next());
    } else if (arg == "--dry-run") {
      o.dry_run = true;
    } else {
      fail("unknown option " + arg);
    }
  }
  if (o.posture != "arm-angle" && o.posture != "start") {
    fail("--posture must be arm-angle or start");
  }
  if (o.posture_max_force <= 0.0 || o.posture_max_force_change <= 0.0) {
    fail("--posture-max-force and --posture-max-force-change must be positive");
  }
  if (!(o.free_move_speed > 0.0 && o.free_move_speed <= 0.35) ||
      !(o.free_joint_speed > 0.0 && o.free_joint_speed <= 1.5)) {
    fail("--free-move-speed in (0, 0.35] m/s and --free-joint-speed in (0, 1.5] rad/s");
  }
  if (std::isfinite(o.release_width) && !(o.release_width > 0.0 && o.release_width <= 0.08)) {
    fail("--release-width must be in (0, 0.08] m");
  }
  if (std::isfinite(o.release_lift_m) && !(o.release_lift_m > 0.0 && o.release_lift_m <= 0.3)) {
    fail("--release-lift-m must be in (0, 0.3] m");
  }
  if (o.has_target_q) {
    if (!o.target_q.allFinite()) {
      fail("--target-q must have 7 finite joint angles in rad");
    }
    for (int i = 0; i < 7; ++i) {
      if (o.target_q(i) < arm_angle::kQMin(i) + 0.02 || o.target_q(i) > arm_angle::kQMax(i) - 0.02) {
        fail("--target-q joint " + std::to_string(i + 1) + " (" + std::to_string(o.target_q(i)) +
             " rad) is outside the Panda joint limits");
      }
    }
  }
  if ((o.stiffness.array() <= 0.0).any()) {
    fail("--stiffness must be positive");
  }
  if (!(o.modal_damping >= 0.0 && o.modal_damping <= 2.0)) {
    fail("--modal-damping: a ratio in [0, 2] (0: off)");
  }
  o.tilt.press = o.press;
  o.tilt.insert_depth = o.insert_depth;
  o.tilt.move_speed = o.move_speed;
  o.tilt.lateral_stiffness = std::min(o.stiffness(0), o.stiffness(1));
  o.tilt.yaw_stiffness = o.stiffness(5);
  o.tilt.lift_tolerance = o.lift_tolerance;
  o.tilt.lift_timeout = o.lift_timeout;
  o.tilt.force_sign = o.force_sign;
  o.spiral.approach = o.tilt.approach;
  o.spiral.has_hole_xy = o.tilt.has_hole_xy;
  o.spiral.hole_xy = o.tilt.hole_xy;
  o.spiral.has_board_plane = o.tilt.has_board_plane;
  o.spiral.plane_point = o.tilt.plane_point;
  o.spiral.plane_slope = o.tilt.plane_slope;
  o.spiral.board_z = o.tilt.board_z_hint;
  o.spiral.insert_depth = o.insert_depth;
  o.spiral.move_speed = o.move_speed;
  o.spiral.z_stiffness = o.stiffness(2);
  o.spiral.lateral_stiffness = std::min(o.stiffness(0), o.stiffness(1));
  o.spiral.yaw_stiffness = o.stiffness(5);
  o.spiral.force_sign = o.force_sign;
  o.spiral.max_bias = o.tilt.max_bias;
  o.spiral.lift_at_end = o.tilt.lift_at_end;
  o.spiral.lift_tolerance = o.lift_tolerance;
  o.spiral.lift_timeout = o.lift_timeout;
  o.spiral.max_move_force = o.tilt.max_move_force;
  return o;
}

Eigen::Vector3d vectorFromRotation(const Eigen::Matrix3d& rotation) {
  const Eigen::AngleAxisd aa(rotation);
  return aa.angle() * aa.axis();
}

// Flange -> peg tip: the Franka Hand frame is the flange frame rotated -45 deg about z; the tip
// is at (peg_axis_x, peg_axis_y, peg_tip_z) in it.
Eigen::Affine3d flangeToTip(const Options& o) {
  Eigen::Affine3d hand = Eigen::Affine3d::Identity();
  hand.linear() = Eigen::AngleAxisd(-M_PI / 4.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  Eigen::Affine3d tip = Eigen::Affine3d::Identity();
  tip.translation() = Eigen::Vector3d(o.peg_axis_x, o.peg_axis_y, o.peg_tip_z);
  return hand * tip;
}

std::array<double, 16> toArray(const Eigen::Affine3d& transform) {
  std::array<double, 16> out{};
  Eigen::Map<Eigen::Matrix4d>(out.data()) = transform.matrix();
  return out;
}

void writeLog(const std::string& path, const std::vector<Sample>& log, size_t count) {
  std::ofstream file(path);
  if (!file) {
    std::cerr << "cannot write " << path << std::endl;
    return;
  }
  file << "time,phase,segment,press";
  for (const char* name : {"q", "dq", "tau_J", "tau_d"}) {
    for (int i = 0; i < 7; ++i) {
      file << "," << name << i;
    }
  }
  for (const char* name : {"p", "r", "p_d", "r_d"}) {
    for (const char* axis : {"x", "y", "z"}) {
      file << "," << name << "_" << axis;
    }
  }
  for (const char* axis : {"fx", "fy", "fz", "tx", "ty", "tz"}) {
    file << ",f_ext_" << axis;
  }
  file << ",psi,psi_d,unix_time\n";
  file.precision(10);
  for (size_t i = 0; i < count; ++i) {
    const Sample& s = log[i];
    file << s.time << "," << s.phase << "," << s.segment << "," << s.press;
    for (const auto* a : {&s.q, &s.dq, &s.tau_J, &s.tau_d}) {
      for (double v : *a) {
        file << "," << v;
      }
    }
    for (const auto* a : {&s.p, &s.r, &s.p_d, &s.r_d}) {
      for (double v : *a) {
        file << "," << v;
      }
    }
    for (double v : s.f_ext) {
      file << "," << v;
    }
    file << "," << s.psi << "," << s.psi_d << "," << std::setprecision(16) << s.unix_time << std::setprecision(10) << "\n";
  }
  std::cout << "wrote " << count << " samples to " << path << std::endl;
}

std::string jsonString(const std::string& text) {
  std::string out = "\"";
  for (char ch : text) {
    if (ch == '"' || ch == '\\') {
      out += '\\';
      out += ch;
    } else if (ch == '\n') {
      out += "\\n";
    } else if (static_cast<unsigned char>(ch) >= 0x20) {
      out += ch;
    }
  }
  return out + "\"";
}

std::string jsonNumber(double v) {
  if (!std::isfinite(v)) {
    return "null";
  }
  std::ostringstream out;
  out.precision(10);
  out << v;
  return out.str();
}

std::string jsonVector(const Eigen::VectorXd& v) {
  if (!v.allFinite()) {
    return "null";
  }
  std::ostringstream out;
  out.precision(10);
  out << "[";
  for (int i = 0; i < v.size(); ++i) {
    out << (i ? ", " : "") << v(i);
  }
  out << "]";
  return out.str();
}

// tilt-slide --result: what the run did and the belief it leaves (pipeline insert reads it). stage: how far the
// program got (options, connect, posture, run, done); error: the failure's message, empty when it ended normally.
// peck mode: its fields (JSON members, each starting with ",\n  ") and whether it inserted.
std::string g_result_extra;
bool g_result_inserted = false;

void writeResult(const std::string& path, const tilt_slide::TiltSlide* tilt, const std::string& stage,
                 const std::string& error, const Eigen::Vector3d& start_p, const Eigen::Vector3d& end_p,
                 const spiral_search::SpiralSearch* spiral = nullptr) {
  if (path.empty()) {
    return;
  }
  std::ofstream file(path);
  if (!file) {
    std::cerr << "cannot write " << path << std::endl;
    return;
  }
  file.precision(10);
  file << "{\n  \"ok\": " << (error.empty() ? "true" : "false") << ",\n  \"stage\": " << jsonString(stage)
       << ",\n  \"error\": " << (error.empty() ? "null" : jsonString(error)) << ",\n  \"start_tip\": " << jsonVector(start_p)
       << ",\n  \"end_tip\": " << jsonVector(end_p);
  bool inserted = g_result_inserted;
  file << ",\n  \"outcomes\": [";
  if (tilt != nullptr) {
    for (size_t i = 0; i < tilt->outcomes().size(); ++i) {
      inserted = inserted || tilt->outcomes()[i] == tilt_slide::kInserted;
      file << (i ? ", " : "") << jsonString(tilt_slide::outcomeName(tilt->outcomes()[i]));
    }
  }
  if (spiral != nullptr && spiral->outcome() != tilt_slide::kRunning) {
    inserted = inserted || spiral->outcome() == tilt_slide::kInserted;
    file << jsonString(tilt_slide::outcomeName(spiral->outcome()));
  }
  file << "],\n  \"inserted\": " << (inserted ? "true" : "false");
  if (spiral != nullptr) {  // spiral mode: its belief (the pipeline's tilt fields where they mean the same) and counts
    const Eigen::Vector2d g = spiral->planeSlope();
    file << ",\n  \"method\": \"spiral\",\n  \"expected_hole\": " << jsonVector(spiral->expectedHole())
         << ",\n  \"hold_xy\": " << (spiral->held() ? jsonVector(spiral->holdXy()) : "null")
         << ",\n  \"dip_lead\": null,\n  \"plunge\": \"none\"";
    if (end_p.allFinite()) {
      const double z = spiral->boardAt(end_p.head<2>());
      file << ",\n  \"plane\": {\"point\": " << jsonVector(Eigen::Vector3d(end_p.x(), end_p.y(), z))
           << ", \"slope\": " << jsonVector(g) << "}"
           << ",\n  \"end_above_board\": " << end_p.z() - z;
    } else {
      file << ",\n  \"plane\": null,\n  \"end_above_board\": null";
    }
    file << ",\n  \"contact_z\": " << (spiral->contacted() ? jsonNumber(spiral->contactZ()) : "null")
         << ",\n  \"contact_s\": " << jsonNumber(spiral->contactTime())
         << ",\n  \"first_capture_s\": " << jsonNumber(spiral->firstCaptureTime())
         << ",\n  \"insert_s\": " << jsonNumber(spiral->insertTime())
         << ",\n  \"captures\": " << spiral->captures() << ",\n  \"stalls\": " << spiral->stalls()
         << ",\n  \"lost\": " << spiral->losts() << ",\n  \"passes\": " << spiral->passes()
         << ",\n  \"wiggles\": " << spiral->wiggles()
         << ",\n  \"wiggle_amp_deg\": " << jsonNumber(spiral->wiggleAmplitude() * 180.0 / M_PI)
         << ",\n  \"radius_reached_m\": " << jsonNumber(spiral->radiusReached())
         << ",\n  \"mean_lag_m\": " << jsonNumber(spiral->meanLag())
         << ",\n  \"comp_m\": " << jsonVector(spiral->comp())
         << ",\n  \"yaw_peak_deg\": " << jsonNumber(spiral->yawPeakOffset() * 180.0 / M_PI)
         << ",\n  \"bias_n\": " << jsonNumber(spiral->bias())
         << ",\n  \"board_shift_m\": " << jsonNumber(spiral->boardShift())
         << ",\n  \"buzzes\": " << spiral->buzzes() << ",\n  \"press_cap\": " << jsonNumber(spiral->buzzCap())
         << ",\n  \"hold_cap\": " << jsonNumber(spiral->holdCap())
         << ",\n  \"buzz_rms_peak\": " << jsonNumber(spiral->buzzRmsPeak())
         << ",\n  \"yaw_brakes\": " << spiral->yawBrakes();
  }
  if (tilt != nullptr) {
    file << ",\n  \"expected_hole\": " << jsonVector(tilt->expectedHole().head<2>())
         << ",\n  \"slide_dir\": " << jsonVector(tilt->slideDir().head<2>())
         << ",\n  \"hold_xy\": " << (tilt->held() ? jsonVector(tilt->holdXy()) : "null")
         << ",\n  \"dip_lead\": " << (tilt->dipped() ? jsonVector(tilt->dipLead()) : "null")
         << ",\n  \"plunge\": " << jsonString(tilt->plungeResult());
    if (tilt->planeKnown() && end_p.allFinite()) {
      const double z = tilt->planeHeight(end_p.head<2>());
      file << ",\n  \"plane\": {\"point\": " << jsonVector(Eigen::Vector3d(end_p.x(), end_p.y(), z))
           << ", \"slope\": " << jsonVector(tilt->planeSlope()) << "}"
           << ",\n  \"end_above_board\": " << end_p.z() - z;
    } else {
      file << ",\n  \"plane\": null,\n  \"end_above_board\": null";
    }
    file << ",\n  \"wiggles\": " << tilt->wiggles() << ",\n  \"sweeps\": " << tilt->sweeps()
         << ",\n  \"locates\": " << tilt->locates() << ",\n  \"bias_n\": " << tilt->bias()
         << ",\n  \"air_push_peak_n\": " << tilt->airPushPeak();
  }
  file << g_result_extra << "\n}\n";
  std::cout << "wrote " << path << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0] << " <robot-hostname> <tilt-slide | spiral | lift | move | peck | centre | extract> <log.csv> [options]"
              << std::endl;
    return -1;
  }
  std::vector<Sample> log;
  size_t log_count = 0;
  const std::string log_path = argv[3];
  // For --result, also after a failure: kept outside the try block.
  std::string result_path;
  std::string stage = "options";
  std::unique_ptr<tilt_slide::TiltSlide> tilt;
  std::unique_ptr<spiral_search::SpiralSearch> spiral;  // spiral mode
  Eigen::Vector3d result_start = Eigen::Vector3d::Constant(std::nan(""));
  Eigen::Vector3d result_end = result_start;
  if (std::ifstream(log_path).good()) {
    std::cerr << log_path << " exists: pick a new log name" << std::endl;
    return 1;
  }
  try {
    const Options o = parseOptions(argc, argv);
    result_path = o.result_path;
    const bool tilt_mode = std::string(argv[2]) == "tilt-slide";
    const bool spiral_mode = std::string(argv[2]) == "spiral";
    const bool lift_mode = std::string(argv[2]) == "lift";
    const bool move_mode = std::string(argv[2]) == "move";
    const bool peck_mode = std::string(argv[2]) == "peck";
    const bool centre_mode = std::string(argv[2]) == "centre";
    const bool extract_mode = std::string(argv[2]) == "extract";
    if (!(tilt_mode || spiral_mode || lift_mode || move_mode || peck_mode || centre_mode || extract_mode)) {
      fail(std::string("unknown mode ") + argv[2] + " (tilt-slide, spiral, lift, move, peck, centre or extract)");
    }
    const bool hold_psi = o.posture == "arm-angle" && (tilt_mode || spiral_mode);
    const double deg = M_PI / 180.0;
    const double t_end = tilt_mode     ? 90.0 * o.tilt.lines
                         : spiral_mode ? o.spiral.timeout + 60.0
                         : lift_mode   ? 0.0
                         : move_mode   ? 0.0
                         : peck_mode   ? 6.0 * o.peck_max_points
                         : centre_mode ? 4.0 * static_cast<double>(o.centre_dirs_deg.size()) *
                                             (1.0 + o.centre_reach / o.centre_speed)
                                       : 60.0 + (o.extract_hover_z - o.extract_min_z) / o.extract_speed +
                                             0.05 / o.extract_pull_speed + o.grasp_timeout;
    std::cout << "torque command cutoff " << o.cutoff_hz << " Hz" << std::endl;
    std::cout << "stiffness " << o.stiffness.transpose()
              << ", press " << o.press << " N"
              << (tilt_mode && o.modal_damping > 0.0 ? ", modal damping ratio " + std::to_string(o.modal_damping)
                                                     : std::string())
              << std::endl;
    if (hold_psi) {
      std::cout << "posture: move along the self-motion to arm angle "
                << std::to_string(o.arm_angle_deg) << " deg (internal joint position controller, peak " << o.posture_joint_speed
                << " rad/s), then the null-space pull (scale " << o.nullspace_scale << ") towards it" << std::endl;
    } else {
      std::cout << "posture: joint impedance towards the start joint angles, null-space scale " << o.nullspace_scale
                << std::endl;
    }
    if (tilt_mode) {
      // Options check only: a peg pointing straight down (TCP z = base -z).
      // At the plunge's board z + half the approach when plunging (its start-height check; the real one once connected).
      const double check_z = std::isfinite(o.tilt.plunge_board_z) ? o.tilt.plunge_board_z + 0.5 * o.tilt.approach : 0.0;
      tilt_slide::TiltSlide check(o.tilt, Eigen::Vector3d(0.0, 0.0, check_z), Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal());
      std::cout << "tilt-slide: "
                << o.tilt.lines << " lines " << o.tilt.line_spacing * 1e3 << " mm apart, tilt "
                << o.tilt.tilt_deg << " deg, direction " << o.tilt.slide_dir_deg << " deg, approach "
                << o.tilt.approach * 1e3 << " mm, "
                << (o.tilt.has_hole_xy ? "from above the board, expected hole at (" +
                                             std::to_string(o.tilt.hole_xy.x() * 1e3) + ", " +
                                             std::to_string(o.tilt.hole_xy.y() * 1e3) + ") mm"
                                       : std::string("from above the board"))
                << (o.tilt.has_board_plane ? ", given board plane" : "")
                << (o.tilt.start_in_hole ? ", lead starts in the hole (--start-in-hole)" : "")
                << (o.tilt.start_grace > 0.0 ? ", start grace " + std::to_string(o.tilt.start_grace * 1e3) + " mm"
                                             : std::string())
                << (o.tilt.lift_at_end ? ", lift at the end" : "")
                << (std::isfinite(o.tilt.plunge_board_z)
                        ? ", plunge first (board z " + std::to_string(o.tilt.plunge_board_z * 1e3) + " mm, in the hole " +
                              std::to_string(o.tilt.plunge_in_depth * 1e3) + " mm below it)"
                        : std::string())
                << (std::isfinite(o.tilt.board_z_hint) || std::isfinite(o.tilt.plunge_board_z)
                        ? ", contacts only within " + std::to_string(o.tilt.board_window * 1e3) +
                              " mm above board z " +
                              std::to_string((std::isfinite(o.tilt.board_z_hint) ? o.tilt.board_z_hint
                                                                                  : o.tilt.plunge_board_z) * 1e3) + " mm"
                        : std::string())
                << std::endl;
      std::cout << "tilt-slide: peg radius " << o.tilt.peg_radius * 1e3 << " mm, lead run-up "
                << o.tilt.lead_run_up * 1e3 << " mm, slide " << o.tilt.slide_length * 1e3 << " mm, sized for a "
                << o.tilt.hole_error * 1e3 << " mm hole error, located search after a jam "
                << o.tilt.located_radius * 1e3 << " mm, lift force " << o.tilt.lift_force << " N, lift tolerance "
                << o.tilt.lift_tolerance * 1e3 << " mm" << std::endl;
      std::cout << "tilt-slide: lines centred " << o.tilt.line_centre * 1e3 << " mm across the slide from the hole, "
                << "lead " << o.tilt.lead_across * 1e3 << " mm across the peg axis; descents: target at most "
                << o.tilt.descent_max_lead * 1e3 << " mm below the tip, air push up to " << o.tilt.air_push_max
                << " N" << std::endl;
      if (!o.tilt.line_offsets.empty()) {
        std::cout << "tilt-slide: lines at offsets";
        for (double v : o.tilt.line_offsets) {
          std::cout << " " << v * 1e3;
        }
        std::cout << " mm, in that order" << std::endl;
      }
    } else if (spiral_mode) {
      // Options check only: a peg pointing straight down at the expected hole, half the approach above the board.
      const Eigen::Vector2d xy = o.spiral.has_hole_xy ? o.spiral.hole_xy : Eigen::Vector2d::Zero();
      const double board_check = o.spiral.has_board_plane
                                     ? o.spiral.plane_point.z() + o.spiral.plane_slope.dot(xy - o.spiral.plane_point.head<2>())
                                     : o.spiral.board_z;
      spiral_search::SpiralSearch check(o.spiral,
                                        Eigen::Vector3d(xy.x(), xy.y(), (std::isfinite(board_check) ? board_check : 0.0) +
                                                                            0.5 * o.spiral.approach),
                                        Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal());
      const spiral_search::Config& c = o.spiral;
      std::cout << "spiral: " << c.speed * 1e3 << " mm/s, pitch " << c.pitch * 1e3 << " mm out to " << c.radius * 1e3
                << " mm (one pass " << M_PI * c.radius * c.radius / (c.pitch * c.speed) << " s), then back in, out, ...; "
                << "yaw passes 0, +" << c.yaw_step_deg << ", -" << c.yaw_step_deg << " deg; timeout " << c.timeout
                << " s; press " << c.press * c.press_scale << " N on the z spring (" << c.press << " x " << c.press_scale
                << ") + " << c.feed_forward * c.press_scale << " N feed-forward; expected hole "
                << (c.has_hole_xy ? "(" + std::to_string(c.hole_xy.x() * 1e3) + ", " + std::to_string(c.hole_xy.y() * 1e3) +
                                        ") mm"
                                  : std::string("under the start tip"))
                << "; board " << (c.has_board_plane ? "the given plane" : "flat at --board-z") << " ("
                << board_check * 1e3 << " mm at the hole), contact within " << c.board_window * 1e3
                << " mm above it; approach " << c.approach * 1e3 << " mm" << std::endl;
      std::cout << "spiral: capture on a " << c.drop * 1e3 << " mm drop within " << c.drop_window << " s or "
                << c.guard_depth * 1e3 << " mm below the contact; hold " << c.hold_force
                << " N, xy and yaw floating, back to the spiral after " << c.stall_s << " s stalled; yaw wiggle "
                << c.wiggle_amp_deg << " deg (measured) at " << c.wiggle_hz << " Hz after " << c.wiggle_after_s
                << " s; friction compensation "
                << c.comp_gain << " /s up to " << c.comp_max * 1e3 << " mm; inserted " << c.insert_depth * 1e3
                << " mm below the board" << (c.lift_at_end ? "; lift at the end" : "") << std::endl;
      std::cout << "spiral (robot only): a stop up to " << c.board_window_high * 1e3 << " mm above the board pressing >= "
                << c.contact_force << " N is the board too (the board then shifted there); the hold's force ramps over "
                << c.hold_ramp << " s; buzz guard "
                << (c.buzz_rms > 0.0 ? "at " + std::to_string(c.buzz_rms) + " rad/s tilt-rate RMS: the press drops to " +
                                           std::to_string(c.buzz_drop) + " x, back over " +
                                           std::to_string(c.buzz_recover) + " s to a cap lowered " +
                                           std::to_string(c.buzz_cap_step) + " x a buzz (at least " +
                                           std::to_string(c.buzz_min_cap) + ")"
                                     : std::string("off"))
                << "; gains "
                << "search k_xy " << o.spiral_search_k_xy << " k_z " << o.spiral_search_k_z << " N/m tilt "
                << o.spiral_search_k_tilt << " Nm/rad zeta " << o.spiral_search_zeta << ", hold k_xy " << o.spiral_hold_k_xy
                << " k_z " << o.spiral_hold_k_z << " N/m tilt " << o.spiral_hold_k_tilt << " Nm/rad zeta "
                << o.spiral_hold_zeta << ", modal damping (double diagonalisation), slew " << o.spiral_gain_ramp
                << " s per full stiffness" << std::endl;
    } else if (lift_mode) {
      if (!(o.lift_m >= -0.05 && o.lift_m <= 0.3 && o.lift_m != 0.0) && !std::isfinite(o.lift_to_z)) {
        fail("lift: --lift-m in [-0.05, 0.3] m, not 0 (negative: down, back to a start height)");
      }
      std::cout << "lift: the tip straight " << (std::isfinite(o.lift_to_z) ? "to z " + std::to_string(o.lift_to_z * 1e3) + " mm, i.e. " : std::string())
                << (o.lift_m > 0.0 ? "up " : "down ") << std::abs(o.lift_m) * 1e3
                << " mm (internal joint position controller, at most "
                << std::max(o.move_speed, o.free_move_speed) * 1e3 << " mm/s), orientation kept" << std::endl;
    } else if (move_mode) {
      if (!o.has_target_q || !o.target_q.allFinite()) {
        fail("move: --target-q <q1..q7> (7 finite joint angles in rad) is needed");
      }
      for (int i = 0; i < 7; ++i) {
        if (o.target_q(i) < arm_angle::kQMin(i) + 0.02 || o.target_q(i) > arm_angle::kQMax(i) - 0.02) {
          fail("move: --target-q joint " + std::to_string(i + 1) + " (" + std::to_string(o.target_q(i)) +
               " rad) is outside the Panda joint limits");
        }
      }
      std::cout << "move: joint move to " << o.target_q.transpose() << " rad"
                << (std::isfinite(o.travel_z) ? ", travel z " + std::to_string(o.travel_z * 1e3) + " mm" : "")
                << (std::isfinite(o.target_z) ? ", target z " + std::to_string(o.target_z * 1e3) + " mm" : "")
                << " (at most " << std::max(o.move_speed, o.free_move_speed) * 1e3 << " mm/s, "
                << std::max(o.posture_joint_speed, o.free_joint_speed) << " rad/s)" << std::endl;
    } else if (peck_mode) {
      // printed with its checks below
    } else if (extract_mode) {
      const Eigen::Matrix3d r = o.grasp_pose.block<3, 3>(0, 0);
      if (!o.has_grasp_pose || !o.grasp_pose.allFinite() || (r.transpose() * r - Eigen::Matrix3d::Identity()).norm() > 1e-4 ||
          r.determinant() < 0.0) {
        fail("extract: --grasp-pose (16 values, row-major, a rotation and a translation) is needed");
      }
      if (-r.col(2).z() < std::cos(10.0 * deg)) {
        fail("extract: --grasp-pose's peg axis is more than 10 deg from vertical");
      }
      if (!std::isfinite(o.tilt.board_z_hint) || !std::isfinite(o.extract_hover_z) || !std::isfinite(o.extract_min_z) ||
          !(o.extract_hover_z > o.extract_min_z) || o.extract_hover_z - o.extract_min_z > 0.06) {
        fail("extract: --board-z, --extract-hover-z and --extract-min-z below it (at most 60 mm apart) are needed");
      }
      if (!(o.grasp_width > 0.0 && o.grasp_width < 0.04) || !(o.open_width > o.grasp_width + 0.002) ||
          o.open_width > 0.08) {
        fail("extract: --grasp-width in (0, 40) mm and --open-width at least 2 mm wider, at most 80 mm");
      }
      if (!(o.grasp_force >= 20.0 && o.grasp_force <= 70.0) || o.grasp_eps_inner < 0.0 ||
          o.grasp_eps_outer < 0.0) {
        fail("extract: --grasp-force in [20, 70] N, epsilons >= 0");
      }
      if (!(o.extract_descent_integral >= 0.0 && o.extract_descent_integral <= 3.0)) {
        fail("--extract-descent-integral in [0, 3] 1/s");
      }
      if ((o.extract_stiffness.array() <= 0.0).any() || o.extract_stiffness(2) < 1000.0 ||
          (o.extract_descent_stiffness.array() <= 0.0).any() || o.extract_descent_stiffness(2) < 1000.0 ||
          (o.extract_pull_stiffness.array() <= 0.0).any() || o.extract_pull_stiffness(2) < 1000.0 ||
          !(o.extract_wiggle_deg >= 0.0 && o.extract_wiggle_deg <= 1.0) ||
          !(o.extract_wiggle_hz > 0.0 && o.extract_wiggle_hz <= 10.0) || !(o.extract_wiggle_lag > 0.0) ||
          !(o.extract_stuck_time > 0.0) ||
          !(o.extract_speed > 0.0 && o.extract_speed <= 0.01) ||
          !(o.extract_pull_speed > 0.0 && o.extract_pull_speed <= 0.02) ||
          !(o.extract_contact_force > 0.0 && o.extract_contact_force <= 20.0) ||
          !(o.extract_press >= 0.0 && o.extract_press <= 10.0) || o.extract_free_travel < 0.0 ||
          !(o.extract_max_held > 0.0) || !(o.extract_pull_max_lag > 0.0) || !(o.extract_clear > 0.0) ||
          !(o.extract_lift >= 0.0 && o.extract_lift <= 0.2) || !(o.extract_max_xy > 0.0) ||
          !(o.extract_max_yaw_deg > 0.0)) {
        fail("extract: positive stiffness (z at least 1000 N/m), descent speed in (0, 10] mm/s, pull speed in (0, 20] "
             "mm/s, contact force in (0, 15] N, press in [0, 10] N, lift in [0, 200] mm, positive limits");
      }
      std::cout << "extract: joint moves over the peg at ("
                << o.grasp_pose(0, 3) * 1e3 << ", " << o.grasp_pose(1, 3) * 1e3 << ") mm and down to tip z "
                << o.extract_hover_z * 1e3 << " mm; fingers to " << o.open_width * 1e3 << " mm there; impedance ("
                << o.extract_descent_stiffness.transpose() << ", from the grasp " << o.extract_stiffness.transpose()
                << " + the held model error) down at " << o.extract_speed * 1e3 << " mm/s until the roof touches the peg top ("
                << o.extract_max_held * 1e3 << " mm held back while stalled, or a " << o.extract_contact_force << " N upward force; not below "
                << o.extract_min_z * 1e3 << " mm), press " << o.extract_press << " N, grasp " << o.grasp_width * 1e3
                << " mm (-" << o.grasp_eps_inner * 1e3 << " / +" << o.grasp_eps_outer * 1e3 << ") at "
                << o.grasp_force << " N, pull (" << o.extract_pull_stiffness.transpose() << ") along the seated peg axis at "
                << o.extract_pull_speed * 1e3 << " mm/s, wiggle " << o.extract_wiggle_deg << " deg at "
                << o.extract_wiggle_hz << " Hz past " << o.extract_wiggle_lag * 1e3 << " mm lag, to "
                << o.extract_clear * 1e3 << " mm above board z " << o.tilt.board_z_hint * 1e3 << " mm, lift "
                << o.extract_lift * 1e3 << " mm" << std::endl;
    } else if (centre_mode) {
      if (!std::isfinite(o.tilt.board_z_hint) || o.centre_dirs_deg.size() < 3 || !(o.centre_reach > 0.0) ||
          o.centre_reach > 0.006 || o.centre_free_travel >= o.centre_reach) {
        fail("centre: --board-z, at least 3 --centre-dirs-deg, --centre-reach in (0.2, 6] mm");
      }
      std::cout << "centre: " << o.centre_dirs_deg.size() << " touches, each at most " << o.centre_reach * 1e3
                << " mm at " << o.centre_speed * 1e3 << " mm/s until " << o.centre_contact_force << " N fast change or "
                << o.centre_max_error * 1e3 << " mm held back, then back; the tip at least " << o.centre_min_depth * 1e3
                << " mm below board z " << o.tilt.board_z_hint * 1e3 << " mm; internal joint position controller, "
                << "orientation kept" << std::endl;
    }
    if (peck_mode) {
      if (!std::isfinite(o.tilt.board_z_hint) || !o.tilt.has_hole_xy) {
        fail("peck needs --board-z and --hole-xy");
      }
      if (!(o.peck_spacing >= 0.0005 && o.peck_spacing <= 0.005 && o.peck_radius >= 0.0 && o.peck_radius <= 0.012 &&
            o.peck_hover >= 0.003 && o.peck_hover <= 0.02 && o.peck_speed > 0.0 && o.peck_speed <= 0.006 &&
            o.peck_contact_force > 0.0 && o.peck_free_travel >= 0.0 && o.peck_free_travel < o.peck_hover &&
            o.peck_in_depth > 0.0 && o.peck_in_depth < o.tilt.insert_depth && o.peck_max_error > 0.0 &&
            (o.peck_max_points > 0 || (o.peck_max_points == 0 && !o.peck_touch_xy.empty())))) {
        // 0 points with --peck-touch: the board touches only (pipeline insert, tight holes: no plunge, 2026-11-26)
        fail("peck: spacing in [0.5, 5] mm, radius at most 12 mm, hover in [3, 20] mm, speed in (0, 6] mm/s, positive "
             "contact force, free travel below the hover, in-depth below --insert-depth, positive max error and points "
             "(0 only with --peck-touch)");
      }
      std::cout << "peck: points " << o.peck_spacing * 1e3 << " mm apart within " << o.peck_radius * 1e3
                << " mm of (" << o.tilt.hole_xy.x() * 1e3 << ", " << o.tilt.hole_xy.y() * 1e3 << ") mm, nearest first, at most "
                << o.peck_max_points << "; " << o.peck_hover * 1e3 << " mm above board z " << o.tilt.board_z_hint * 1e3
                << " mm, down at " << o.peck_speed * 1e3 << " mm/s until contact (" << o.peck_contact_force
                << " N fast change after " << o.peck_free_travel * 1e3 << " mm, or the tip " << o.peck_max_error * 1e3
                << " mm held back) or " << o.tilt.insert_depth * 1e3 << " mm below the board (inserted); "
                << o.peck_touch_xy.size() << " board touch point(s); internal joint position controller, peg upright"
                << std::endl;
    }
    if (o.link6_load_mass < 0.0 || o.link6_load_mass > 3.0) {
      fail("--link6-load-mass must be in [0, 3] kg");
    }
    if (!o.joint_offsets.allFinite() || o.joint_offsets.cwiseAbs().maxCoeff() > 0.05) {
      fail("--joint-offsets must be finite and within +-0.05 rad (~2.9 deg) per joint");
    }
    if (o.joint_offsets.norm() > 0.0) {
      std::cout << "calibrated joint offsets (mrad): " << (o.joint_offsets.transpose() * 1e3) << std::endl;
    }
    if (o.link6_load_mass > 0.0) {
      std::cout << "link6 payload: " << o.link6_load_mass << " kg at (" << o.link6_load_com[0] << ", "
                << o.link6_load_com[1] << ", " << o.link6_load_com[2] << ") m (transformed into flange at q7)"
                << std::endl;
    }
    if (o.dry_run) {
      std::cout << "dry run: options ok, not connecting" << std::endl;
      return 0;
    }
    // Allocated and written once now: no page faults in the 1 kHz loop (on the robot, 2026-11-02, a run
    // was aborted by communication_constraints_violation after 63 s).
    log.assign(static_cast<size_t>((t_end + 120.0) * 1000.0), Sample{});

    // Null-space joint impedance; the stiffness scaled by nullspace_scale
    // (damping kept): on the robot (2026-11-02) the full gains pulled the tip back towards the start
    // pose (friction lag 3.2 mm moving away vs 0.7 mm moving back; a 66 mm lift stalled 22 mm short).
    const Vector7d full_joint_gain = (Vector7d() << 75.0, 75.0, 50.0, 50.0, 40.0, 25.0, 25.0).finished();
    const Vector7d joint_gain = o.nullspace_scale * full_joint_gain;
    const Vector7d joint_damping = (1.5 * 2.0 * full_joint_gain.array().sqrt()).matrix();

    if (o.min_grasp_width > 0.0 && (peck_mode || tilt_mode || spiral_mode)) {
      franka::Gripper g_chk(argv[1]);
      const double w = g_chk.readOnce().width;
      if (w < o.min_grasp_width) {
        fail("peg dropped: gripper width " + std::to_string(w * 1e3) + " mm is below --min-grasp-width " +
             std::to_string(o.min_grasp_width * 1e3) + " mm");
      }
    }
    stage = "connect";
    franka::Robot robot(argv[1]);
    robot.automaticErrorRecovery();  // a previous run's reflex (the run that caused it printed why)
    const double c = o.collision_force;
    robot.setCollisionBehavior({{c, c, c, c, c, c, c}}, {{c, c, c, c, c, c, c}},
                               {{c, c, c, c, c, c}}, {{c, c, c, c, c, c}});
    const franka::RobotState initial = robot.readOnce();
    {
      double total_mass = o.load_mass;
      Eigen::Vector3d weighted_com = o.load_mass * Eigen::Vector3d(o.load_com[0], o.load_com[1], o.load_com[2]);
      if (o.link6_load_mass > 0.0) {
        const Eigen::Vector3d p6(o.link6_load_com[0], o.link6_load_com[1], o.link6_load_com[2]);
        const Eigen::Vector3d p_flange = arm_angle::link6ToFlange(initial.q[6]).inverse() * p6;
        total_mass += o.link6_load_mass;
        weighted_com += o.link6_load_mass * p_flange;
        std::cout << "link6 load -> flange CoM " << p_flange.transpose() << " m at q7 " << initial.q[6] / deg
                  << " deg" << std::endl;
      }
      if (total_mass > 0.0) {
        const Eigen::Vector3d com = weighted_com / total_mass;
        std::cout << "setLoad: " << total_mass << " kg, flange CoM " << com.transpose() << " m" << std::endl;
        robot.setLoad(total_mass, {{com.x(), com.y(), com.z()}}, {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}});
      }
    }
    const Eigen::Affine3d f_t_ne(Eigen::Matrix4d::Map(initial.F_T_NE.data()));
    std::cout << "F_T_NE (Desk end effector):\n" << f_t_ne.matrix() << std::endl;
    const Eigen::Affine3d ne_t_ee = f_t_ne.inverse() * flangeToTip(o);
    std::cout << "NE_T_EE:\n" << ne_t_ee.matrix() << std::endl;
    robot.setEE(toArray(ne_t_ee));
    franka::Model model = robot.loadModel();

    // Posture & calibrated kinematics: arm_angle.h's nominal FK must match libfranka's O_T_EE; when --joint-offsets
    // are given, every tip pose, Jacobian, arm angle, and position path uses q_true = q_meas + joint_offsets.
    franka::RobotState before = robot.readOnce();
    const Eigen::Affine3d f_t_ee(Eigen::Matrix4d::Map(before.F_T_EE.data()));
    Vector7d q_before = Eigen::Map<const Vector7d>(before.q.data());
    const Eigen::Affine3d tip_before_nom(Eigen::Matrix4d::Map(before.O_T_EE.data()));
    {
      const Eigen::Matrix<double, 6, 1> e = arm_angle::poseError(tip_before_nom, arm_angle::tcp(q_before, f_t_ee));
      if (e.head<3>().norm() > 1e-5 || e.tail<3>().norm() > 1e-5) {
        fail("arm_angle.h's FK differs from O_T_EE by " + std::to_string(e.head<3>().norm() * 1e3) + " mm, " +
             std::to_string(e.tail<3>().norm()) + " rad");
      }
    }
    const bool has_dq = o.joint_offsets.norm() > 0.0;
    auto tcpOf = [&](const Vector7d& q_meas) -> Eigen::Affine3d {
      return arm_angle::tcp(q_meas + o.joint_offsets, f_t_ee);
    };
    auto tcpState = [&](const franka::RobotState& st) -> Eigen::Affine3d {
      if (!has_dq) {
        return Eigen::Affine3d(Eigen::Matrix4d::Map(st.O_T_EE.data()));
      }
      return tcpOf(Eigen::Map<const Vector7d>(st.q.data()));
    };
    auto jacState = [&](const franka::RobotState& st) -> arm_angle::Matrix67d {
      if (!has_dq) {
        const std::array<double, 42> jz = model.zeroJacobian(franka::Frame::kEndEffector, st);
        return Eigen::Map<const Eigen::Matrix<double, 6, 7>>(jz.data());
      }
      return arm_angle::jacobian(Eigen::Map<const Vector7d>(st.q.data()) + o.joint_offsets, f_t_ee);
    };
    auto psiOf = [&](const Vector7d& q_meas) -> double { return arm_angle::psi(q_meas + o.joint_offsets); };
    // The external wrench from the link-side joint torque sensors: pinv(J^T) (tau_J - gravity), the tip's force on the
    // world (O_F_ext_hat_K's sign).
    auto ownWrench = [&](const franka::RobotState& st) -> Vector6d {
      const std::array<double, 7> g = model.gravity(st);
      const arm_angle::Matrix67d j = jacState(st);
      const Vector7d tau = Eigen::Map<const Vector7d>(st.tau_J.data()) - Eigen::Map<const Vector7d>(g.data());
      const Eigen::Matrix<double, 6, 6> jjt = j * j.transpose();
      return jjt.ldlt().solve(j * tau);
    };

    Eigen::Affine3d tip_before = tcpState(before);
    if (has_dq) {
      const Eigen::Matrix<double, 6, 1> shift = arm_angle::poseError(tip_before, tip_before_nom);
      std::cout << "calibrated tip shift (cal - nom) at start: " << (shift.head<3>().transpose() * 1e3) << " mm, "
                << shift.tail<3>().norm() / deg << " deg" << std::endl;
    }
    double psi_before = psiOf(q_before);
    const double psi_target = hold_psi ? o.arm_angle_deg * deg : std::nan("");
    std::cout << "arm angle: " << psi_before / deg << " deg" << std::endl;

    // Joint position moves (libfranka's internal controller) along planned paths: the posture move and
    // the free-air moves. Each leg from rest to rest, minimum-jerk quintic profile (zero velocity and
    // acceleration at both ends): peak joint-space arc speed posture_joint_speed, tip at most move_speed.
    double move_time = 0.0;
    double min_leg_s = 2.0;  // peck: shorter (its moves are a few mm)
    auto legDuration = [&](const arm_angle::Path& leg, bool free_air = false) {
      double arc = 0.0;
      for (size_t i = 1; i < leg.q.size(); ++i) {
        arc += (leg.q[i] - leg.q[i - 1]).norm();
      }
      const double tip = (tcpOf(leg.q.back()).translation() - tcpOf(leg.q.front()).translation()).norm();
      const double tip_speed = free_air ? std::max(o.move_speed, o.free_move_speed) : o.move_speed;
      const double joint_speed = free_air ? std::max(o.posture_joint_speed, o.free_joint_speed) : o.posture_joint_speed;
      const double min_s = free_air ? std::min(min_leg_s, 0.5) : min_leg_s;
      return std::max({min_s, 1.875 * arc / joint_speed, 1.875 * tip / tip_speed});
    };
    auto followLegs = [&](const std::vector<arm_angle::Path>& legs, int phase0, const std::vector<std::string>& names,
                          bool free_air = false) {
      const Eigen::Vector3d force_start = ownWrench(robot.readOnce()).head<3>();
      for (size_t k = 0; k < legs.size(); ++k) {
        const arm_angle::Path& leg = legs[k];
        const double duration = legDuration(leg, free_air);
        std::vector<double> arc{0.0};
        for (size_t i = 1; i < leg.q.size(); ++i) {
          arc.push_back(arc.back() + (leg.q[i] - leg.q[i - 1]).norm());
        }
        double t = 0.0;
        size_t segment = 0;
        Vector7d offset = Vector7d::Zero();  // the commanded start minus the leg's (faded out along the leg)
        Vector7d q_command = leg.q.front();  // the previous cycle's command
        double max_force_change = 0.0, max_error = 0.0;
        // The tip's offset from the command when the leg starts: the internal controller's steady error (robot
        // 2026-11-21, triangle_c1mm: 1.0 mm sideways in free air); the check is on its change.
        Eigen::Vector3d error_start = Eigen::Vector3d::Constant(std::nan(""));
        robot.control([&](const franka::RobotState& state, franka::Duration period) -> franka::JointPositions {
          if (t == 0.0) {
            offset = Eigen::Map<const Vector7d>(state.q_d.data()) - leg.q.front();
          }
          t += period.toSec();
          move_time += period.toSec();
          const Vector6d own = ownWrench(state);
          const Eigen::Vector3d force = own.head<3>();
          const Eigen::Vector3d tip_now = tcpState(state).translation();
          result_end = tip_now;  // --result: where a failed joint move left the tip
          const Eigen::Vector3d error_vec = tip_now - tcpOf(q_command).translation();
          if (!error_start.allFinite()) {
            error_start = error_vec;
          }
          const double error = (error_vec - error_start).norm();
          max_force_change = std::max(max_force_change, (force - force_start).norm());
          max_error = std::max(max_error, error);
          const double max_err = free_air ? std::max(o.posture_max_error, 0.0025) : o.posture_max_error;
          if (error > max_err) {
            fail("joint move (" + names[k] + "): the reported tip " + std::to_string(error * 1e3) +
                 " mm off the commanded one, above posture_max_error (held back: the peg touched something?)");
          }
          if ((force - force_start).norm() > o.posture_max_force_change) {
            fail("joint move (" + names[k] + "): the external force changed by " +
                 std::to_string((force - force_start).norm()) + " N, above --posture-max-force-change");
          }
          const double u = std::min(1.0, t / duration);
          const double s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
          const double at = arc.back() * s;
          while (segment + 2 < arc.size() && arc[segment + 1] < at) {
            ++segment;
          }
          const double span = arc[segment + 1] - arc[segment];
          const double f = span > 0.0 ? std::clamp((at - arc[segment]) / span, 0.0, 1.0) : 1.0;
          const Vector7d q = leg.q[segment] + f * (leg.q[segment + 1] - leg.q[segment]) + (1.0 - s) * offset;
          q_command = q;
          if (log_count < log.size()) {
            Sample sample{};
            sample.time = move_time;
            sample.unix_time = unixNow();
            sample.phase = phase0 + static_cast<int>(k);
            sample.q = state.q;
            sample.dq = state.dq;
            sample.tau_J = state.tau_J;
            Eigen::Map<Eigen::Vector3d>(sample.p.data()) = tip_now;
            Eigen::Map<Eigen::Vector3d>(sample.p_d.data()) = tcpOf(q).translation();
            Eigen::Map<Vector6d>(sample.f_ext.data()) = own;
            sample.psi = psiOf(Eigen::Map<const Vector7d>(state.q.data()));
            sample.psi_d = psi_target;
            log[log_count++] = sample;
          }
          std::array<double, 7> command{};
          Eigen::Map<Vector7d>(command.data()) = q;
          if (t >= duration) {
            return franka::MotionFinished(franka::JointPositions(command));
          }
          return franka::JointPositions(command);
        });
        std::cout << "joint move (" << names[k] << ", " << duration << " s): tip off the command at most "
                  << max_error * 1e3 << " mm, external force change at most " << max_force_change << " N" << std::endl;
      }
    };

    result_start = result_end = tip_before.translation();
    auto runApproachMove = [&]() {
      const Eigen::Matrix3d keep = Eigen::Matrix3d::Constant(std::nan(""));
      Vector7d q_goal = o.target_q;
      if (std::isfinite(o.target_z)) {
        const double dz_goal = o.target_z - tcpOf(q_goal).translation().z();
        if (std::abs(dz_goal) > 0.0005) {
          q_goal = arm_angle::line(q_goal, f_t_ee, Eigen::Vector3d(0.0, 0.0, dz_goal), keep, 0.05, 0.0005,
                                   o.joint_offsets).q.back();
        }
      }
      const Eigen::Vector3d goal_tip = tcpOf(q_goal).translation();
      std::vector<arm_angle::Path> mlegs;
      std::vector<std::string> mnames;
      Vector7d q_cur = q_before;
      if (std::isfinite(o.travel_z) && tip_before.translation().z() < o.travel_z - 0.002) {
        const double dz_up = o.travel_z - tip_before.translation().z();
        mlegs.push_back(arm_angle::line(q_cur, f_t_ee, Eigen::Vector3d(0.0, 0.0, dz_up), keep, 0.05, 0.0005,
                                        o.joint_offsets));
        mnames.push_back("lift to travel");
        q_cur = mlegs.back().q.back();
      }
      arm_angle::Path descend_leg;
      Vector7d q_transit_end = q_goal;
      bool has_descend = false;
      if (std::isfinite(o.travel_z) && goal_tip.z() < o.travel_z - 0.002) {
        arm_angle::Path up_from_goal =
            arm_angle::line(q_goal, f_t_ee, Eigen::Vector3d(0.0, 0.0, o.travel_z - goal_tip.z()), keep, 0.05, 0.0005,
                            o.joint_offsets);
        q_transit_end = up_from_goal.q.back();
        std::reverse(up_from_goal.q.begin(), up_from_goal.q.end());
        descend_leg = std::move(up_from_goal);
        has_descend = true;
      }
      if ((q_transit_end - q_cur).norm() > 1e-4) {
        arm_angle::Path transit;
        const int steps = 64;
        const double min_z = std::min(tcpOf(q_cur).translation().z(), tcpOf(q_transit_end).translation().z()) - 0.015;
        for (int i = 0; i <= steps; ++i) {
          const double alpha = static_cast<double>(i) / static_cast<double>(steps);
          const Vector7d q_i = q_cur + alpha * (q_transit_end - q_cur);
          const double z_i = tcpOf(q_i).translation().z();
          if (z_i < min_z) {
            fail("approach move: transit arc dips to z " + std::to_string(z_i * 1e3) + " mm (below " +
                 std::to_string(min_z * 1e3) + " mm)");
          }
          transit.q.push_back(q_i);
        }
        mlegs.push_back(std::move(transit));
        mnames.push_back("transit");
        q_cur = q_transit_end;
      }
      if (has_descend) {
        mlegs.push_back(std::move(descend_leg));
        mnames.push_back("descend to target");
      }
      double total_s = 0.0;
      for (const auto& leg : mlegs) {
        total_s += legDuration(leg, true);
      }
      std::cout << "approach move: " << mlegs.size() << " leg(s) to tip " << goal_tip.transpose() * 1e3 << " mm ("
                << total_s << " s)" << std::endl;
      stage = "approach";
      if (!mlegs.empty()) {
        followLegs(mlegs, 95, mnames, true);
      }
      before = robot.readOnce();
      q_before = Eigen::Map<const Vector7d>(before.q.data());
      tip_before = tcpState(before);
      psi_before = psiOf(q_before);
      result_start = result_end = tip_before.translation();
      std::cout << "approach move: arrived at tip " << tip_before.translation().transpose() * 1e3
                << " mm (off target " << (tip_before.translation() - goal_tip).norm() * 1e3 << " mm)" << std::endl;
    };
    auto doReleaseAndLift = [&](std::ostringstream& extra_out) {
      const franka::RobotState rel_state = robot.readOnce();
      const Vector7d q_rel = Eigen::Map<const Vector7d>(rel_state.q.data());
      const Eigen::Affine3d tip_rel = tcpState(rel_state);
      stage = "release";
      {
        franka::Gripper g_rel(argv[1]);
        if (!g_rel.move(o.release_width, 0.1)) {
          fail("release: the fingers did not open to --release-width");
        }
      }
      double dz = std::isfinite(o.release_lift_to_z)
                      ? o.release_lift_to_z - tip_rel.translation().z()
                      : (std::isfinite(o.release_lift_m) ? o.release_lift_m : 0.06);
      if (dz < -0.05 || dz > 0.3) {
        fail("release lift: " + std::to_string(dz * 1e3) + " mm, outside [-50, 300] mm");
      }
      const Eigen::Matrix3d keep = Eigen::Matrix3d::Constant(std::nan(""));
      arm_angle::Path up;
      for (int k = 0;; ++k) {
        try {
          up = arm_angle::line(q_rel, f_t_ee, Eigen::Vector3d(0.0, 0.0, dz), keep, k == 0 ? 0.15 : 0.05, 0.0002,
                               o.joint_offsets);
          break;
        } catch (const std::exception& ex) {
          if (k == 0) {
            continue;
          }
          if (dz <= 0.02) {
            throw;
          }
          dz = std::max(0.02, 0.8 * dz);
          std::cout << "release lift: " << ex.what() << "; trying " << dz * 1e3 << " mm" << std::endl;
        }
      }
      std::cout << "release: opened to " << o.release_width * 1e3 << " mm, lifting " << dz * 1e3 << " mm ("
                << legDuration(up, true) << " s)" << std::endl;
      stage = "lift";
      followLegs({up}, 96, {"release lift"}, true);
      const Eigen::Matrix4d m = tip_rel.matrix();
      extra_out << ",\n  \"released\": true,\n  \"release_start_pose\": [";
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          extra_out << (r || c ? ", " : "") << m(r, c);
        }
      }
      extra_out << "],\n  \"release_start_q\": " << jsonVector(q_rel) << ",\n  \"release_lift_m\": " << dz;
    };
    const bool want_merged_release = std::isfinite(o.release_width) &&
                                     (std::isfinite(o.release_lift_to_z) || std::isfinite(o.release_lift_m));
    if (!move_mode && o.has_target_q && (extract_mode || peck_mode || tilt_mode || spiral_mode)) {
      runApproachMove();
    }
    stage = "posture";
    if (lift_mode) {  // pipeline insert: out of the hole after the release, up with the peg, back to a start height
      if (std::isfinite(o.release_width)) {
        stage = "release";
        franka::Gripper g_rel(argv[1]);
        if (!g_rel.move(o.release_width, 0.1)) {
          fail("lift: the fingers did not open to --release-width");
        }
        std::cout << "lift: opened fingers to " << o.release_width * 1e3 << " mm" << std::endl;
        stage = "posture";
      }
      double dz = std::isfinite(o.lift_to_z) ? o.lift_to_z - tip_before.translation().z() : o.lift_m;
      if (dz < -0.05 || dz > 0.3) {
        fail("lift: " + std::to_string(dz * 1e3) + " mm, outside [-50, 300] mm");
      }
      Eigen::Vector2d dxy = Eigen::Vector2d::Zero();
      if (std::isfinite(o.lift_to_x) && std::isfinite(o.lift_to_y)) {
        dxy = Eigen::Vector2d(o.lift_to_x, o.lift_to_y) - tip_before.translation().head<2>();
        if (dxy.norm() > o.lift_max_xy) {
          fail("lift: --to-xy is " + std::to_string(dxy.norm() * 1e3) + " mm from the tip, above " +
               std::to_string(o.lift_max_xy * 1e3) + " mm");
        }
        std::cout << "lift: the tip also " << dxy.transpose() * 1e3 << " mm sideways (--to-xy)" << std::endl;
      }
      Eigen::Matrix3d rotation = Eigen::Matrix3d::Constant(std::nan(""));
      if (o.lift_upright) {
        const Eigen::Matrix3d r = tip_before.linear();
        rotation = Eigen::Quaterniond::FromTwoVectors(r.col(2), -Eigen::Vector3d::UnitZ()).toRotationMatrix() * r;
      }
      // Near a joint limit (robot 2026-11-21: the rectangle's joint 7 at -2.49 rad): a smaller margin, then a shorter
      // lift up (at least 20 mm) rather than none.
      arm_angle::Path up;
      for (int k = 0;; ++k) {
        try {
          up = arm_angle::line(q_before, f_t_ee, Eigen::Vector3d(dxy.x(), dxy.y(), dz), rotation, k == 0 ? 0.15 : 0.05, 0.0002,
                               o.joint_offsets);
          break;
        } catch (const std::exception& ex) {
          if (k == 0) {
            continue;
          }
          if (dz <= 0.02) {
            throw;
          }
          dz = std::max(0.02, 0.8 * dz);
          std::cout << "lift: " << ex.what() << "; trying " << dz * 1e3 << " mm" << std::endl;
        }
      }
      std::cout << "lift: " << dz * 1e3 << " mm" << (o.lift_upright ? ", peg turned upright" : "") << std::endl;
      std::cout << "lift: " << legDuration(up, true) << " s. " << (o.yes ? "Starting (--yes)." : "Press Enter to start.")
                << std::endl;
      if (!o.yes) {
        std::cin.ignore();
      }
      stage = "run";
      followLegs({up}, 96, {"lift"}, true);
      const Eigen::Affine3d end = tcpState(robot.readOnce());
      std::cout << "lift: tip now " << (end.translation() - tip_before.translation()).transpose() * 1e3
                << " mm from the start" << std::endl;
      result_end = end.translation();
      {  // --result: where the lift started (pipeline insert: the tip pose when the hand opened, for extract)
        std::ostringstream extra;
        extra.precision(10);
        const Eigen::Matrix4d m = tip_before.matrix();
        extra << ",\n  \"method\": \"lift\",\n  \"start_pose\": [";
        for (int r = 0; r < 4; ++r) {
          for (int c = 0; c < 4; ++c) {
            extra << (r || c ? ", " : "") << m(r, c);
          }
        }
        extra << "],\n  \"start_q\": " << jsonVector(q_before) << ",\n  \"lift_m\": " << dz;
        g_result_extra = extra.str();
      }
      stage = "done";
      writeLog(log_path, log, log_count);
      writeResult(result_path, nullptr, stage, "", result_start, result_end);
      return 0;
    }
    if (move_mode) {  // zero-handover travel between holes: up to travel_z, joint transit, straight down to target_z
      const Eigen::Matrix3d keep = Eigen::Matrix3d::Constant(std::nan(""));
      Vector7d q_goal = o.target_q;
      if (std::isfinite(o.target_z)) {
        const double dz_goal = o.target_z - tcpOf(q_goal).translation().z();
        if (std::abs(dz_goal) > 0.0005) {
          q_goal = arm_angle::line(q_goal, f_t_ee, Eigen::Vector3d(0.0, 0.0, dz_goal), keep, 0.05, 0.0005,
                                   o.joint_offsets).q.back();
        }
      }
      const Eigen::Vector3d goal_tip = tcpOf(q_goal).translation();
      std::vector<arm_angle::Path> legs;
      std::vector<std::string> names;
      Vector7d q_cur = q_before;
      if (std::isfinite(o.travel_z) && tip_before.translation().z() < o.travel_z - 0.002) {
        const double dz_up = o.travel_z - tip_before.translation().z();
        legs.push_back(arm_angle::line(q_cur, f_t_ee, Eigen::Vector3d(0.0, 0.0, dz_up), keep, 0.05, 0.0005,
                                       o.joint_offsets));
        names.push_back("lift to travel");
        q_cur = legs.back().q.back();
      }
      arm_angle::Path descend_leg;
      Vector7d q_transit_end = q_goal;
      bool has_descend = false;
      if (std::isfinite(o.travel_z) && goal_tip.z() < o.travel_z - 0.002) {
        arm_angle::Path up_from_goal =
            arm_angle::line(q_goal, f_t_ee, Eigen::Vector3d(0.0, 0.0, o.travel_z - goal_tip.z()), keep, 0.05, 0.0005,
                            o.joint_offsets);
        q_transit_end = up_from_goal.q.back();
        std::reverse(up_from_goal.q.begin(), up_from_goal.q.end());
        descend_leg = std::move(up_from_goal);
        has_descend = true;
      }
      if ((q_transit_end - q_cur).norm() > 1e-4) {
        arm_angle::Path transit;
        const int steps = 64;
        const double min_z = std::min(tcpOf(q_cur).translation().z(), tcpOf(q_transit_end).translation().z()) - 0.015;
        for (int i = 0; i <= steps; ++i) {
          const double alpha = static_cast<double>(i) / static_cast<double>(steps);
          const Vector7d q_i = q_cur + alpha * (q_transit_end - q_cur);
          const double z_i = tcpOf(q_i).translation().z();
          if (z_i < min_z) {
            fail("move: transit arc dips to z " + std::to_string(z_i * 1e3) + " mm (below " +
                 std::to_string(min_z * 1e3) + " mm)");
          }
          transit.q.push_back(q_i);
        }
        legs.push_back(std::move(transit));
        names.push_back("transit");
        q_cur = q_transit_end;
      }
      if (has_descend) {
        legs.push_back(std::move(descend_leg));
        names.push_back("descend to target");
      }
      double total_s = 0.0;
      for (const auto& leg : legs) {
        total_s += legDuration(leg, true);
      }
      std::cout << "move: " << legs.size() << " leg(s) to tip " << goal_tip.transpose() * 1e3 << " mm ("
                << total_s << " s). " << (o.yes ? "Starting (--yes)." : "Press Enter to start.") << std::endl;
      if (!o.yes) {
        std::cin.ignore();
      }
      stage = "run";
      if (!legs.empty()) {
        followLegs(legs, 95, names, true);
      }
      const franka::RobotState end_state = robot.readOnce();
      const Vector7d q_end = Eigen::Map<const Vector7d>(end_state.q.data());
      const Eigen::Affine3d end = tcpState(end_state);
      result_end = end.translation();
      std::cout << "move: arrived at tip " << end.translation().transpose() * 1e3 << " mm (off target "
                << (end.translation() - goal_tip).norm() * 1e3 << " mm)" << std::endl;
      {
        std::ostringstream extra;
        extra.precision(10);
        extra << ",\n  \"method\": \"move\",\n  \"start_q\": " << jsonVector(q_before)
              << ",\n  \"end_q\": " << jsonVector(q_end) << ",\n  \"target_q\": " << jsonVector(q_goal);
        g_result_extra = extra.str();
      }
      stage = "done";
      writeLog(log_path, log, log_count);
      writeResult(result_path, nullptr, stage, "", result_start, result_end);
      return 0;
    }
    if (extract_mode) {
      // Pull a peg out of a hole (pipeline extract). Joint moves over the peg, then one torque-controlled run: the
      // compliant descent onto the peg top, the press, the grasp (a thread runs the blocking franka::Gripper::grasp
      // while the impedance holds), the pull.
      const Eigen::Matrix3d grasp_r = o.grasp_pose.block<3, 3>(0, 0);
      const Eigen::Vector2d grasp_xy = o.grasp_pose.block<2, 1>(0, 3);
      const Eigen::Vector3d start = tip_before.translation();
      if ((start.head<2>() - grasp_xy).norm() > o.extract_max_start_xy) {
        fail("extract: the tip starts " + std::to_string((start.head<2>() - grasp_xy).norm() * 1e3) +
             " mm from the peg, more than extract_max_start_xy: approach it first");
      }
      if (start.z() < o.extract_hover_z - 0.001) {
        fail("extract: the tip starts below --extract-hover-z: approach from above");
      }
      const double turn = Eigen::AngleAxisd(grasp_r * tip_before.linear().transpose()).angle();
      if (turn > 30.0 * deg) {
        fail("extract: the hand would turn " + std::to_string(turn / deg) + " deg over the peg (at most 30)");
      }
      std::vector<arm_angle::Path> legs;
      legs.push_back(arm_angle::line(q_before, f_t_ee, Eigen::Vector3d(grasp_xy.x() - start.x(), grasp_xy.y() - start.y(), 0.0),
                                     grasp_r, 0.1, 0.0002, o.joint_offsets));
      if (start.z() - o.extract_hover_z > 0.0005) {
        legs.push_back(arm_angle::line(legs[0].q.back(), f_t_ee, Eigen::Vector3d(0.0, 0.0, o.extract_hover_z - start.z()),
                                       Eigen::Matrix3d::Constant(std::nan("")), 0.1, 0.0002, o.joint_offsets));
      }
      franka::Gripper gripper(argv[1]);
      {
        const franka::GripperState g = gripper.readOnce();
        if (g.max_width < o.open_width) {
          fail("extract: the hand opens to " + std::to_string(g.max_width * 1e3) + " mm at most (home it: gripper home)");
        }
        std::cout << "extract: hand at " << g.width * 1e3 << " mm" << (g.is_grasped ? " (grasped!)" : "")
                  << "; to " << o.open_width * 1e3 << " mm once at the hover" << std::endl;
      }
      std::cout << "extract: over the peg (" << (start.head<2>() - grasp_xy).norm() * 1e3 << " mm across, turn "
                << turn / deg << " deg), down " << (start.z() - o.extract_hover_z) * 1e3 << " mm. "
                << (o.yes ? "Starting (--yes)." : "Press Enter to start.") << std::endl;
      if (!o.yes) {
        std::cin.ignore();
      }
      stage = "approach";
      followLegs(legs, 97, {"over the peg", "down to the hover"}, true);
      // The fingers to the descent width only here, at the hover (the roof must overlap the peg top).
      stage = "open";
      if (!gripper.move(o.open_width, 0.05)) {
        fail("extract: the fingers did not move to --open-width");
      }

      // The impedance run. Phases (logged): 1 descend, 2 press, 3 grasp, 4 settle, 5 pull.
      enum { kDescend = 1, kPress = 2, kGrasp = 3, kSettle = 4, kPull = 5 };
      stage = "descend";
      const franka::RobotState s0 = robot.readOnce();
      const Eigen::Affine3d pose0 = tcpState(s0);
      const Vector7d q0 = Eigen::Map<const Vector7d>(s0.q.data());
      const Vector6d k_soft = o.extract_stiffness;
      const Vector6d k_stiff = o.extract_descent_stiffness;
      Vector6d k = k_stiff;
      Vector6d hold_ff = Vector6d::Zero();   // the stiff spring's mean wrench during the press (x y, tilt, yaw)
      Vector6d spring_sum = Vector6d::Zero();
      Eigen::Vector2d descent_ff = Eigen::Vector2d::Zero();  // x / y (Options::extract_descent_integral)
      int spring_n = 0;
      Vector6d spring = Vector6d::Zero();    // the previous cycle's stiffness wrench
      int phase = kDescend;
      double t = 0.0, phase_t = 0.0;
      Eigen::Vector3d p_d(grasp_xy.x(), grasp_xy.y(), pose0.translation().z());
      Eigen::Matrix3d r_d = grasp_r;
      double z_d = p_d.z();
      double f_mean = 0.0, f_fast = 0.0, lag_mean = 0.0, vz_ema = 0.0, contact_z = std::nan(""), peak_lag = 0.0, max_xy = 0.0, max_yaw = 0.0;
      bool desc_init = false;
      bool checking = false;
      Eigen::Affine3d seated = pose0;  // the tip pose with the peg seated in the fingers
      Eigen::Vector3d pull_origin = pose0.translation();  // lateral target relaxes gently along bore walls during pull
      Eigen::Vector3d up = Eigen::Vector3d::UnitZ();  // the pull direction: the seated peg axis, out of the hole
      double pull_s = 0.0, pull_max_z = std::nan(""), stall_t = 0.0, wiggle_t = 0.0, max_pull_off = 0.0;
      bool stalled = false, wiggling = false;
      int stalls = 0;
      std::atomic<bool> grasp_done{false};
      std::atomic<bool> grasp_ok{false};
      // m: the hand's width right after the grasp (the pipeline compares it with the width after the pull: a peg
      // that slipped in the fingers changes it). NaN until the grasp returned.
      std::atomic<double> grasp_width_seated{std::numeric_limits<double>::quiet_NaN()};
      std::thread grasp_thread;
      // A failure in the run must not leave the grasp thread joinable (std::terminate): wait for the grasp to end (it
      // stops where the fingers stop, within a few seconds; no stop() from here, it shares the gripper's connection).
      struct Joiner {
        std::thread& th;
        ~Joiner() {
          if (th.joinable()) {
            th.join();
          }
        }
      } joiner{grasp_thread};
      auto enter = [&](int next) {
        phase = next;
        phase_t = 0.0;
        std::cout << "extract: phase " << next << " at " << t << " s" << std::endl;
      };
      auto callback = [&](const franka::RobotState& state, franka::Duration period) -> franka::Torques {
        const double dt = period.toSec();
        t += dt;
        phase_t += dt;
        move_time += dt;
        const std::array<double, 7> coriolis_array = model.coriolis(state);
        const std::array<double, 49> mass_array = model.mass(state);
        const Eigen::Map<const Vector7d> coriolis(coriolis_array.data());
        const Eigen::Map<const Matrix7d> mass(mass_array.data());
        const arm_angle::Matrix67d jacobian = jacState(state);
        const Eigen::Map<const Vector7d> q(state.q.data());
        const Eigen::Map<const Vector7d> dq(state.dq.data());
        const Eigen::Affine3d pose = tcpState(state);
        const Eigen::Vector3d p = pose.translation();
        result_end = p;
        const Vector6d twist = jacobian * dq;
        const Vector6d own = ownWrench(state);
        Vector6d twist_d = Vector6d::Zero();
        double press = 0.0;
        bool finished = false;

        // Where the hand went: sideways and about the peg axis (the fingers pull it onto the peg). Until the pull from
        // --grasp-pose; in the pull from its line, only while the tip is in the hole (out of it the held force lets
        // go: robot 2026-11-23, a 3 mm snap as the peg came free).
        if (phase < kPull) {
          max_xy = std::max(max_xy, (p.head<2>() - grasp_xy).norm());
          const Eigen::Matrix3d turned = pose.linear() * grasp_r.transpose();
          max_yaw = std::max(max_yaw, std::abs(std::atan2(turned(1, 0), turned(0, 0))));
          if (max_xy > o.extract_max_xy) {
            fail("extract: the hand moved " + std::to_string(max_xy * 1e3) + " mm sideways from the peg (phase " +
                 std::to_string(phase) + "), above --extract-max-xy");
          }
          if (max_yaw > o.extract_max_yaw_deg * deg) {
            fail("extract: the hand turned " + std::to_string(max_yaw / deg) + " deg about the peg axis, above "
                 "extract_max_yaw_deg");
          }
        } else if (p.z() < o.tilt.board_z_hint) {
          const Eigen::Vector3d d = p - seated.translation();
          const double off = (d - d.dot(up) * up).norm();
          max_pull_off = std::max(max_pull_off, off);
          if (off > o.extract_max_xy) {
            fail("extract: the hand moved " + std::to_string(off * 1e3) + " mm off the pull's line in the hole, above "
                 "--extract-max-xy");
          }
        }

        if (phase == kDescend) {
          z_d -= o.extract_speed * dt;
          twist_d(2) = -o.extract_speed;
          if (!desc_init) {
            desc_init = true;
            f_fast = own(2);
            vz_ema = twist(2);
          } else {
            vz_ema += (twist(2) - vz_ema) * std::min(1.0, dt / 0.08);
            f_fast += (own(2) - f_fast) * std::min(1.0, dt / 0.05);
          }
          const double travel = pose0.translation().z() - z_d;
          const double lag = p.z() - z_d;  // the tip above its target
          if (travel >= o.extract_free_travel) {
            if (!checking) {
              checking = true;
              f_mean = f_fast;
              lag_mean = lag;
            } else if (vz_ema < -0.5 * o.extract_speed) {
              // Track free-air lag and z force only while descending freely (drift in the joint/friction model
              // otherwise builds 1 mm of lag over 2-3 s of air travel, causing mid-air false contacts).
              lag_mean += (lag - lag_mean) * std::min(1.0, dt / 0.6);
              f_mean += (f_fast - f_mean) * std::min(1.0, dt / 0.5);
            }
            const bool stalled = vz_ema > -0.4 * o.extract_speed;
            const double held = lag - lag_mean;
            const double up_force = f_mean - f_fast;  // positive = upward push on roof (own(2) becomes more negative)
            // Require >= 1.5 N upward force on the normal held-back branch so a 0.5 N free-air friction lag
            // (e.g. l_shape_c3mm at arm_angle -5 deg, vz ~ -1.9 mm/s) does not trigger a false mid-air roof contact;
            // keep 2.5x extract_max_held (2.5 mm) as a force-free backstop.
            if (stalled && ((held > o.extract_max_held && up_force > 1.5) ||
                            held > std::max(0.0025, 2.5 * o.extract_max_held) ||
                            (held > 0.0004 && up_force > o.extract_contact_force))) {
              contact_z = p.z();
              std::cout << "extract: roof on the peg top at tip z " << contact_z * 1e3 << " mm ("
                        << (contact_z - o.tilt.board_z_hint) * 1e3 << " mm from board z), upward force "
                        << up_force << " N, held back " << held * 1e3 << " mm, vz "
                        << vz_ema * 1e3 << " mm/s" << std::endl;
              {
                std::ostringstream extra;
                extra.precision(10);
                extra << ",\n  \"method\": \"extract\",\n  \"contact_tip_z\": " << contact_z
                      << ",\n  \"contact_above_board\": " << contact_z - o.tilt.board_z_hint;
                g_result_extra = extra.str();
              }
              stage = "press";
              enter(kPress);
              z_d = p.z();
            }
          }
          if (phase == kDescend && p.z() < o.extract_min_z) {
            fail("extract: no peg top felt down to tip z " + std::to_string(o.extract_min_z * 1e3) +
                 " mm (no peg there, or it went by the roof)");
          }
        }
        if (phase == kPress || phase == kGrasp) {
          // The roof pressed on the peg top: the z target below the contact by the press over the z stiffness.
          press = o.extract_press * std::min(1.0, phase_t / 0.2);
          z_d = contact_z - press / k(2);
          if (phase == kPress && phase_t > 0.2) {
            spring_sum += spring;
            spring_sum.head<2>() += descent_ff;
            ++spring_n;
          }
          if (phase == kPress && phase_t > 0.5) {
            // Soft from here: the held wrench as a feed-forward, the targets where the hand is (z keeps its press).
            hold_ff = spring_sum / std::max(1, spring_n);
            hold_ff(2) = 0.0;
            descent_ff.setZero();  // in hold_ff from here
            k = k_soft;
            p_d.head<2>() = p.head<2>();
            r_d = pose.linear();
            std::cout << "extract: soft from the grasp, holding " << hold_ff.head<2>().transpose() << " N, "
                      << hold_ff.tail<3>().transpose() << " Nm (the model's error under the stiff spring)" << std::endl;
            stage = "grasp";
            enter(kGrasp);
            grasp_thread = std::thread([&]() {
              try {
                grasp_ok = gripper.grasp(o.grasp_width, o.grasp_speed, o.grasp_force, o.grasp_eps_inner,
                                         o.grasp_eps_outer);
                grasp_width_seated = gripper.readOnce().width;
                if (!grasp_ok) {
                  std::cerr << "extract: the grasp reported failure with the fingers at " << grasp_width_seated * 1e3
                            << " mm (commanded " << o.grasp_width * 1e3 << " mm)" << std::endl;
                }
              } catch (const std::exception& ex) {
                std::cerr << "extract: grasp: " << ex.what() << std::endl;
                grasp_ok = false;
              }
              grasp_done = true;
            });
          } else if (phase == kGrasp) {
            if (grasp_done) {
              if (!grasp_ok) {
                fail("extract: the grasp failed (the fingers did not stop within --grasp-width -" +
                     std::to_string(o.grasp_eps_inner * 1e3) + " / +" + std::to_string(o.grasp_eps_outer * 1e3) +
                     " mm: the peg not in the V)");
              }
              stage = "settle";
              enter(kSettle);
            } else if (phase_t > o.grasp_timeout) {
              fail("extract: the grasp took longer than grasp_timeout");
            }
          }
        } else if (phase == kSettle) {
          // The press off; then the targets where the fingers put the hand (no spring pulls the peg sideways).
          z_d = contact_z - o.extract_press * std::max(0.0, 1.0 - phase_t / 0.2) / k(2);
          if (phase_t > 0.4) {
            seated = pose;
            pull_origin = p;
            pull_max_z = p.z();
            up = -pose.linear().col(2);  // the tip frame's z points down the peg
            if (up.z() < std::cos(5.0 * deg)) {
              fail("extract: the seated peg axis is " + std::to_string(std::acos(up.z()) / deg) + " deg from vertical");
            }
            p_d = p;
            r_d = pose.linear();
            z_d = p.z();
            k = o.extract_pull_stiffness;  // the targets are where the hand is: nothing jumps
            {  // in the result also if the pull fails: a retry aims at where the fingers put the hand on the peg
              std::ostringstream extra;
              extra.precision(10);
              extra << ",\n  \"method\": \"extract\",\n  \"seated_tip\": " << jsonVector(seated.translation())
                    << ",\n  \"contact_tip_z\": " << contact_z
                    << ",\n  \"contact_above_board\": " << contact_z - o.tilt.board_z_hint;
              g_result_extra = extra.str();
            }
            std::cout << "extract: seated, the peg axis " << std::acos(std::clamp(up.z(), -1.0, 1.0)) / deg
                      << " deg from vertical; pulling along it" << std::endl;
            stage = "pull";
            enter(kPull);
          }
        } else if (phase == kPull) {
          const double lag = (seated.translation() + pull_s * up - p).dot(up);
          peak_lag = std::max(peak_lag, lag);
          // Keep advancing pull_s whenever lag < pull_max_lag so full steady pull force stays applied instead of
          // relaxing below sliding friction when the peg creeps upward.
          if (lag < o.extract_pull_max_lag) {
            pull_s += o.extract_pull_speed * dt;
            twist_d.head<3>() = o.extract_pull_speed * up;
          }
          // Measure real upward progress: reset stall_t whenever p.z() rises >= 0.3 mm past its best height.
          if (p.z() > pull_max_z + 0.0003) {
            pull_max_z = p.z();
            stall_t = 0.0;
            stalled = false;
          } else if (lag >= o.extract_pull_max_lag - 0.0002) {
            if (!stalled) {
              stalled = true;
              ++stalls;
              std::cout << "extract: pull stalled at tip z " << p.z() * 1e3 << " mm (lag " << lag * 1e3
                        << " mm): holding that pull, wiggling" << std::endl;
            }
            stall_t += dt;
            if (stall_t > o.extract_stuck_time) {
              fail("extract: the peg is stuck: no progress for " + std::to_string(o.extract_stuck_time) +
                   " s with the tip " + std::to_string(lag * 1e3) + " mm behind the pull, wiggling (tip z " +
                   std::to_string(p.z() * 1e3) + " mm)");
            }
          }
          // While inside the hole, gently relax lateral target perpendicular to `up` towards the actual tip position
          // so slight bore-axis misalignment or arm flexion does not build cumulative side-load wedging friction.
          if (p.z() < o.tilt.board_z_hint) {
            const Eigen::Vector3d d_perp = (p - pull_origin) - (p - pull_origin).dot(up) * up;
            pull_origin += d_perp * std::min(1.0, dt / 0.5);
          }
          // The wiggle: the tilt target circles the seated axis while the tip lags (on for at least 1 s once on).
          if (lag > o.extract_wiggle_lag) {
            wiggling = true;
            wiggle_t = 0.0;
          } else if (wiggling && (wiggle_t += dt) > 1.0) {
            wiggling = false;
          }
          r_d = seated.linear();
          if (wiggling && o.extract_wiggle_deg > 0.0) {
            const double w = 2.0 * M_PI * o.extract_wiggle_hz * t;
            r_d = seated.linear() *
                  Eigen::AngleAxisd(o.extract_wiggle_deg * deg, Eigen::Vector3d(std::cos(w), std::sin(w), 0.0))
                      .toRotationMatrix();
          }
          p_d = pull_origin + pull_s * up;
          z_d = (seated.translation() + pull_s * up).z();
          if (p.z() > o.tilt.board_z_hint + o.extract_clear) {
            finished = true;
          }
        }
        p_d.z() = z_d;

        if (twist.head<3>().norm() > o.max_tip_speed) {
          fail("tip speed " + std::to_string(twist.head<3>().norm()) + " m/s above --max-tip-speed");
        }
        if (twist.tail<3>().norm() > o.max_rot_speed) {
          fail("rotation speed " + std::to_string(twist.tail<3>().norm()) + " rad/s above --max-rot-speed");
        }
        if (dq.cwiseAbs().maxCoeff() > o.max_joint_speed) {
          fail("joint speed " + std::to_string(dq.cwiseAbs().maxCoeff()) + " rad/s above --max-joint-speed");
        }
        Vector6d error;
        error.head<3>() = p - p_d;
        Eigen::Quaterniond orientation(pose.linear());
        const Eigen::Quaterniond orientation_d(r_d);
        if (orientation_d.coeffs().dot(orientation.coeffs()) < 0.0) {
          orientation.coeffs() = -orientation.coeffs();
        }
        const Eigen::Quaterniond eq(orientation.inverse() * orientation_d);
        error.tail<3>() << eq.x(), eq.y(), eq.z();
        error.tail<3>() = -pose.linear() * error.tail<3>();
        const Matrix7d mass_inverse = mass.ldlt().solve(Matrix7d::Identity());
        Matrix6d lambda_inverse = jacobian * mass_inverse * jacobian.transpose();
        lambda_inverse = 0.5 * (lambda_inverse + lambda_inverse.transpose());
        const Eigen::LDLT<Matrix6d> lambda_ldlt(lambda_inverse);
        if (lambda_ldlt.info() != Eigen::Success || !lambda_ldlt.isPositive()) {
          fail("task inertia not positive definite (near a singularity)");
        }
        const Matrix6d lambda = lambda_ldlt.solve(Matrix6d::Identity());
        Vector6d scaled = error;
        scaled.tail<3>() *= 2.0;
        const Vector6d damping = 2.0 * o.damping_ratio * (k.cwiseProduct(lambda.diagonal())).array().sqrt();
        spring = -k.cwiseProduct(scaled);
        const Vector6d twist_error = twist - twist_d;
        const Vector6d damp = o.modal_damping > 0.0
                                  ? Vector6d(modalDamping(lambda, k, o.modal_damping) * twist_error)
                                  : Vector6d(damping.cwiseProduct(twist_error));
        Vector6d wrench = spring - damp + hold_ff;
        if (o.extract_descent_integral > 0.0 && phase == kDescend) {
          const double pull_xy = spring.head<2>().norm(), keep = k(0) * o.extract_descent_keep;
          if (pull_xy > keep) {
            descent_ff += o.extract_descent_integral * dt * (1.0 - keep / pull_xy) * spring.head<2>();
          }
          if (descent_ff.norm() > o.extract_descent_ff_max) {
            descent_ff *= o.extract_descent_ff_max / descent_ff.norm();
          }
        }
        wrench.head<2>() += descent_ff;
        Vector7d tau_d = jacobian.transpose() * wrench + coriolis;
        const Eigen::Matrix<double, 7, 6> jacobian_bar = mass_inverse * jacobian.transpose() * lambda;
        const Matrix7d nullspace = Matrix7d::Identity() - jacobian.transpose() * jacobian_bar.transpose();
        tau_d += nullspace * (joint_gain.cwiseProduct(q0 - q) - joint_damping.cwiseProduct(dq));
        if (log_count < log.size()) {
          Sample sample{};
          sample.time = move_time;
          sample.unix_time = unixNow();
          sample.phase = phase;
          sample.press = press;
          sample.q = state.q;
          sample.dq = state.dq;
          sample.tau_J = state.tau_J;
          Eigen::Map<Vector7d>(sample.tau_d.data()) = tau_d;
          Eigen::Map<Eigen::Vector3d>(sample.p.data()) = p;
          Eigen::Map<Eigen::Vector3d>(sample.r.data()) = vectorFromRotation(pose.linear() * grasp_r.transpose());
          Eigen::Map<Eigen::Vector3d>(sample.p_d.data()) = p_d;
          Eigen::Map<Eigen::Vector3d>(sample.r_d.data()) = vectorFromRotation(r_d * grasp_r.transpose());
          Eigen::Map<Vector6d>(sample.f_ext.data()) = own;
          sample.psi = psiOf(Vector7d(q));
          sample.psi_d = std::nan("");
          log[log_count++] = sample;
        }
        std::array<double, 7> tau_array{};
        Eigen::Map<Vector7d>(tau_array.data()) = tau_d;
        if (finished) {
          return franka::MotionFinished(franka::Torques(tau_array));
        }
        return tau_array;
      };
      robot.control(callback, true, o.cutoff_hz);
      if (grasp_thread.joinable()) {
        grasp_thread.join();
      }
      std::cout << "extract: out of the hole (" << t << " s), pull lag at most " << peak_lag * 1e3 << " mm" << std::endl;
      stage = "lift";
      {
        const franka::RobotState now = robot.readOnce();
        const Vector7d q_now = Eigen::Map<const Vector7d>(now.q.data());
        const double up = std::isfinite(o.extract_lift_to_z) ? o.extract_lift_to_z - tcpState(now).translation().z()
                                                              : o.extract_lift;
        if (up > 0.2) {
          fail("extract: the lift to --extract-lift-to-z would be " + std::to_string(up * 1e3) + " mm (at most 200)");
        }
        if (up > 0.0005) {
          followLegs({arm_angle::lift(q_now, f_t_ee, up, 0.15, 0.0002, o.joint_offsets)}, 99, {"lift"}, true);
        }
      }
      const franka::GripperState g = gripper.readOnce();
      const double width_off = g.width - o.grasp_width;
      const bool held = g.is_grasped && width_off >= -o.grasp_eps_inner && width_off <= o.grasp_eps_outer;
      std::cout << "extract: hand at " << g.width * 1e3 << " mm (" << width_off * 1e3 << " from the seat), "
                << (held ? "peg held" : "PEG LOST") << "; the fingers moved the hand " << max_xy * 1e3
                << " mm sideways and " << max_yaw / deg << " deg about the peg axis at most" << std::endl;
      const Eigen::Matrix3d turned = seated.linear() * grasp_r.transpose();
      std::ostringstream extra;
      extra.precision(10);
      extra << ",\n  \"method\": \"extract\",\n  \"held\": " << (held ? "true" : "false")
            << ",\n  \"width\": " << g.width << ",\n  \"width_off\": " << width_off
            << ",\n  \"grasp_width_seated\": " << jsonNumber(grasp_width_seated.load())
            << ",\n  \"contact_tip_z\": " << contact_z << ",\n  \"contact_above_board\": "
            << contact_z - o.tilt.board_z_hint << ",\n  \"seated_tip\": " << jsonVector(seated.translation())
            << ",\n  \"seated_shift_xy\": " << jsonVector(seated.translation().head<2>() - grasp_xy)
            << ",\n  \"seated_turn_deg\": " << std::atan2(turned(1, 0), turned(0, 0)) / deg
            << ",\n  \"max_shift_m\": " << max_xy << ",\n  \"max_turn_deg\": " << max_yaw / deg
            << ",\n  \"pull_peak_lag_m\": " << peak_lag << ",\n  \"time_s\": " << t
            << ",\n  \"hold_ff\": " << jsonVector(hold_ff) << ",\n  \"pull_stalls\": " << stalls
            << ",\n  \"pull_max_off_m\": " << max_pull_off
            << ",\n  \"seated_axis_deg\": " << std::acos(std::clamp(up.z(), -1.0, 1.0)) / deg;
      g_result_extra = extra.str();
      stage = "done";
      writeLog(log_path, log, log_count);
      writeResult(result_path, nullptr, stage, held ? "" : "the peg was lost after the pull", result_start,
                  result_end);
      return held ? 0 : 1;
    }
    if (centre_mode) {
      // The hole centre from wall touches (pipeline insert's board correction). Each touch from rest to rest along a
      // straight line, the orientation kept (the walls set it); contact as peck's, along the move.
      stage = "run";
      min_leg_s = 0.5;
      const Eigen::Vector3d start = tip_before.translation();
      if (start.z() > o.tilt.board_z_hint - o.centre_min_depth) {
        fail("centre: the tip is " + std::to_string((o.tilt.board_z_hint - start.z()) * 1e3) +
             " mm below the board, less than centre_min_depth: not in a hole");
      }
      std::cout << "centre: tip " << (o.tilt.board_z_hint - start.z()) * 1e3 << " mm below the board. "
                << (o.yes ? "Starting (--yes)." : "Press Enter to start.") << std::endl;
      if (!o.yes) {
        std::cin.ignore();
      }
      const Eigen::Matrix3d keep = Eigen::Matrix3d::Constant(std::nan(""));
      Vector7d q_cmd = q_before;
      struct Touch {
        bool contact = false;
        bool held = false;
        double force = 0.0;
        Eigen::Vector3d tip = Eigen::Vector3d::Zero();
      };
      auto touch = [&](const Eigen::Vector3d& u) {
        const arm_angle::Path path =
            arm_angle::line(q_cmd, f_t_ee, o.centre_reach * u, keep, 0.1, 0.0001, o.joint_offsets);
        const double length = o.centre_reach;
        const double n = static_cast<double>(path.q.size() - 1);
        Touch out;
        double t = 0.0, s_done = 0.0, v = 0.0;
        bool stopping = false, checking = false;
        Eigen::Vector3d f_mean = Eigen::Vector3d::Zero();
        Eigen::Vector3d error_start = Eigen::Vector3d::Constant(std::nan(""));
        double held_ref = 0.0;
        Vector7d offset = Vector7d::Zero();
        Vector7d q_command = path.q.front();
        robot.control([&](const franka::RobotState& state, franka::Duration period) -> franka::JointPositions {
          const double dt = period.toSec();
          if (t == 0.0) {
            offset = Eigen::Map<const Vector7d>(state.q_d.data()) - path.q.front();
          }
          t += dt;
          move_time += dt;
          const Vector6d own = ownWrench(state);
          const Eigen::Vector3d force = own.head<3>();
          const Eigen::Vector3d tip_now = tcpState(state).translation();
          result_end = tip_now;
          const Eigen::Vector3d error_vec = tip_now - tcpOf(q_command).translation();
          if (!error_start.allFinite()) {
            error_start = error_vec;
          }
          if ((error_vec - error_start).norm() > o.posture_max_error) {
            fail("centre: the reported tip " + std::to_string((error_vec - error_start).norm() * 1e3) +
                 " mm further off the commanded one than at the touch's start");
          }
          if (!stopping) {
            // Even during free_travel, stop immediately if the peg is already pressed hard into a wall (e.g. tight hole).
            const double held_total = -(error_vec - error_start).dot(u);
            if (s_done < o.centre_free_travel && held_total > o.centre_max_error) {
              out.contact = true;
              out.held = true;
              out.force = 0.0;
              out.tip = tip_now;
              stopping = true;
            } else if (s_done >= o.centre_free_travel) {
              if (!checking) {
                checking = true;
                f_mean = force;
                held_ref = error_vec.dot(u);
              }
              // Held back: the tip behind the command along the move by more than when the check started.
              const double held_now = held_ref - error_vec.dot(u);
              if ((force - f_mean).norm() > o.centre_contact_force || held_now > o.centre_max_error) {
                out.contact = true;
                out.held = held_now > o.centre_max_error;
                out.force = (force - f_mean).norm();
                out.tip = tip_now;
                stopping = true;
              }
              f_mean += (force - f_mean) * std::min(1.0, dt / 0.25);
            }
          }
          if (stopping) {
            v = std::max(0.0, v - o.centre_speed / 0.04 * dt);
          } else {
            v = std::min(o.centre_speed, v + o.centre_speed / 0.15 * dt);
          }
          s_done = std::min(length, s_done + v * dt);
          const double at = s_done / length * n;
          const size_t i0 = std::min(static_cast<size_t>(at), path.q.size() - 2);
          const double fr = std::clamp(at - static_cast<double>(i0), 0.0, 1.0);
          const Vector7d q = path.q[i0] + fr * (path.q[i0 + 1] - path.q[i0]) + (1.0 - std::min(1.0, t / 0.2)) * offset;
          q_command = q;
          if (log_count < log.size()) {
            Sample sample{};
            sample.time = move_time;
            sample.unix_time = unixNow();
            sample.phase = 95;
            sample.q = state.q;
            sample.dq = state.dq;
            sample.tau_J = state.tau_J;
            Eigen::Map<Eigen::Vector3d>(sample.p.data()) = tip_now;
            Eigen::Map<Eigen::Vector3d>(sample.p_d.data()) = tcpOf(q).translation();
            Eigen::Map<Vector6d>(sample.f_ext.data()) = own;
            sample.press = (force - f_mean).norm();
            sample.psi = psiOf(Eigen::Map<const Vector7d>(state.q.data()));
            sample.psi_d = psi_target;
            log[log_count++] = sample;
          }
          std::array<double, 7> command{};
          Eigen::Map<Vector7d>(command.data()) = q;
          if ((stopping && v <= 0.0) || s_done >= length) {
            return franka::MotionFinished(franka::JointPositions(command));
          }
          return franka::JointPositions(command);
        });
        if (!out.contact) {
          out.tip = tcpState(robot.readOnce()).translation();
        }
        // Back to the start from where the arm is (not from the command pressed into the wall).
        q_cmd = Eigen::Map<const Vector7d>(robot.readOnce().q.data());
        const Eigen::Vector3d now = tcpOf(q_cmd).translation();
        const arm_angle::Path back = arm_angle::line(q_cmd, f_t_ee, start - now, keep, 0.1, 0.0002, o.joint_offsets);
        followLegs({back}, 94, {"centre back"});
        q_cmd = back.q.back();
        return out;
      };
      std::ostringstream touches;
      touches.precision(10);
      int contacts = 0;
      for (size_t k = 0; k < o.centre_dirs_deg.size(); ++k) {
        const double a = o.centre_dirs_deg[k] * deg;
        const Eigen::Vector3d u(std::cos(a), std::sin(a), 0.0);
        const Touch r = touch(u);
        contacts += r.contact ? 1 : 0;
        std::cout << "centre: touch " << k + 1 << " at " << o.centre_dirs_deg[k] << " deg: "
                  << (r.contact ? (r.held ? "held back" : "force") : "no contact") << " after "
                  << (r.tip - start).dot(u) * 1e3 << " mm, force change " << r.force << " N" << std::endl;
        touches << (k ? ", " : "") << "{\"dir_deg\": " << o.centre_dirs_deg[k] << ", \"contact\": "
                << (r.contact ? "true" : "false") << ", \"held\": " << (r.held ? "true" : "false")
                << ", \"force_change\": " << r.force << ", \"tip\": " << jsonVector(r.tip) << "}";
      }
      std::ostringstream extra;
      extra.precision(10);
      extra << ",\n  \"method\": \"centre\",\n  \"contacts\": " << contacts << ",\n  \"touches\": [" << touches.str()
            << "]";
      if (want_merged_release) {
        doReleaseAndLift(extra);
      }
      g_result_extra = extra.str();
      g_result_inserted = true;  // it started (and stays) in the hole
      stage = "done";
      writeLog(log_path, log, log_count);
      writeResult(result_path, nullptr, stage, "", result_start, result_end);
      return 0;
    }
    if (peck_mode) {
      // Robot 2026-11-21 (hexagon_c3mm near the base, the arm folded): the Cartesian impedance lagged 3-11 mm in z
      // and 2 deg in tilt in free air, the internal joint position controller 0.2-0.6 mm. Pecks with it: every
      // move straight (arm_angle::line), the peg upright at its start yaw. The force estimate jumps 10-20 N in the
      // first mm of a move and creeps ~1 N/mm after: contact is its change faster than a 0.25 s mean, checked
      // after peck_free_travel of the descent (a board contact under position control rises far faster).
      stage = "run";
      min_leg_s = 0.5;
      const double board_vision = o.tilt.board_z_hint;
      double board_ref = board_vision;
      std::vector<double> board_contacts;
      const Eigen::Vector2d centre = o.tilt.hole_xy;
      const Eigen::Matrix3d r_start = tip_before.linear();
      const Eigen::Matrix3d upright =
          Eigen::Quaterniond::FromTwoVectors(r_start.col(2), -Eigen::Vector3d::UnitZ()).toRotationMatrix() * r_start;
      std::vector<Eigen::Vector2d> points;
      const int m = static_cast<int>(std::ceil(o.peck_radius / o.peck_spacing)) + 2;
      for (int j = -m; j <= m; ++j) {
        for (int i = -2 * m; i <= 2 * m; ++i) {
          const Eigen::Vector2d d((i + 0.5 * j) * o.peck_spacing, j * o.peck_spacing * std::sqrt(3.0) / 2.0);
          if (d.norm() <= o.peck_radius + 1e-9) {
            points.push_back(d);
          }
        }
      }
      std::sort(points.begin(), points.end(), [](const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
        const double ra = std::round(a.norm() * 1e5), rb = std::round(b.norm() * 1e5);
        return ra != rb ? ra < rb : std::atan2(a.y(), a.x()) < std::atan2(b.y(), b.x());
      });
      if (static_cast<int>(points.size()) > o.peck_max_points) {
        points.resize(o.peck_max_points);
      }
      std::cout << "peck: " << points.size() << " points, the start tip "
                << (tip_before.translation().head<2>() - centre).norm() * 1e3 << " mm from the first, "
                << (tip_before.translation().z() - board_vision) * 1e3 << " mm above the board; peg axis "
                << std::acos(std::clamp(-r_start.col(2).z(), -1.0, 1.0)) / deg << " deg from vertical (turned upright)"
                << (o.yes ? ". Starting (--yes)." : ". Press Enter to start.") << std::endl;
      if (!o.yes) {
        std::cin.ignore();
      }
      Vector7d q_cmd = q_before;
      const Eigen::Matrix3d keep = Eigen::Matrix3d::Constant(std::nan(""));
      bool turned = false;
      auto moveLine = [&](const Eigen::Vector3d& to, const std::string& name) {
        const Eigen::Vector3d from = tcpOf(q_cmd).translation();
        if ((to - from).norm() < 2e-5 && turned) {
          return;
        }
        const arm_angle::Path leg =
            arm_angle::line(q_cmd, f_t_ee, to - from, turned ? keep : upright, 0.1, 0.0002, o.joint_offsets);
        followLegs({leg}, 97, {name}, true);
        q_cmd = leg.q.back();
        turned = true;
      };
      struct PeckResult {
        bool contact = false;
        bool held = false;
        Eigen::Vector3d tip = Eigen::Vector3d::Zero();
      };
      // Down from where the command is to z_end at peck_speed (0.15 s ramp), stopping (0.04 s) at contact or with
      // the tip --insert-depth below the board.
      auto descend = [&](double z_end, double free_travel) {
        const Eigen::Vector3d from = tcpOf(q_cmd).translation();
        const double length = from.z() - z_end;
        const arm_angle::Path path = arm_angle::lift(q_cmd, f_t_ee, -length, 0.1, 0.0001, o.joint_offsets);
        const double n = static_cast<double>(path.q.size() - 1);
        PeckResult out;
        double t = 0.0, s_done = 0.0, v = 0.0;
        bool stopping = false, checking = false;
        Eigen::Vector3d f_mean = Eigen::Vector3d::Zero(), f_check = Eigen::Vector3d::Zero();
        Eigen::Vector3d error_start = Eigen::Vector3d::Constant(std::nan(""));
        double ez_check = 0.0;
        Vector7d offset = Vector7d::Zero();
        Vector7d q_command = path.q.front();
        robot.control([&](const franka::RobotState& state, franka::Duration period) -> franka::JointPositions {
          const double dt = period.toSec();
          if (t == 0.0) {
            offset = Eigen::Map<const Vector7d>(state.q_d.data()) - path.q.front();
          }
          t += dt;
          move_time += dt;
          const Vector6d own = ownWrench(state);
          const Eigen::Vector3d force = own.head<3>();
          const Eigen::Vector3d tip_now = tcpState(state).translation();
          result_end = tip_now;
          const Eigen::Vector3d error_vec = tip_now - tcpOf(q_command).translation();
          if (!error_start.allFinite()) {
            error_start = error_vec;
          }
          if ((error_vec - error_start).norm() > o.posture_max_error) {
            fail("peck: the reported tip " + std::to_string((error_vec - error_start).norm() * 1e3) +
                 " mm further off the commanded one than at the descent's start");
          }
          if (!stopping) {
            // Check total Z held-back unconditionally (not only while s_done < free_travel): if the peg touches a
            // board that sits higher than vision expects right around s_done == free_travel, f_mean and ez_check get
            // initialised while already pressed on the board; this catch still reports a clean contact before
            // posture_max_error (1.5 mm) aborts the descent.
            if (o.peck_early_held > 0.0 && error_vec.z() - error_start.z() > o.peck_early_held) {
              out.contact = true;
              out.held = true;
              out.tip = tip_now;
              stopping = true;
            } else if (s_done >= free_travel) {
              if (!checking) {
                checking = true;
                f_mean = f_check = force;
                ez_check = error_vec.z();
              }
              // Held back: the tip above the command by more than when the check started (a free descent keeps a
              // steady offset, up to 1 mm sideways; a contact stops the tip while the command goes on down).
              const double held_now = error_vec.z() - ez_check;
              if ((force - f_mean).norm() > o.peck_contact_force || (force - f_check).norm() > 4.0 * o.peck_contact_force ||
                  held_now > o.peck_max_error) {
                out.contact = true;
                out.held = held_now > o.peck_max_error;
                out.tip = tip_now;
                stopping = true;
              }
              f_mean += (force - f_mean) * std::min(1.0, dt / 0.25);
            }
            if (tip_now.z() < board_ref - o.tilt.insert_depth) {
              stopping = true;
            }
          }
          if (stopping) {
            v = std::max(0.0, v - o.peck_speed / 0.04 * dt);
          } else {
            v = std::min(o.peck_speed, v + o.peck_speed / 0.15 * dt);
          }
          s_done = std::min(length, s_done + v * dt);
          const double at = s_done / length * n;
          const size_t i0 = std::min(static_cast<size_t>(at), path.q.size() - 2);
          const double f = std::clamp(at - static_cast<double>(i0), 0.0, 1.0);
          const Vector7d q = path.q[i0] + f * (path.q[i0 + 1] - path.q[i0]) + (1.0 - std::min(1.0, t / 0.2)) * offset;
          q_command = q;
          if (log_count < log.size()) {
            Sample sample{};
            sample.time = move_time;
            sample.unix_time = unixNow();
            sample.phase = 98;
            sample.q = state.q;
            sample.dq = state.dq;
            sample.tau_J = state.tau_J;
            Eigen::Map<Eigen::Vector3d>(sample.p.data()) = tip_now;
            Eigen::Map<Eigen::Vector3d>(sample.p_d.data()) = tcpOf(q).translation();
            Eigen::Map<Vector6d>(sample.f_ext.data()) = own;
            sample.press = (force - f_mean).norm();
            sample.psi = psiOf(Eigen::Map<const Vector7d>(state.q.data()));
            sample.psi_d = psi_target;
            log[log_count++] = sample;
          }
          std::array<double, 7> command{};
          Eigen::Map<Vector7d>(command.data()) = q;
          if ((stopping && v <= 0.0) || s_done >= length) {
            return franka::MotionFinished(franka::JointPositions(command));
          }
          return franka::JointPositions(command);
        });
        q_cmd = q_command;
        if (out.contact) {  // plan the next move from where the arm is, not from the command pressed into the contact
          q_cmd = Eigen::Map<const Vector7d>(robot.readOnce().q.data());
        }
        if (!out.contact) {
          out.tip = tcpState(robot.readOnce()).translation();
        }
        return out;
      };

      std::ostringstream pecks;
      pecks.precision(6);
      bool inserted = false;
      int tried = 0;
      Eigen::Vector2d first_xy = centre;
      Eigen::Vector3d first_tip = Eigen::Vector3d::Constant(std::nan(""));
      std::string first_what = "none";
      Eigen::Vector2d inserted_xy = Eigen::Vector2d::Constant(std::nan(""));
      for (const Eigen::Vector2d& d : points) {
        const Eigen::Vector2d xy = centre + d;
        const double hover_z = board_ref + o.peck_hover;
        const Eigen::Vector3d now = tcpOf(q_cmd).translation();
        if (now.z() < hover_z - 1e-4 || !turned) {
          moveLine(Eigen::Vector3d(now.x(), now.y(), std::max(hover_z, now.z())), "up");
        }
        moveLine(Eigen::Vector3d(xy.x(), xy.y(), hover_z), "over");
        ++tried;
        std::string what;
        PeckResult r;
        // A contact more than 2 mm above the board is the estimate in the air: on down from there (up to 3 times).
        // Stuck in the hole: up 2.5 mm and down again (once). Retries check after 1.5 mm.
        int air = 0, stuck = 0;
        double free_travel = o.peck_free_travel;
        for (;;) {
          r = descend(board_ref - o.tilt.insert_depth - 0.002, free_travel);
          const double depth = board_ref - r.tip.z();
          if (!r.contact || depth >= o.tilt.insert_depth) {
            what = "inserted";
          } else if (depth < -0.002) {
            what = "air";
          } else if (depth < o.peck_in_depth) {
            what = "board";
          } else {
            what = "stuck";
          }
          if (what == "air" && air < 3) {
            ++air;
            std::cout << "peck " << tried + 0 << ": contact " << -depth * 1e3 << " mm above the board (the estimate in "
                      << "the air), on down" << std::endl;
            free_travel = std::min(0.0015, -depth - 0.0005);
            continue;
          }
          if (what == "stuck" && stuck < 1) {
            ++stuck;
            std::cout << "peck " << tried << ": stuck " << depth * 1e3 << " mm deep, up 2.5 mm and again" << std::endl;
            moveLine(tcpOf(q_cmd).translation() + Eigen::Vector3d(0.0, 0.0, 0.0025), "retry up");
            free_travel = 0.0015;
            continue;
          }
          break;
        }
        const double depth = board_ref - r.tip.z();
        std::cout << "peck " << tried << " at (" << xy.x() * 1e3 << ", " << xy.y() * 1e3 << ") mm, "
                  << d.norm() * 1e3 << " mm out: " << what << (r.held ? " (held back)" : "") << ", tip "
                  << -depth * 1e3 << " mm from the board (" << board_ref * 1e3 << " mm)" << std::endl;
        pecks << (tried > 1 ? ", " : "") << "{\"xy\": " << jsonVector(xy) << ", \"result\": " << jsonString(what)
              << ", \"tip_z\": " << r.tip.z() << "}";
        if (what == "inserted") {
          inserted = true;
          inserted_xy = r.tip.head<2>();
          break;
        }
        if (tried == 1) {
          first_xy = xy;
          first_tip = r.tip;
          first_what = what;
        }
      }
      if (!inserted) {
        const Eigen::Vector3d now = tcpOf(q_cmd).translation();
        moveLine(Eigen::Vector3d(now.x(), now.y(), std::max(now.z(), board_ref + o.peck_hover)), "up");
      }
      bool has_touch_plane = false;
      Eigen::Vector3d touch_plane_point = Eigen::Vector3d::Zero();
      Eigen::Vector2d touch_plane_slope = Eigen::Vector2d::Zero();
      std::vector<Eigen::Vector3d> touch_tips;
      if (!inserted && !o.peck_touch_xy.empty()) {
        // Touch the board where there is no hole (air-contact retry as in the peck loop), fit a local plane when
        // >= 3 points are given, then return over the first point so the tilt search starts there.
        const double hover_z = board_vision + o.peck_hover;
        for (size_t k = 0; k < o.peck_touch_xy.size(); ++k) {
          const Eigen::Vector2d& xy = o.peck_touch_xy[k];
          moveLine(Eigen::Vector3d(xy.x(), xy.y(), hover_z), "to touch point " + std::to_string(k + 1));
          PeckResult t;
          double free_travel = o.peck_free_travel;
          for (int air = 0;; ++air) {
            t = descend(board_vision - 0.006, free_travel);
            if (!t.contact) {
              fail("peck: no board at touch point " + std::to_string(k + 1) + " within 6 mm below the vision board");
            }
            const double d_air = board_vision - t.tip.z();
            if (d_air < -0.002 && air < 3) {
              std::cout << "peck touch " << k + 1 << ": contact " << -d_air * 1e3
                        << " mm above the vision board (air false contact), on down" << std::endl;
              free_travel = std::min(0.0015, -d_air - 0.0005);
              continue;
            }
            break;
          }
          touch_tips.push_back(t.tip);
          board_contacts.push_back(t.tip.z());
          std::cout << "peck touch " << k + 1 << " at (" << t.tip.x() * 1e3 << ", " << t.tip.y() * 1e3
                    << ") mm: z = " << t.tip.z() * 1e3 << " mm" << (t.held ? " (held back)" : "") << std::endl;
          const Eigen::Vector3d now = tcpOf(q_cmd).translation();
          moveLine(Eigen::Vector3d(now.x(), now.y(), std::max(hover_z, t.tip.z() + o.peck_hover)), "up");
        }
        std::vector<double> sorted_z = board_contacts;
        std::sort(sorted_z.begin(), sorted_z.end());
        board_ref = sorted_z[sorted_z.size() / 2];
        if (touch_tips.size() >= 3) {
          board_plane::BoardPlane fit(1e9, 1e-6);
          for (const Eigen::Vector3d& pt : touch_tips) {
            fit.add(pt.head<2>(), pt.z(), 1.0);
          }
          const Eigen::Vector2d slope = fit.slope();
          const double h_first = fit.height(first_xy);
          double max_res = 0.0;
          for (const Eigen::Vector3d& pt : touch_tips) {
            max_res = std::max(max_res, std::abs(pt.z() - fit.height(pt.head<2>())));
          }
          const double tilt_deg = std::atan(slope.norm()) * 180.0 / M_PI;
          if (slope.allFinite() && std::isfinite(h_first) && tilt_deg <= o.tilt.max_plane_tilt_deg &&
              (touch_tips.size() == 3 || max_res <= 0.0003)) {
            has_touch_plane = true;
            touch_plane_point = Eigen::Vector3d(first_xy.x(), first_xy.y(), h_first);
            touch_plane_slope = slope;
            board_ref = h_first;
            std::cout << "peck: board plane from " << touch_tips.size() << " touches: z(hole) " << h_first * 1e3
                      << " mm, slope (" << slope.x() * 1e3 << ", " << slope.y() * 1e3 << ") um/mm (" << tilt_deg
                      << " deg off level)" << std::endl;
          } else {
            std::cout << "peck: touch plane rejected (tilt " << tilt_deg << " deg, max_res " << max_res * 1e6
                      << " um); using median height " << board_ref * 1e3 << " mm" << std::endl;
          }
        }
        const double depth = board_ref - first_tip.z();
        if (first_what != "inserted" && first_tip.allFinite()) {
          first_what = depth >= o.tilt.insert_depth ? "inserted" : depth >= o.peck_in_depth ? "stuck" : "board";
        }
        // Back over the first point only for a contact in (or near) the hole mouth: pipeline insert's next attempt is
        // then a compliant plunge from where the tip is. On the board the tilt search moves to its line start itself
        // (2026-11-23: the move back and on again cost ~3.4 s).
        if (first_tip.allFinite() && depth >= o.peck_in_depth - 0.0005) {
          moveLine(Eigen::Vector3d(first_xy.x(), first_xy.y(), board_ref + o.peck_hover), "back over the first point");
        }
        std::cout << "peck: board measured at " << board_ref * 1e3 << " mm (vision " << board_vision * 1e3
                  << " mm); the first point's contact " << depth * 1e3 << " mm below it: " << first_what << std::endl;
      }
      g_result_inserted = inserted;
      std::ostringstream extra;
      extra.precision(10);
      extra << ",\n  \"method\": \"peck\",\n  \"tried\": " << tried << ",\n  \"board_measured\": "
            << (board_contacts.empty() ? std::string("null") : std::to_string(board_ref))
            << ",\n  \"plane\": ";
      if (has_touch_plane) {
        extra << "{\"point\": " << jsonVector(touch_plane_point) << ", \"slope\": " << jsonVector(touch_plane_slope)
              << "}";
      } else {
        extra << "null";
      }
      extra << ",\n  \"touch_points\": [";
      for (size_t k = 0; k < touch_tips.size(); ++k) {
        extra << (k ? ", " : "") << jsonVector(touch_tips[k]);
      }
      extra << "]"
            << ",\n  \"first\": {\"xy\": " << jsonVector(first_xy) << ", \"tip_z\": "
            << (first_tip.allFinite() ? std::to_string(first_tip.z()) : std::string("null"))
            << ", \"result\": " << jsonString(first_what) << "}"
            << ",\n  \"inserted_xy\": " << jsonVector(inserted_xy) << ",\n  \"pecks\": [" << pecks.str() << "]";
      if (inserted && want_merged_release) {
        doReleaseAndLift(extra);
      }
      g_result_extra = extra.str();
      stage = "done";
      std::cout << "peck: " << (inserted ? "inserted" : "not inserted") << " after " << tried << " of "
                << points.size() << " points" << (board_contacts.empty() ? "" : ", board at ")
                << (board_contacts.empty() ? std::string() : std::to_string(board_ref * 1e3) + " mm") << std::endl;
      writeLog(log_path, log, log_count);
      writeResult(result_path, nullptr, stage, "", result_start, result_end);
      return 0;
    }
    // Up posture_lift, the self-motion there (tip pose kept in the nominal model), back down: three legs,
    // each from rest to rest, checked against the joint limits. Up first: the elbow's turn moves the real tip
    // by the model's error (robot 2026-11-21: a 25 deg turn 1.7 mm above the board ran into it).
    std::vector<arm_angle::Path> legs;
    bool posture_move = hold_psi && std::abs(psi_target - psi_before) > 0.05 * deg;
    if (posture_move) {
      try {
        legs.push_back(arm_angle::lift(q_before, f_t_ee, o.posture_lift, 0.15, 0.0002, o.joint_offsets));
        legs.push_back(arm_angle::walk(legs[0].q.back(), f_t_ee, psi_target, 0.15, 0.002, o.joint_offsets));
        legs.push_back(arm_angle::lift(legs[1].q.back(), f_t_ee, -o.posture_lift, 0.15, 0.0002, o.joint_offsets));
      } catch (const std::runtime_error& error) {
        // Robot 2026-11-21, hexagon_c3mm near the base (joint 2 at 15 deg): from psi 2-3 deg, 30 mm up, the walk
        // found psi barely moving with the self-motion. Only planned, nothing moved: with --posture-fallback, go
        // on as --posture start (about 0.1 mm and 0.03 deg per deg of arm angle).
        if (!o.posture_fallback) {
          throw;
        }
        std::cout << "posture: cannot plan the move to arm angle " << psi_target / deg << " deg (" << error.what()
                  << "); --posture-fallback: no posture move, staying at " << psi_before / deg << " deg" << std::endl;
        posture_move = false;
      }
    }
    if (posture_move) {
      const Eigen::Vector3d force_before = ownWrench(before).head<3>();
      if (force_before.norm() > o.posture_max_force) {
        fail("external force " + std::to_string(force_before.norm()) + " N before the posture move, above "
             "--posture-max-force: the tip must be free (it is not, or the load model is off)");
      }
      const Vector7d q_after = legs[2].q.back();
      double total = 0.0;
      for (const arm_angle::Path& leg : legs) {
        total += legDuration(leg);
      }
      std::cout << "posture: up " << o.posture_lift * 1e3 << " mm, arm angle " << psi_before / deg << " -> "
                << psi_target / deg << " deg, down (" << total << " s), elbow moves "
                << (arm_angle::frames(q_after)[3].translation() - arm_angle::frames(q_before)[3].translation()).norm() * 1e3
                << " mm; joints (deg):" << std::endl;
      for (int i = 0; i < 7; ++i) {
        std::printf("  %d  %+8.2f -> %+8.2f\n", i + 1, q_before(i) / deg, q_after(i) / deg);
      }
      std::cout << "WARNING: the tip goes up " << o.posture_lift * 1e3 << " mm and the elbow turns (keep its path "
                   "clear). Keep the user stop at hand. Press Enter to start the posture move."
                << std::endl;
      if (!o.yes) {
        std::cin.ignore();
      }
      followLegs(legs, 90, {"up", "turn", "down"});
      const franka::RobotState after = robot.readOnce();
      const Eigen::Affine3d tip_after = tcpState(after);
      const Eigen::Matrix<double, 6, 1> moved = arm_angle::poseError(tip_after, tip_before);
      std::cout << "posture: arm angle now " << psiOf(Eigen::Map<const Vector7d>(after.q.data())) / deg
                << " deg; reported tip moved " << moved.head<3>().norm() * 1e3 << " mm (z "
                << (tip_after.translation().z() - tip_before.translation().z()) * 1e3 << "), "
                << moved.tail<3>().norm() / deg << " deg" << std::endl;
      if (moved.head<3>().norm() > 0.002 || moved.tail<3>().norm() > 0.5 * deg) {
        fail("the reported tip moved more than 2 mm / 0.5 deg in the posture move (it should stay put)");
      }
    }

    const franka::RobotState start_state = robot.readOnce();
    const Eigen::Affine3d start = tcpState(start_state);
    const Eigen::Vector3d start_p = start.translation();
    const Eigen::Matrix3d start_rotation = start.linear();
    const Vector7d start_q = Eigen::Map<const Vector7d>(start_state.q.data());
    // Panda joint limits. Robot 2026-11-05: a start with joint 6 at 3.75 rad (its limit) and joint 5 at
    // -2.48 rad (hand turned to yaw +114 deg instead of the equivalent -66) flipped the model's force error
    // to ~8 N down and the tip fell into the speed guard during the approach.
    const Vector7d q_min = (Vector7d() << -2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973).finished();
    const Vector7d q_max = (Vector7d() << 2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973).finished();
    for (int i = 0; i < 7; ++i) {
      if (start_q(i) < q_min(i) + 0.15 || start_q(i) > q_max(i) - 0.15) {
        fail("joint " + std::to_string(i + 1) + " at " + std::to_string(start_q(i)) + " rad, within 0.15 rad of its limit [" +
             std::to_string(q_min(i)) + ", " + std::to_string(q_max(i)) + "]: turn the hand the other way (the hexagon "
             "repeats every 60 deg) or move the arm");
      }
    }
    std::cout << "TCP at start: " << start_p.transpose() << std::endl;
    const double start_tilt =
        std::acos(std::clamp(-start_rotation.col(2).z(), -1.0, 1.0)) * 180.0 / M_PI;
    std::cout << "peg axis tilt from vertical at start: " << start_tilt << " deg" << std::endl;
    double max_compute_us = 0.0;

    double time = 0.0;
    // tilt-slide: built before the robot moves (it checks its options).
    if (tilt_mode) {
      tilt = std::make_unique<tilt_slide::TiltSlide>(o.tilt, start_p, start_rotation);
    }
    if (spiral_mode) {  // built before the robot moves (it checks the real start)
      spiral = std::make_unique<spiral_search::SpiralSearch>(o.spiral, start_p, start_rotation);
    }
    Eigen::Vector3d last_p = start_p;
    Eigen::Matrix3d last_rotation = start_rotation;
    int tilt_phase = 0;
    int tilt_line = 0;
    bool tilt_finished = false;
    const double psi_start = psiOf(start_q);
    double last_psi = psi_start;
    Vector6d spiral_k_live = o.stiffness;  // the spiral's gains, slewing towards the phase's set (Options::spiral_search_k_xy ...)
    double spiral_zeta_live = o.damping_ratio;

    auto callback = [&](const franka::RobotState& state, franka::Duration period) -> franka::Torques {
      const double dt = period.toSec();
      time += dt;

      const std::array<double, 7> coriolis_array = model.coriolis(state);
      const std::array<double, 49> mass_array = model.mass(state);
      const Eigen::Map<const Vector7d> coriolis(coriolis_array.data());
      const Eigen::Map<const Matrix7d> mass(mass_array.data());
      const arm_angle::Matrix67d jacobian = jacState(state);
      const Eigen::Map<const Vector7d> q(state.q.data());
      const Eigen::Map<const Vector7d> dq(state.dq.data());
      const Eigen::Affine3d transform = tcpState(state);
      const Eigen::Vector3d p = transform.translation();
      last_p = p;
      result_end = p;
      last_rotation = transform.linear();
      const Vector6d twist = jacobian * dq;
      const double psi = psiOf(Vector7d(q));
      last_psi = psi;

      // Target pose, velocity and press from the tilt-slide or spiral search.
      Eigen::Vector3d p_d;
      Eigen::Matrix3d rotation_d;
      Vector6d twist_d = Vector6d::Zero();
      Vector6d stiffness_now = o.stiffness;
      double damping_ratio_now = o.damping_ratio;
      double force = 0.0;  // N along base -z
      const auto compute_start = std::chrono::steady_clock::now();
      if (tilt_mode) {
        const tilt_slide::Command command = tilt->step(dt, p, transform.linear(), twist, ownWrench(state)(2));
        p_d = command.p_d;
        rotation_d = command.rotation_d;
        twist_d = command.twist_d;
        force = command.force;
        tilt_phase = command.phase;
        tilt_line = command.line;
        tilt_finished = command.finished;
      } else {
        const tilt_slide::Command command = spiral->step(dt, p, transform.linear(), twist, ownWrench(state)(2));
        p_d = command.p_d;
        rotation_d = command.rotation_d;
        twist_d = command.twist_d;
        force = command.force;
        tilt_phase = command.phase;
        tilt_line = command.line;
        tilt_finished = command.finished;
        Vector6d k_want = o.stiffness;
        double zeta_want = o.damping_ratio;
        if (command.phase == tilt_slide::kHold) {
          k_want << o.spiral_hold_k_xy, o.spiral_hold_k_xy, o.spiral_hold_k_z, o.spiral_hold_k_tilt, o.spiral_hold_k_tilt,
              o.stiffness(5);
          zeta_want = o.spiral_hold_zeta;
        } else if (command.phase == tilt_slide::kPress || command.phase == tilt_slide::kSpiral) {
          k_want << o.spiral_search_k_xy, o.spiral_search_k_xy, o.spiral_search_k_z, o.spiral_search_k_tilt,
              o.spiral_search_k_tilt, o.stiffness(5);
          zeta_want = o.spiral_search_zeta;
        }
        for (int i = 0; i < 6; ++i) {
          const double k_step = o.stiffness(i) * dt / o.spiral_gain_ramp;
          spiral_k_live(i) = std::clamp(k_want(i), spiral_k_live(i) - k_step, spiral_k_live(i) + k_step);
        }
        const double zeta_step = dt / o.spiral_gain_ramp;
        spiral_zeta_live = std::clamp(zeta_want, spiral_zeta_live - zeta_step, spiral_zeta_live + zeta_step);
        stiffness_now = spiral_k_live;
        damping_ratio_now = spiral_zeta_live;
      }

      // Safety limits on the tracking error and the descent.
      if ((p - p_d).head<2>().norm() > o.max_lateral_error) {
        fail("lateral tracking error above max_lateral_error");
      }
      if (p.z() < start_p.z() - o.max_descent) {
        fail("tip below the start height by more than --max-descent");
      }

      // Pose error (current minus desired).
      Vector6d error;
      error.head<3>() = p - p_d;
      Eigen::Quaterniond orientation(transform.linear());
      const Eigen::Quaterniond orientation_d(rotation_d);
      if (orientation_d.coeffs().dot(orientation.coeffs()) < 0.0) {
        orientation.coeffs() = -orientation.coeffs();
      }
      const Eigen::Quaterniond error_quaternion(orientation.inverse() * orientation_d);
      error.tail<3>() << error_quaternion.x(), error_quaternion.y(), error_quaternion.z();
      error.tail<3>() = -transform.linear() * error.tail<3>();

      const Matrix7d mass_inverse = mass.ldlt().solve(Matrix7d::Identity());
      Matrix6d task_inertia_inverse = jacobian * mass_inverse * jacobian.transpose();
      task_inertia_inverse = 0.5 * (task_inertia_inverse + task_inertia_inverse.transpose());
      const Eigen::LDLT<Matrix6d> task_inertia_ldlt(task_inertia_inverse);
      if (task_inertia_ldlt.info() != Eigen::Success || !task_inertia_ldlt.isPositive()) {
        fail("task inertia not positive definite (near a singularity)");
      }
      const Matrix6d task_inertia = task_inertia_ldlt.solve(Matrix6d::Identity());
      if (twist.head<3>().norm() > o.max_tip_speed) {
        fail("tip speed " + std::to_string(twist.head<3>().norm()) + " m/s above --max-tip-speed");
      }
      const bool upright_rot = tilt_mode && o.max_upright_rot_speed > 0.0 && tilt_phase == tilt_slide::kUpright;
      const double rot_limit = upright_rot ? std::max(o.max_rot_speed, o.max_upright_rot_speed) : o.max_rot_speed;
      if (twist.tail<3>().norm() > rot_limit) {
        fail("rotation speed " + std::to_string(twist.tail<3>().norm()) + " rad/s above " +
             (upright_rot ? "--max-upright-rot-speed" : "--max-rot-speed"));
      }
      if (dq.cwiseAbs().maxCoeff() > o.max_joint_speed) {
        fail("joint speed " + std::to_string(dq.cwiseAbs().maxCoeff()) + " rad/s above --max-joint-speed");
      }

      // The impedance at the tip, and the press.
      const Vector6d twist_error = twist - twist_d;
      Vector6d scaled = error;
      scaled.tail<3>() *= 2.0;
      const double modal_ratio = spiral_mode ? damping_ratio_now : o.modal_damping;
      Vector6d wrench = -stiffness_now.cwiseProduct(scaled);
      if (modal_ratio > 0.0) {
        wrench -= modalDamping(task_inertia, stiffness_now, modal_ratio) * twist_error;
      } else {
        const Vector6d damping =
            2.0 * damping_ratio_now * (stiffness_now.cwiseProduct(task_inertia.diagonal())).array().sqrt();
        wrench -= damping.cwiseProduct(twist_error);
      }
      wrench(2) -= force;

      Vector7d tau_d = jacobian.transpose() * wrench + coriolis;
      const Eigen::Matrix<double, 7, 6> jacobian_bar = mass_inverse * jacobian.transpose() * task_inertia;
      const Matrix7d nullspace = Matrix7d::Identity() - jacobian.transpose() * jacobian_bar.transpose();
      // Null space: towards the start joint angles (with --posture arm-angle: the posture moved to).
      tau_d += nullspace * (joint_gain.cwiseProduct(start_q - q) - joint_damping.cwiseProduct(dq));

      if (log_count >= log.size()) {
        fail("log buffer full (" + std::to_string(log.size()) + " samples): the run outlasted its planned time");
      }
      {
        Sample sample{};
        sample.time = time;
        sample.unix_time = unixNow();
        sample.phase = tilt_phase;
        sample.segment = tilt_line;
        sample.psi = psi;
        sample.psi_d = psi_target;
        sample.press = force;
        sample.q = state.q;
        sample.dq = state.dq;
        sample.tau_J = state.tau_J;
        Eigen::Map<Vector7d>(sample.tau_d.data()) = tau_d;
        Eigen::Map<Eigen::Vector3d>(sample.p.data()) = p;
        Eigen::Map<Eigen::Vector3d>(sample.r.data()) =
            vectorFromRotation(transform.linear() * start_rotation.transpose());
        Eigen::Map<Eigen::Vector3d>(sample.p_d.data()) = p_d;
        Eigen::Map<Eigen::Vector3d>(sample.r_d.data()) =
            vectorFromRotation(rotation_d * start_rotation.transpose());
        Eigen::Map<Vector6d>(sample.f_ext.data()) = ownWrench(state);
        log[log_count++] = sample;
      }

      std::array<double, 7> tau_array{};
      Eigen::Map<Vector7d>(tau_array.data()) = tau_d;
      max_compute_us = std::max(max_compute_us, std::chrono::duration<double, std::micro>(
                                                    std::chrono::steady_clock::now() - compute_start).count());
      if (tilt_finished) {
        return franka::MotionFinished(franka::Torques(tau_array));
      }
      return tau_array;
    };

    std::cout << "WARNING: the robot will move. Keep the user stop at hand. "
              << (o.yes ? "Starting (--yes)." : "Press Enter to start.") << std::endl;
    if (!o.yes) {
      std::cin.ignore();
    }
    stage = "run";
    result_start = result_end = start_p;
    robot.control(callback, true, o.cutoff_hz);
    if ((tilt_mode && want_merged_release && tilt) || (spiral_mode && want_merged_release && spiral)) {
      bool tilt_inserted = spiral && spiral->outcome() == tilt_slide::kInserted;
      for (int oc : tilt ? tilt->outcomes() : std::vector<int>{}) {
        if (oc == tilt_slide::kInserted) {
          tilt_inserted = true;
          break;
        }
      }
      if (tilt_inserted) {
        std::ostringstream rel_extra;
        rel_extra.precision(10);
        doReleaseAndLift(rel_extra);
        g_result_extra += rel_extra.str();
      }
    }
    stage = "done";
    std::cout << "max control computation " << max_compute_us << " us per 1 ms cycle" << std::endl;
    std::cout << "arm angle: start " << psi_start / deg << " deg, end " << last_psi / deg << " deg"
              << (hold_psi ? " (moved to " + std::to_string(psi_target / deg) + " before the run)" : std::string()) << std::endl;
    if (spiral_mode) {
      const Eigen::Vector2d off = last_p.head<2>() - spiral->expectedHole();
      std::cout << "spiral: " << tilt_slide::outcomeName(spiral->outcome())
                << (spiral->outcome() == tilt_slide::kInserted ? " after " + std::to_string(spiral->insertTime()) + " s" : "")
                << " (board contact after " << spiral->contactTime() << " s, first capture after "
                << spiral->firstCaptureTime() << " s); captures " << spiral->captures() << ", stalls " << spiral->stalls()
                << ", lost " << spiral->losts() << ", passes " << spiral->passes() << ", wiggles " << spiral->wiggles()
                << " (amplitude target " << spiral->wiggleAmplitude() * 180.0 / M_PI << " deg); radius reached "
                << spiral->radiusReached() * 1e3 << " mm, mean lag " << spiral->meanLag() * 1e3
                << " mm, friction compensation (" << spiral->comp().x() * 1e3 << " along, " << spiral->comp().y() * 1e3
                << " inward) mm; yaw peak " << spiral->yawPeakOffset() * 180.0 / M_PI << " deg; bias press "
                << spiral->bias() << " N; board " << spiral->boardShift() * 1e3 << " mm above the expected; buzzes "
                << spiral->buzzes() << " (press cap " << spiral->buzzCap() << ", hold cap " << spiral->holdCap()
                << ", peak tilt-rate RMS " << spiral->buzzRmsPeak() << " rad/s)" << std::endl;
      std::cout << "end: tip " << (spiral->boardAt(last_p.head<2>()) - last_p.z()) * 1e3 << " mm below the board, "
                << off.norm() * 1e3 << " mm from the expected hole" << (spiral->held()
                    ? "; last capture at (" + std::to_string(spiral->holdXy().x() * 1e3) + ", " +
                          std::to_string(spiral->holdXy().y() * 1e3) + ") mm"
                    : std::string()) << std::endl;
    } else if (tilt_mode) {
      std::cout << "tilt-slide lines:";
      for (int outcome : tilt->outcomes()) {
        std::cout << " " << tilt_slide::outcomeName(outcome);
      }
      std::cout << std::endl << "end: tip " << (tilt->boardTipZ() - last_p.z()) * 1e3
                << " mm below the board top (last line), peg axis "
                << std::acos(std::clamp(-last_rotation.col(2).z(), -1.0, 1.0)) * 180.0 / M_PI
                << " deg from vertical, tilt correction " << tilt->tiltCorrection() * 180.0 / M_PI
                << " deg, yaw target " << tilt->yawTarget() * 180.0 / M_PI << " deg, wiggles " << tilt->wiggles()
                << ", located searches " << tilt->locates() << " (missed: " << tilt->unlocates() << ")"
                << ", yaw sweeps " << tilt->sweeps() << ", retries (last hold) " << tilt->retries() << ", bias press "
                << tilt->bias() << " N" << std::endl;
    }
    writeLog(log_path, log, log_count);
    writeResult(result_path, tilt.get(), stage, "", result_start, result_end, spiral.get());
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << std::endl;
    writeLog(log_path, log, log_count);
    writeResult(result_path, tilt.get(), stage, ex.what(), result_start, result_end, spiral.get());
    return 1;
  }
  return 0;
}
