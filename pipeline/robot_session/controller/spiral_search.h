// Spiral search: the classic blind baseline of peg_board_env/path_yaw/spiral.py (2026-12-21) as a state machine.
// Plain C++/Eigen (no libfranka): peg_search.cpp runs it in the 1 kHz loop (`peg_search spiral`), spiral_search_test.cpp
// against a toy plant. Same Command as tilt_slide.h and its Phase numbers, so the 1 kHz log reads the same.
//
// The simulation's spiral (SpiralSearch.control), kept here line for line where the robot allows it:
//   - the peg stays upright at the believed hole yaw, its tip over the believed hole centre (hole_xy);
//   - descend: the z target goes down at descend_speed to `press` / k_z below the board; the board is met once the tip
//     has stopped (contact_speed) for contact_s within board_window above the board expected there;
//   - spiral: an Archimedean spiral r = b theta about the centre (b = pitch / 2 pi), constant arc speed `speed`, the
//     angular rate capped at max_rate; out to `radius`, back in to the centre, out again, ... (no jumps), each pass at
//     the next yaw offset: 0, +yaw_step, -yaw_step, 0, ...;
//   - the press: the z target `press` x press_scale / k_z below the tip (no lower than that below the contact), plus a
//     feed-forward of feed_forward x press_scale, both scaled down to 0 at press_max_speed down;
//   - friction compensation: the tip lags the target along the path and inward on the curve; the target leads the
//     path point by an offset in the path's frame (along, inward), each integrating its tracking error at comp_gain,
//     within +-comp_max;
//   - capture: the tip `drop` below its highest point of the last drop_window (a local drop: the board's tilt changes
//     the height under a spiral, a drop does not), or guard_depth below the contact height;
//   - the insertion hold (the tilt search's): the xy and z targets on the tip (the hole's walls guide the peg), the yaw
//     on the measured yaw, hold_force down scaled to 0 at hold_max_speed down, none below press_stop_depth; a hold
//     that has not gone stall_progress deeper for wiggle_after_s wiggles the yaw (wiggle_amp_deg at wiggle_hz); for
//     stall_s: back to the spiral where it stopped ("stalled"); the tip back above the contact height (less half the
//     drop): back to the spiral ("lost").
//   - inserted: the tip insert_depth below the board (any phase from the descent on); timeout s after the descent
//     started: "timeout".
// What the robot needs besides (each a guard or a measurement the simulation does not need):
//   - tare: 1 s still in the air, the force estimate's z then cancelled by a bias press (as tilt_slide.h);
//   - the start's tilt from upright (the peg axis straight down at the start yaw) turned out at tilt_rate before the
//     descent (max_start_tilt: level first); a move in the air to over hole_xy;
//   - press: after the contact the feed-forward ramps in over press_ramp, then settle s still; the contact height is
//     taken again then (a friction stall in the air within board_window would otherwise be the reference);
//   - a board higher than expected (2026-12-21, the board height model extrapolated from one run 1.3-1.8 mm low at the
//     far holes): a stop up to board_window_high above it is the board too once the force estimate presses at least
//     contact_force (a friction stall in the air reads ~0 there, the descent's free motion 2-3 N, a board contact 8-11
//     N); the expected board is then shifted to the contact (boardShift: the insertion depth, the end height and the
//     result's plane are the touched board's);
//   - fall: a tip fall_depth below the expected board in the descent is the peg going straight into the hole (the
//     simulation's guard_depth below the true board: the expected one is off by up to ~0.6 mm on the robot);
//   - the contact height follows the given board plane's slope over the spiral (the robot reads the flat board tilted
//     by up to ~20 um/mm; 60 um at 3 mm);
//   - yaw against joint 7's stiction (~0.85 Nm; at the pipeline's 30 Nm/rad the simulation's 0.67 deg passes and 0.5 deg
//     wiggle would be 0.35 / 0.26 Nm and not turn the peg): closed loop on the measured yaw. A pass's offset: the target
//     leads the offset by an integral of the error (yaw_gain), within yaw_torque / k_yaw, until the measured yaw is
//     within yaw_tol_deg of it; once it crosses it, the target snaps to the measured yaw (no torque). The wiggle: the
//     target circles a centre that follows the measured yaw (1 s), its amplitude adapted once per cycle so that the
//     measured yaw swings wiggle_amp_deg, between wiggle_amp_deg and wiggle_amp_deg + yaw_breakaway / k_yaw;
//   - hold_level (off: the simulation's fixed upright): the tilt search's hold tilt integrator against wrist stiction;
//   - release: the feed-forward ramps out over release_time; not inserted and lift_at_end: up to the start height with
//     the lift feed-forward (tilt_slide.h's: the z spring alone sticks), which must follow within lift_timeout;
//   - moves in the air throw once the target leads the tip sideways by max_move_force / lateral_stiffness; a descent
//     whose tip hangs above the board window for descent_stall_time with the target at its floor throws; the descending
//     target leads the tip by at most descent_max_lead (a tip held up by friction in the air must not be pulled down
//     onto the board by the whole lag).

#pragma once

#include <algorithm>
#include <cmath>
#include <deque>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

#include "tilt_slide.h"

namespace spiral_search {

using tilt_slide::Command;
using tilt_slide::Vector6d;

struct Config {
  // The search (path_yaw/spiral.py SpiralConfig; the tuned values come from the pipeline).
  double speed = 0.005;   // m/s along the spiral
  double pitch = -1.0;    // m between turns (pitch_factor x the hole's smallest radial gap); must be set
  double radius = -1.0;   // m, the spiral's (radius_factor x the told hole error); must be set
  double press = 6.0;     // N over the z stiffness
  double feed_forward = 5.0;  // N down
  double press_scale = 1.0;   // the search's press and feed-forward x this (the hold always presses fully)
  double max_rate = 2.0 * M_PI;  // rad/s
  double yaw_step_deg = 0.67;    // each pass's yaw offset: 0, +, -, ... (2/3 x the told 1 deg peg yaw error)
  double timeout = 60.0;  // s from the descent's start (the simulation's episode)
  // The start: the tip within `approach` above the board, over the expected hole (has_hole_xy: at hole_xy).
  double approach = -1.0;  // m; must be set
  bool has_hole_xy = false;
  Eigen::Vector2d hole_xy = Eigen::Vector2d::Zero();
  // The board: a plane (has_board_plane: through plane_point with slope dz/dx, dz/dy) or a flat board at board_z.
  bool has_board_plane = false;
  Eigen::Vector3d plane_point = Eigen::Vector3d::Zero();
  Eigen::Vector2d plane_slope = Eigen::Vector2d::Zero();
  double board_z = std::nan("");
  double move_speed = 0.01;      // m/s, moves and lifts in the air
  double max_target_speed = 0.05;  // m/s, the target's rate limit elsewhere (phase switches)
  double descend_speed = 0.005;  // m/s
  double board_window = 0.0015;  // m above the expected board: a stop there is the board (vision / model ~0.6 mm off)
  double board_window_high = 0.004;  // m above it: a stop pressing at least contact_force is the board
  double contact_force = 5.0;        // N, the force estimate's press (tared)
  double contact_speed = 0.001;  // m/s: stopped
  double contact_speed_filter = 0.05;  // s, the tip's z speed low-pass
  double contact_s = 0.2;        // s stopped
  double fall_depth = 0.0015;    // m below the expected board in the descent: straight into the hole
  double descent_max_lead = 0.006;  // m: the descending target at most this below the tip (joint friction in the air)
  double descent_stall_time = 3.0;  // s
  double descent_stall_progress = 0.0005;  // m
  double press_ramp = 0.3;  // s
  double settle = 0.2;      // s
  // Capture.
  double drop = 3.0e-4;         // m below the highest tip of the last drop_window
  double drop_window = 0.5;     // s
  double guard_depth = 5.0e-4;  // m below the contact height
  // The hold.
  double hold_force = 12.0;  // N
  double hold_max_speed = 0.025;   // m/s down: the hold's force scaled to 0 there
  double press_max_speed = 0.015;  // m/s down: the search's press scaled to 0 there
  double press_stop_depth = 0.018;  // m below the contact: no hold force
  double stall_s = 3.0;
  double stall_progress = 3.0e-4;  // m
  double wiggle_after_s = 1.0;
  double wiggle_amp_deg = 0.5;
  double wiggle_hz = 2.0;
  // Robot only (2026-12-21, round_c0p2mm): the hold's force ramps from the search's feed-forward to hold_force over
  // hold_ramp (tilt_slide.h's hold; the simulation steps to it).
  double hold_ramp = 0.5;  // s
  // Robot only, the buzz guard (2026-12-21, round_c0p2mm at 11 N: the wrist rang at ~37 Hz on the board and in the hole
  // mouth into peg_search's 0.3 rad/s rotation guard; the tilt search's 3-12 N never did at these poses). The tip's
  // tilt rate (base x, y; not the yaw the search turns), high-passed at buzz_lp and its RMS over buzz_window: above
  // buzz_rms (quiet contact <= 0.010 rad/s, the buzzes 0.06-0.15) the press and the hold's force drop to buzz_drop of
  // their own at once, stay there buzz_hold, then come back over buzz_recover up to a cap; each buzz lowers the cap by
  // buzz_cap_step (not below buzz_min_cap), so the search goes on at the highest press that stays quiet. The search
  // (press and spiral) and the hold keep caps of their own (l_shape 2026-12-21: the spiral's buzzes capped the hold at
  // 4 N, and the peg crept in at 0.05 mm/s). 0: off.
  double buzz_rms = 0.02;  // rad/s
  double buzz_lp = 0.01;   // s
  double buzz_window = 0.03;  // s
  double buzz_drop = 0.3;
  double buzz_hold = 0.3;     // s
  double buzz_recover = 1.0;  // s from buzz_drop back to 1
  double buzz_cap_step = 0.8;
  double buzz_min_cap = 0.3;
  // Friction compensation.
  double comp_gain = 3.0;  // 1/s
  double comp_max = 0.006;  // m
  // Yaw on the robot (closed loop on the measured yaw).
  double yaw_stiffness = -1.0;  // Nm/rad, the impedance's about z (peg_search: from --stiffness); must be set
  double yaw_breakaway = 0.85;  // Nm, joint 7's stiction (robot)
  double yaw_torque = 1.5;      // Nm: a pass's target leads its offset by at most this / yaw_stiffness
  double yaw_gain = 4.0;        // 1/s
  double yaw_tol_deg = 0.15;
  double yaw_rate_deg = 6.0;    // deg/s of a pass's target
  double wiggle_adapt = 0.5;    // the amplitude's per-cycle correction exponent
  // Robot only, the wiggle's slip brake (2026-12-21): the first wiggle leads the yaw by up to the breakaway's 0.17 rad
  // (10 deg at 2 Hz: the target moves at up to ~2 rad/s); once joint 7 broke free it whipped to 0.19-0.33 rad/s, into
  // peg_search's 0.3 rad/s rotation guard (1 hold in 3). Above wiggle_max_rate (the measured yaw rate, low-passed at
  // yaw_rate_filter) the target stops leading the yaw in the way it turns: no spring drives the slip. 0: off.
  double wiggle_max_rate = 0.15;   // rad/s
  double yaw_rate_filter = 0.003;  // s
  // Hold tilt: off = the simulation's fixed upright; on = tilt_slide.h's hold integrator.
  bool hold_level = false;
  double hold_tilt_gain = 2.0;  // 1/s
  double hold_tilt_limit = 0.035;  // rad
  double hold_tilt_deadband = 0.0026;  // rad
  double hold_tilt_freeze_speed = 0.002;  // m/s down
  double tilt_rate = 0.1;  // rad/s, the start's tilt (and a hold_level correction) turned out
  double max_start_tilt = 0.035;  // rad
  double insert_depth = 0.015;  // m below the board
  // Tare and bias press (as tilt_slide.h).
  double force_sign = 0.0;  // must be +-1
  double max_bias = 8.0;    // N
  // End.
  double release_time = 0.3;
  bool lift_at_end = false;
  double lift_tolerance = 0.005;
  double lift_timeout = 5.0;
  double lift_force = 8.0;  // N
  double lift_ff_start = 0.0005, lift_ff_full = 0.0015, lift_ff_max_speed = 0.02, lift_ff_slew = 40.0;
  double lateral_stiffness = 3000.0;  // N/m (peg_search: from --stiffness)
  double max_move_force = 18.0;       // N
  double z_stiffness = -1.0;          // N/m (peg_search: from --stiffness); must be set
};

class SpiralSearch {
 public:
  SpiralSearch(const Config& config, const Eigen::Vector3d& start_p, const Eigen::Matrix3d& start_rotation)
      : c_(config),
        start_p_(start_p),
        upright_(Eigen::Quaterniond::FromTwoVectors(start_rotation.col(2), -Eigen::Vector3d::UnitZ()).toRotationMatrix() *
                 start_rotation) {
    if (!(c_.speed > 0.0 && c_.speed <= 0.02) || !(c_.pitch > 0.0 && c_.pitch <= 0.005) ||
        !(c_.radius > 0.0 && c_.radius <= 0.01) || c_.radius < c_.pitch) {
      throw std::runtime_error("spiral: speed in (0, 20] mm/s, pitch in (0, 5] mm, radius in [pitch, 10] mm "
                               "(--spiral-speed, --spiral-pitch, --spiral-radius)");
    }
    if (c_.press < 0.0 || c_.press > 15.0 || c_.feed_forward < 0.0 || c_.feed_forward > 15.0 || c_.press_scale < 0.0 ||
        c_.press_scale > 1.5 || !(c_.hold_force >= 0.0 && c_.hold_force <= 15.0)) {
      throw std::runtime_error("spiral: press and feed-forward in [0, 15] N, press scale in [0, 1.5], hold force in "
                               "[0, 15] N");
    }
    if (!(c_.hold_ramp > 0.0 && c_.hold_ramp <= 5.0) || !(c_.buzz_rms >= 0.0) || !(c_.buzz_lp > 0.0) ||
        !(c_.buzz_window > 0.0) || !(c_.buzz_drop > 0.0 && c_.buzz_drop <= 1.0) || !(c_.buzz_hold >= 0.0) ||
        !(c_.buzz_recover > 0.0) || !(c_.buzz_cap_step > 0.0 && c_.buzz_cap_step <= 1.0) ||
        !(c_.buzz_min_cap >= c_.buzz_drop && c_.buzz_min_cap <= 1.0)) {
      throw std::runtime_error("spiral: hold ramp in (0, 5] s; buzz: rms >= 0, filters > 0, drop in (0, 1], cap step in "
                               "(0, 1], min cap in [drop, 1]");
    }
    if (!(c_.z_stiffness > 0.0) || !(c_.yaw_stiffness > 0.0) || !(c_.lateral_stiffness > 0.0)) {
      throw std::runtime_error("spiral: z, yaw and lateral stiffness must be set (peg_search sets them from --stiffness)");
    }
    if (std::abs(c_.force_sign) != 1.0) {
      throw std::runtime_error("spiral: --force-sign must be +1 or -1 (peg_search force-sign)");
    }
    if (!c_.has_board_plane && !std::isfinite(c_.board_z)) {
      throw std::runtime_error("spiral: needs the board: --board-plane or --board-z");
    }
    if (c_.has_board_plane && std::atan(c_.plane_slope.norm()) > 2.0 * M_PI / 180.0) {
      throw std::runtime_error("spiral: the --board-plane is more than 2 deg off level");
    }
    if (!(c_.timeout > 0.0) || !(c_.drop > 0.0) || !(c_.drop_window > 0.0) || !(c_.guard_depth > 0.0) ||
        !(c_.fall_depth >= c_.guard_depth) || !(c_.board_window > 0.0) || !(c_.board_window_high >= c_.board_window) ||
        !(c_.contact_force > 0.0) || !(c_.stall_s > 0.0) ||
        !(c_.stall_progress > 0.0) || !(c_.wiggle_after_s > 0.0) || c_.wiggle_amp_deg < 0.0 || c_.wiggle_amp_deg > 2.0 ||
        !(c_.wiggle_hz > 0.0 && c_.wiggle_hz <= 5.0) || c_.comp_gain < 0.0 || c_.comp_max < 0.0 || c_.comp_max > 0.01 ||
        !(c_.insert_depth > c_.guard_depth) || !(c_.descent_max_lead > c_.press / c_.z_stiffness) || c_.yaw_step_deg < 0.0 || c_.yaw_step_deg > 3.0) {
      throw std::runtime_error("spiral: positive timeout, drop, window, guard and stall settings, fall depth >= guard "
                               "depth, wiggle amplitude in [0, 2] deg and frequency in (0, 5] Hz, compensation gain >= 0 "
                               "and max in [0, 10] mm, insert depth above the guard depth, descent max lead above press / k_z, yaw step "
                               "in [0, 3] deg");
    }
    if (!(c_.yaw_breakaway >= 0.0) || !(c_.yaw_torque > 0.0) || c_.yaw_torque > 3.0 || c_.yaw_gain < 0.0 ||
        !(c_.yaw_tol_deg > 0.0) || !(c_.yaw_rate_deg > 0.0 && c_.yaw_rate_deg <= 20.0) || c_.wiggle_adapt < 0.0 ||
        c_.wiggle_adapt > 1.0 || c_.wiggle_max_rate < 0.0 || !(c_.yaw_rate_filter > 0.0)) {
      throw std::runtime_error("spiral: yaw breakaway >= 0, yaw torque in (0, 3] Nm, gain >= 0, positive tolerance, "
                               "yaw rate in (0, 20] deg/s, wiggle adaptation in [0, 1]");
    }
    if (!(c_.approach > 0.0)) {
      throw std::runtime_error("spiral: --approach must be set (the tip's start above the board, at most)");
    }
    centre_ = c_.has_hole_xy ? c_.hole_xy : Eigen::Vector2d(start_p_.head<2>());
    const double above = start_p_.z() - boardAt(start_p_.head<2>());
    if (above > c_.approach + 1e-9 || above < 0.0005) {
      throw std::runtime_error("spiral: the tip starts " + std::to_string(above * 1e3) +
                               " mm above the board: must be in [0.5 mm, --approach]");
    }
    // pipeline insert: the board touches leave the tip over the last touch point, 22 mm beside the hole.
    if ((centre_ - start_p_.head<2>()).norm() > 0.04) {
      throw std::runtime_error("spiral: the expected hole is more than 40 mm from the start tip");
    }
    const Eigen::AngleAxisd start_tilt(start_rotation * upright_.transpose());
    if (start_tilt.angle() > c_.max_start_tilt) {
      throw std::runtime_error("spiral: the peg axis is " + std::to_string(start_tilt.angle() * 180.0 / M_PI) +
                               " deg from vertical at start, above max_start_tilt: level it first");
    }
    tilt_correction_ = start_tilt.angle() * start_tilt.axis();
    b_ = c_.pitch / (2.0 * M_PI);
    theta_max_ = c_.radius / b_;
    p_d_ = goal_ = start_p_;
    desired_ = centre_;
    ref_xy_ = centre_;
    ref_ = boardAt(centre_);
    phase_ = tilt_slide::kTare;
  }

  // f_ext_z: the force estimate's z (any sign convention: only its mean at rest is used, times force_sign);
  // twist: the TCP twist J dq (base frame).
  Command step(double dt, const Eigen::Vector3d& p, const Eigen::Matrix3d& rotation, const Vector6d& twist,
               double f_ext_z) {
    using namespace tilt_slide;
    time_ += dt;
    phase_time_ += dt;
    tip_vz_ += (twist(2) - tip_vz_) * std::min(1.0, dt / c_.contact_speed_filter);
    Eigen::Vector3d tilt_now;
    double yaw_now;
    measure(rotation, &tilt_now, &yaw_now);
    if (yaw_rate_init_) {
      yaw_rate_ += ((yaw_now - yaw_now_) / dt - yaw_rate_) * std::min(1.0, dt / c_.yaw_rate_filter);
    }
    yaw_rate_init_ = true;
    yaw_now_ = yaw_now;
    const double board_tip = boardAt(p.head<2>());
    const double full = c_.press / c_.z_stiffness;
    const double full_s = full * c_.press_scale;
    const double slow_press = std::clamp(1.0 - std::max(-twist(2), 0.0) / c_.press_max_speed, 0.0, 1.0);
    const double slow_hold = std::clamp(1.0 - std::max(-twist(2), 0.0) / c_.hold_max_speed, 0.0, 1.0);
    buzzGuard(dt, twist.segment<2>(3));
    Vector6d twist_d = Vector6d::Zero();
    const bool searching = phase_ == kDescend || phase_ == kPress || phase_ == kSpiral || phase_ == kHold;

    // The highest tip of the last drop_window (monotonic deque), from the contact on.
    if (phase_ == kPress || phase_ == kSpiral || phase_ == kHold) {
      while (!z_max_.empty() && z_max_.back().second <= p.z()) {
        z_max_.pop_back();
      }
      z_max_.emplace_back(time_, p.z());
      while (z_max_.front().first < time_ - c_.drop_window) {
        z_max_.pop_front();
      }
    }
    if (searching && p.z() < board_tip - c_.insert_depth) {
      finish(kInserted, p);
    } else if (searching && time_ - search_start_ >= c_.timeout) {
      finish(kTimeout, p);
    }

    if (phase_ == kTare || phase_ == kMove || phase_ == kLift || phase_ == kRelease || phase_ == kDone) {
      unwindCorrection(dt);
    }
    switch (phase_) {
      case kTare: {
        goal_ = start_p_;
        yawToStart(dt);
        if (phase_time_ > 0.5) {
          tare_sum_ += f_ext_z;
          ++tare_count_;
        }
        if (phase_time_ >= 1.0) {
          bias_ = c_.force_sign * tare_sum_ / tare_count_;
          if (std::abs(bias_) > c_.max_bias) {
            throw std::runtime_error("spiral: force estimate in the air " + std::to_string(bias_) +
                                     " N along z, above max_bias (load model?)");
          }
          tared_ = true;
          bias_start_ = time_;
          enter(kMove);
        }
        break;
      }
      case kMove: {
        goal_ = Eigen::Vector3d(centre_.x(), centre_.y(), start_p_.z());
        yawToStart(dt);
        if ((p_d_ - goal_).norm() < 1e-7 && tilt_correction_.norm() == 0.0 && yaw_d_ == 0.0 &&
            time_ - bias_start_ >= bias_ramp_) {
          search_start_ = time_;
          stall_z_ = p.z();
          stall_time_ = 0.0;
          still_ = 0.0;
          enter(kDescend);
        }
        break;
      }
      case kDescend: {
        const double floor = std::max(boardAt(centre_) - full, p.z() - c_.descent_max_lead);
        goal_ = Eigen::Vector3d(centre_.x(), centre_.y(), std::max(p_d_.z() - c_.descend_speed * dt, floor));
        twist_d(2) = goal_.z() > floor ? -c_.descend_speed : 0.0;
        if (p.z() < board_tip - c_.fall_depth) {  // straight into the hole: the believed centre within the gap
          ref_ = boardAt(centre_);
          ref_xy_ = centre_;
          contacted_ = true;
          startHold(p);
          break;
        }
        const double press_now = c_.force_sign * f_ext_z - bias_;
        const bool near = p.z() < board_tip + c_.board_window ||
                          (p.z() < board_tip + c_.board_window_high && press_now >= c_.contact_force);
        still_ = near && std::abs(tip_vz_) < c_.contact_speed ? still_ + dt : 0.0;
        if (still_ >= c_.contact_s) {
          board_shift_ += p.z() - board_tip;  // the board is where the tip stopped on it
          ref_ = p.z();
          ref_xy_ = p.head<2>();
          contacted_ = true;
          contact_time_ = time_ - search_start_;
          z_max_.clear();
          enter(kPress);
          break;
        }
        // A tip hung in the air (joint friction) with the target at its floor (the press below the board, or the lead cap).
        if (goal_.z() > floor || near || p.z() < stall_z_ - c_.descent_stall_progress) {
          stall_z_ = std::min(stall_z_, p.z());
          stall_time_ = 0.0;
        } else if ((stall_time_ += dt) >= c_.descent_stall_time) {
          throw std::runtime_error("spiral: descent: the tip stalled " +
                                   std::to_string((p.z() - board_tip) * 1e3) + " mm above the expected board for " +
                                   std::to_string(c_.descent_stall_time) + " s with the target at its floor, pressing " +
                                   std::to_string(press_now) + " N (a board contact presses >= " +
                                   std::to_string(c_.contact_force) + " N within " +
                                   std::to_string(c_.board_window_high * 1e3) + " mm)");
        }
        break;
      }
      case kPress:
      case kSpiral:
      case kHold: {
        searchStep(dt, p, twist, yaw_now, tilt_now, full_s, slow_press, slow_hold, &twist_d);
        break;
      }
      case kRelease: {
        force_ = release_force_ * std::max(0.0, 1.0 - phase_time_ / c_.release_time);
        goal_ = p_d_;
        if (phase_time_ >= c_.release_time + 0.2) {
          force_ = 0.0;
          if (outcome_ != kInserted && c_.lift_at_end) {
            enter(kLift);
          } else {
            enter(kDone);
          }
        }
        break;
      }
      case kLift: {
        goal_ = Eigen::Vector3d(p_d_.x(), p_d_.y(), start_p_.z());
        if (std::abs(p_d_.z() - goal_.z()) < 1e-7) {
          if (p.z() > goal_.z() - c_.lift_tolerance) {
            enter(kDone);
          } else if ((lifted_ += dt) > c_.lift_timeout) {
            throw std::runtime_error("spiral: the tip did not follow the lift (peg stuck in the hole, or a load model "
                                     "error sags it)");
          }
        }
        break;
      }
      default:
        break;
    }

    // The target: rate-limited (moves and lifts at move_speed); the descent and the hold set it directly.
    if (phase_ == kDescend || phase_ == kHold) {
      p_d_ = goal_;
    } else {
      const double speed = (phase_ == kMove || phase_ == kLift) ? c_.move_speed : c_.max_target_speed;
      const Eigen::Vector3d d = goal_ - p_d_;
      const double max_step = speed * dt;
      p_d_ = d.norm() <= max_step ? goal_ : Eigen::Vector3d(p_d_ + d / d.norm() * max_step);
    }
    if ((phase_ == kMove || phase_ == kLift) &&
        (p_d_ - p).head<2>().norm() * c_.lateral_stiffness > c_.max_move_force) {
      throw std::runtime_error("spiral: the tip lags the move / lift target sideways by more than max_move_force / "
                               "lateral_stiffness (the peg caught on the board or in the hole)");
    }
    double lift_want = 0.0;
    if (phase_ == kLift) {
      const double lag = p_d_.z() - p.z();
      const double ramp = std::clamp((lag - c_.lift_ff_start) / (c_.lift_ff_full - c_.lift_ff_start), 0.0, 1.0);
      const double slow = std::clamp(1.0 - std::max(twist(2), 0.0) / c_.lift_ff_max_speed, 0.0, 1.0);
      lift_want = c_.lift_force * ramp * slow;
    }
    lift_ff_ += std::clamp(lift_want - lift_ff_, -c_.lift_ff_slew * dt, c_.lift_ff_slew * dt);

    Command command;
    command.p_d = p_d_;
    const double correction = tilt_correction_.norm();
    const Eigen::Matrix3d corrected = correction > 0.0
                                          ? Eigen::AngleAxisd(correction, tilt_correction_ / correction).toRotationMatrix()
                                          : Eigen::Matrix3d::Identity();
    command.rotation_d = corrected * Eigen::AngleAxisd(yaw_d_, upright_.col(2)).toRotationMatrix() * upright_;
    command.twist_d = twist_d;
    command.force = force_ + biasPress() - lift_ff_;
    command.phase = phase_;
    command.line = passes_;
    command.finished = phase_ == kDone && phase_time_ >= 1.0;
    return command;
  }

  // The run's outcome: running, inserted or timeout.
  int outcome() const { return outcome_; }
  std::vector<int> outcomes() const { return outcome_ == tilt_slide::kRunning ? std::vector<int>{} : std::vector<int>{outcome_}; }
  Eigen::Vector2d expectedHole() const { return centre_; }
  // The expected board under xy, shifted to the descent's contact once there is one.
  double boardAt(const Eigen::Vector2d& xy) const {
    return board_shift_ +
           (c_.has_board_plane ? c_.plane_point.z() + c_.plane_slope.dot(xy - c_.plane_point.head<2>()) : c_.board_z);
  }
  double boardShift() const { return board_shift_; }  // m, the touched board above the expected one
  Eigen::Vector2d planeSlope() const { return c_.has_board_plane ? c_.plane_slope : Eigen::Vector2d::Zero(); }
  bool contacted() const { return contacted_; }
  double contactZ() const { return ref_; }          // the contact height (at contactXy)
  Eigen::Vector2d contactXy() const { return ref_xy_; }
  bool held() const { return captures_ > 0; }
  Eigen::Vector2d holdXy() const { return hold_xy_; }  // the tip at the last capture
  int captures() const { return captures_; }
  int stalls() const { return stalls_; }
  int losts() const { return losts_; }
  int passes() const { return passes_; }
  int wiggles() const { return wiggles_; }
  int buzzes() const { return buzzes_; }
  int yawBrakes() const { return yaw_brakes_; }       // cycles the wiggle's slip brake held the yaw target
  double yawRate() const { return yaw_rate_; }
  double buzzCap() const { return buzz_cap_; }          // the search press's cap after the buzzes (1: none)
  double holdCap() const { return hold_cap_; }          // the hold force's
  double buzzLevel() const { return buzz_level_; }      // the drop and recovery, before the caps
  // The press (or hold force) scale now: the drop's level within this phase's cap.
  double buzzScale() const { return std::min(buzz_level_, phase_ == tilt_slide::kHold ? hold_cap_ : buzz_cap_); }
  double buzzRmsPeak() const { return buzz_rms_peak_; }  // rad/s, the largest tilt-rate RMS in contact
  double buzzRms() const { return std::sqrt(buzz_energy_); }
  double bias() const { return bias_; }
  double biasPress() const { return tared_ ? bias_ * std::min(1.0, (time_ - bias_start_) / bias_ramp_) : 0.0; }
  double meanLag() const { return lag_steps_ > 0 ? lag_sum_ / lag_steps_ : 0.0; }  // m, |path point - tip| on the spiral
  Eigen::Vector2d comp() const { return comp_; }  // m (along, inward)
  double radiusReached() const { return b_ * theta_max_reached_; }  // m, the largest spiral radius commanded
  double contactTime() const { return contact_time_; }  // s from the descent's start (NaN: none)
  double insertTime() const { return insert_time_; }    // s from the descent's start (NaN: not inserted)
  double firstCaptureTime() const { return first_capture_time_; }
  double yawTarget() const { return yaw_d_; }  // rad from the start yaw
  double yawMeasured() const { return yaw_now_; }
  double yawPeakOffset() const { return yaw_peak_; }  // rad, the largest |measured yaw| on the spiral
  double wiggleAmplitude() const { return wiggle_cmd_; }  // rad, the wiggle's adapted target amplitude
  double tiltCorrection() const { return tilt_correction_.norm(); }

 private:
  void searchStep(double dt, const Eigen::Vector3d& p, const Vector6d& twist, double yaw_now,
                  const Eigen::Vector3d& tilt_now, double full_s, double slow_press, double slow_hold,
                  Vector6d* twist_d) {
    using namespace tilt_slide;
    const double ref_here = refAt(p.head<2>());
    // Capture (the press and the spiral): a local drop, or below the contact height.
    if (phase_ == kPress || phase_ == kSpiral) {
      const double drop = z_max_.front().second - p.z();
      if (drop > c_.drop || p.z() < ref_here - c_.guard_depth) {
        startHold(p);
      }
    }
    if (phase_ == kHold) {
      const bool deep = p.z() < ref_here - c_.press_stop_depth;
      if (p.z() < best_z_ - c_.stall_progress) {
        best_z_ = p.z();
        best_time_ = time_;
      }
      const bool stalled = !deep && time_ - best_time_ >= c_.stall_s;
      const bool lost = p.z() > ref_here - 0.5 * c_.drop;
      if (stalled || lost) {
        ++(stalled ? stalls_ : losts_);
        z_max_.clear();
        z_max_.emplace_back(time_, p.z());
        wiggling_ = false;
        yaw_d_ = yaw_now;  // the pass's offset from here, without a step
        yaw_lead_ = 0.0;
        yaw_err_sign_ = 0;
        enter(kSpiral);
      } else {
        goal_ = p;  // xy and z float on the tip
        const double ramp = std::min(1.0, phase_time_ / c_.hold_ramp);
        force_ = deep ? 0.0 : (hold_start_force_ + ramp * (c_.hold_force - hold_start_force_)) * slow_hold * buzzScale();
        holdYaw(dt, yaw_now);
        if (c_.hold_level) {
          integrateTilt(dt, tilt_now, twist);
        }
        return;
      }
    }
    if (phase_ == kPress) {
      // The feed-forward ramps in at the centre; then the contact height again, pressed.
      force_ = c_.feed_forward * c_.press_scale * slow_press * buzzScale() * std::min(1.0, phase_time_ / c_.press_ramp);
      const double press_s = full_s * buzzScale();
      goal_ = Eigen::Vector3d(centre_.x(), centre_.y(), std::max(ref_here - press_s, p.z() - press_s * slow_press));
      yawToward(dt, 0.0, yaw_now);
      if (phase_time_ >= c_.press_ramp + c_.settle) {
        ref_ = p.z();
        ref_xy_ = p.head<2>();
        enter(kSpiral);
      }
      return;
    }
    // The spiral (path_yaw/spiral.py): angular rate min(arc speed / |dP/dtheta|, max_rate); out to theta_max, back in,
    // ...; each pass at the next yaw offset.
    const double r0 = b_ * theta_;
    const double rate = std::min(c_.speed / std::sqrt(r0 * r0 + b_ * b_), c_.max_rate);
    theta_ += way_ * rate * dt;
    if (theta_ >= theta_max_ && way_ > 0.0) {
      theta_ = theta_max_;
      way_ = -1.0;
      ++passes_;
    } else if (theta_ <= 0.0 && way_ < 0.0) {
      theta_ = 0.0;
      way_ = 1.0;
      ++passes_;
    }
    theta_max_reached_ = std::max(theta_max_reached_, theta_);
    const double r = b_ * theta_;
    const Eigen::Vector2d radial(std::cos(theta_), std::sin(theta_));
    Eigen::Vector2d tangent = way_ * (Eigen::Vector2d(-radial.y(), radial.x()) * theta_ + radial);
    tangent.normalize();
    const Eigen::Vector2d inward = -radial;
    const Eigen::Vector2d desired = centre_ + r * radial;
    // Friction compensation: the error between the path point the tip should be on and the tip, (along, inward).
    const Eigen::Vector2d err = desired_ - p.head<2>();
    comp_.x() = std::clamp(comp_.x() + c_.comp_gain * dt * err.dot(tangent), -c_.comp_max, c_.comp_max);
    comp_.y() = std::clamp(comp_.y() + c_.comp_gain * dt * err.dot(inward), -c_.comp_max, c_.comp_max);
    lag_sum_ += err.norm();
    ++lag_steps_;
    twist_d->head<2>() = (desired - desired_) / dt;
    desired_ = desired;
    const Eigen::Vector2d xy = desired + comp_.x() * tangent + comp_.y() * inward;
    const double press_s = full_s * buzzScale();
    goal_ = Eigen::Vector3d(xy.x(), xy.y(), std::max(ref_here - press_s, p.z() - press_s * slow_press));
    force_ = c_.feed_forward * c_.press_scale * slow_press * buzzScale();
    const int k = passes_ % 3;  // 0, +, -
    const double step = c_.yaw_step_deg * M_PI / 180.0;
    yawToward(dt, k == 1 ? step : k == 2 ? -step : 0.0, yaw_now);
    yaw_peak_ = std::max(yaw_peak_, std::abs(yaw_now));
  }

  // The contact height under xy: the contact, along the board plane's slope.
  double refAt(const Eigen::Vector2d& xy) const { return ref_ + planeSlope().dot(xy - ref_xy_); }

  void startHold(const Eigen::Vector3d& p) {
    using namespace tilt_slide;
    if (captures_ == 0) {
      first_capture_time_ = time_ - search_start_;
    }
    ++captures_;
    hold_start_force_ = std::min(force_ / std::max(buzzScale(), 1e-6), c_.hold_force);  // the press's, unscaled
    hold_xy_ = p.head<2>();
    best_z_ = p.z();
    best_time_ = time_;
    wiggling_ = false;
    yaw_d_ = yaw_now_;  // floats on the measured yaw
    enter(kHold);
  }

  void finish(int outcome, const Eigen::Vector3d& p) {
    outcome_ = outcome;
    if (outcome == tilt_slide::kInserted) {
      insert_time_ = time_ - search_start_;
    }
    release_force_ = force_;
    p_d_ = goal_ = p;  // no spring from where the target was
    wiggling_ = false;
    enter(tilt_slide::kRelease);
  }

  // A pass's yaw offset, closed loop on the measured yaw against joint 7's stiction.
  void yawToward(double dt, double offset, double yaw_now) {
    const double deg = M_PI / 180.0;
    const double err = offset - yaw_now;
    const int sign = err > 0.0 ? 1 : -1;
    if (std::abs(err) <= c_.yaw_tol_deg * deg) {
      yaw_lead_ = 0.0;  // there: the target onto the offset (within the tolerance: at most k tol of torque)
    } else if (yaw_err_sign_ != 0 && sign != yaw_err_sign_) {
      yaw_lead_ = yaw_now - offset;  // crossed it: no torque, then again from here
    } else {
      yaw_lead_ += c_.yaw_gain * err * dt;
    }
    yaw_err_sign_ = sign;
    const double cap = c_.yaw_torque / c_.yaw_stiffness;
    yaw_lead_ = std::clamp(yaw_lead_, -cap, cap);
    const double rate = c_.yaw_rate_deg * deg * dt;
    yaw_d_ += std::clamp(offset + yaw_lead_ - yaw_d_, -rate, rate);
  }

  // Back to the start yaw (in the air), at yaw_rate_deg.
  void yawToStart(double dt) {
    const double rate = c_.yaw_rate_deg * M_PI / 180.0 * dt;
    yaw_d_ -= std::clamp(yaw_d_, -rate, rate);
  }

  // The hold's yaw: on the measured yaw; stalled for wiggle_after_s, the wiggle about a centre that follows it, its
  // target amplitude adapted per cycle to a measured swing of wiggle_amp_deg.
  void holdYaw(double dt, double yaw_now) {
    const double deg = M_PI / 180.0;
    const double amp = c_.wiggle_amp_deg * deg;
    const bool want = amp > 0.0 && time_ - best_time_ >= c_.wiggle_after_s;
    if (!want) {
      wiggling_ = false;
      yaw_d_ = yaw_now;
      return;
    }
    const double cap = amp + c_.yaw_breakaway / c_.yaw_stiffness;
    if (!wiggling_) {
      wiggling_ = true;
      ++wiggles_;
      wiggle_t_ = 0.0;
      wiggle_centre_ = yaw_now;
      wiggle_lo_ = wiggle_hi_ = 0.0;
      if (wiggle_cmd_ <= 0.0) {
        wiggle_cmd_ = cap;  // the first: enough to break joint 7 free
      }
    }
    const double period = 1.0 / c_.wiggle_hz;
    const int cycle = static_cast<int>(wiggle_t_ / period);
    wiggle_t_ += dt;
    if (static_cast<int>(wiggle_t_ / period) > cycle) {  // a cycle done: adapt
      const double swing = 0.5 * (wiggle_hi_ - wiggle_lo_);
      const double ratio = swing > 1e-6 ? amp / swing : 2.0;
      wiggle_cmd_ = std::clamp(wiggle_cmd_ * std::clamp(std::pow(ratio, c_.wiggle_adapt), 0.7, 1.4), amp, cap);
      wiggle_lo_ = wiggle_hi_ = yaw_now - wiggle_centre_;
    }
    wiggle_centre_ += (yaw_now - wiggle_centre_) * std::min(1.0, dt / 1.0);
    wiggle_lo_ = std::min(wiggle_lo_, yaw_now - wiggle_centre_);
    wiggle_hi_ = std::max(wiggle_hi_, yaw_now - wiggle_centre_);
    const double ramp = std::min(1.0, wiggle_t_ / (0.25 * period));
    yaw_d_ = wiggle_centre_ + ramp * wiggle_cmd_ * std::sin(2.0 * M_PI * c_.wiggle_hz * wiggle_t_);
    if (c_.wiggle_max_rate > 0.0 && std::abs(yaw_rate_) > c_.wiggle_max_rate && (yaw_d_ - yaw_now) * yaw_rate_ > 0.0) {
      yaw_d_ = yaw_now;  // the slip brake (Config::wiggle_max_rate)
      ++yaw_brakes_;
    }
  }

  // tilt_slide.h's hold integrator (hold_level): the tilt target against the measured tilt beyond the deadband.
  void integrateTilt(double dt, const Eigen::Vector3d& tilt, const Vector6d& twist) {
    const double n = tilt.norm();
    if (n > c_.hold_tilt_deadband && -twist(2) <= c_.hold_tilt_freeze_speed) {
      tilt_correction_ -= c_.hold_tilt_gain * dt * (n - c_.hold_tilt_deadband) / n * tilt;
    }
    if (tilt_correction_.norm() > c_.hold_tilt_limit) {
      tilt_correction_ *= c_.hold_tilt_limit / tilt_correction_.norm();
    }
  }

  void unwindCorrection(double dt) {
    const double n = tilt_correction_.norm();
    if (n > 0.0) {
      tilt_correction_ *= std::max(0.0, n - c_.tilt_rate * dt) / n;
    }
  }

  // tilt_slide.h's: the measured tilt from upright and the yaw about the upright axis.
  void measure(const Eigen::Matrix3d& rotation, Eigen::Vector3d* tilt, double* yaw) const {
    const Eigen::Vector3d u0 = upright_.col(2), u1 = rotation.col(2);
    const Eigen::Vector3d v = u0.cross(u1);
    const double s = v.norm();
    *tilt = s > 1e-12 ? Eigen::Vector3d(std::atan2(s, u0.dot(u1)) / s * v) : Eigen::Vector3d::Zero();
    const double angle = tilt->norm();
    const Eigen::Matrix3d swing =
        angle > 0.0 ? Eigen::AngleAxisd(angle, *tilt / angle).toRotationMatrix() : Eigen::Matrix3d::Identity();
    const Eigen::Quaterniond twist(swing.transpose() * rotation * upright_.transpose());
    *yaw = std::remainder(2.0 * std::atan2(twist.vec().dot(u0), twist.w()), 2.0 * M_PI);
  }

  // The buzz guard (Config::buzz_rms): active from the press to the end of the hold.
  void buzzGuard(double dt, const Eigen::Vector2d& tilt_rate) {
    using namespace tilt_slide;
    tilt_rate_lp_ += (tilt_rate - tilt_rate_lp_) * std::min(1.0, dt / c_.buzz_lp);
    const Eigen::Vector2d high = tilt_rate - tilt_rate_lp_;
    buzz_energy_ += (high.squaredNorm() - buzz_energy_) * std::min(1.0, dt / c_.buzz_window);
    const bool guarded = c_.buzz_rms > 0.0 && (phase_ == kPress || phase_ == kSpiral || phase_ == kHold);
    if (!guarded) {
      return;
    }
    const double rms = std::sqrt(buzz_energy_);
    buzz_rms_peak_ = std::max(buzz_rms_peak_, rms);
    if (rms > c_.buzz_rms && time_ - last_buzz_ >= c_.buzz_hold) {
      ++buzzes_;
      last_buzz_ = time_;
      double& cap = phase_ == kHold ? hold_cap_ : buzz_cap_;
      cap = std::max(c_.buzz_min_cap, cap * c_.buzz_cap_step);
      buzz_level_ = c_.buzz_drop;
    } else if (time_ - last_buzz_ >= c_.buzz_hold) {
      buzz_level_ = std::min(1.0, buzz_level_ + (1.0 - c_.buzz_drop) / c_.buzz_recover * dt);
    }
  }

  void enter(int phase) {
    phase_ = phase;
    phase_time_ = 0.0;
    lifted_ = 0.0;
  }

  Config c_;
  Eigen::Vector3d start_p_;
  Eigen::Matrix3d upright_;
  Eigen::Vector2d centre_;
  double b_ = 0.0, theta_max_ = 0.0;
  int phase_ = tilt_slide::kTare;
  double time_ = 0.0, phase_time_ = 0.0;
  Eigen::Vector2d tilt_rate_lp_ = Eigen::Vector2d::Zero();
  double buzz_energy_ = 0.0, buzz_level_ = 1.0, buzz_cap_ = 1.0, hold_cap_ = 1.0, buzz_rms_peak_ = 0.0;
  double last_buzz_ = -1e9, hold_start_force_ = 0.0;
  int buzzes_ = 0;
  Eigen::Vector3d p_d_, goal_;
  Eigen::Vector3d tilt_correction_ = Eigen::Vector3d::Zero();
  double yaw_d_ = 0.0, yaw_now_ = 0.0, yaw_lead_ = 0.0, yaw_peak_ = 0.0;
  double yaw_rate_ = 0.0;  // rad/s, the measured yaw's, low-passed (Config::yaw_rate_filter)
  bool yaw_rate_init_ = false;
  int yaw_brakes_ = 0;     // cycles the slip brake held the wiggle's target
  int yaw_err_sign_ = 0;
  double force_ = 0.0, release_force_ = 0.0, lift_ff_ = 0.0;
  static constexpr double bias_ramp_ = 0.5;
  bool tared_ = false;
  double tare_sum_ = 0.0;
  int tare_count_ = 0;
  double bias_ = 0.0, bias_start_ = 0.0, board_shift_ = 0.0;
  double tip_vz_ = 0.0;
  double search_start_ = 0.0;
  double still_ = 0.0, stall_z_ = 0.0, stall_time_ = 0.0, lifted_ = 0.0;
  bool contacted_ = false;
  double ref_ = 0.0;
  Eigen::Vector2d ref_xy_ = Eigen::Vector2d::Zero();
  std::deque<std::pair<double, double>> z_max_;
  double theta_ = 0.0, way_ = 1.0, theta_max_reached_ = 0.0;
  int passes_ = 0;
  Eigen::Vector2d comp_ = Eigen::Vector2d::Zero();
  Eigen::Vector2d desired_ = Eigen::Vector2d::Zero();
  double lag_sum_ = 0.0;
  long lag_steps_ = 0;
  double best_z_ = 0.0, best_time_ = 0.0;
  bool wiggling_ = false;
  double wiggle_t_ = 0.0, wiggle_centre_ = 0.0, wiggle_cmd_ = 0.0, wiggle_lo_ = 0.0, wiggle_hi_ = 0.0;
  int captures_ = 0, stalls_ = 0, losts_ = 0, wiggles_ = 0;
  Eigen::Vector2d hold_xy_ = Eigen::Vector2d::Zero();
  int outcome_ = tilt_slide::kRunning;
  double contact_time_ = std::nan(""), insert_time_ = std::nan(""), first_capture_time_ = std::nan("");
};

}  // namespace spiral_search
