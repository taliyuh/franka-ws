// Robot sequences around the RL policy (policy.h), stepped at 1 kHz by peg_search.cpp.
//
// PolicyEpisode (peg_search policy): the peg starts IN the hole (tip from_hole_depth below the board
// top, seated, so the hole's pose is known), then
//   lift    straight up until the tip is start_height above the board (the simulation's start)
//   move    sideways by hole_offset and turned by yaw_offset: the BELIEVED hole is the true hole
//           plus that error, and the peg now sits start_height above the believed hole, at its yaw
//   level   turn the peg upright (axis vertical) at the believed yaw: the policy's targets are upright,
//           so a tilted start would step the target by the tilt (robot: 3 deg in one step tripped the
//           rotation speed guard)
//   settle  1 s still; the force estimate of the last 0.5 s is the tare (the load model's error)
//   bias    the tare's z cancelled by a feed-forward press (ramped in 0.5 s, then 0.5 s still; kept to the
//           end): the simulated arm has no such force (robot 2026-11-05: ~4 N up at the board, the tip
//           floated 2.4 mm back up after the approach press); the tip must then be within
//           max_start_error of start_height above the board
//   run     the policy, one step per policy_dt for the simulation's episode (20 s); the actor runs
//           in a worker thread (~0.2 ms, too long for the 1 kHz callback) and its target is applied
//           when it is ready (1-2 ms after the observation)
//   hold    the last target for 1 s
// Or (board_z set, from_hole_depth not) the tip starts above the hole, placed there by hand, and
//   approach  straight down, pressed: the target leads the tip down at move_speed (never below the
//             board top) and a feed-forward press ramps up to approach_press until the tip is within
//             approach_band above start_height, or it stalls (moves under 0.05 mm in 0.5 s) within
//             max_start_error of it (robot: 6 runs stuck at 3.55 mm with the full press on);
//             then the target holds at start_height and the press ramps off.
//             The z spring alone does not move it (robot: 6.6 N of spring left the tip 6.6 mm high,
//             joint stiction); the spiral's press does. Force cannot tell the board from stiction
//             (the arm's friction shows in O_F_ext_hat_K like a contact), the measured board_z can.
// then level, settle, run, hold as above. The believed hole is where the tip starts (xy) and the peg's yaw
// there; the true hole is unknown (the error is whatever the hand placement left).
// Success is the simulation's: the tip within `centred` of the true hole axis and deeper than
// 96 % of success_depth (above the hole: deeper only, the axis is unknown).
//
// ForceSign (peg_search force-sign): the tip rests on a flat part of the board. Lift 3 mm, settle,
// press down (target 2 mm into the board and 4 N feed-forward), compare O_F_ext_hat_K along z with
// the reading in the air: pressing down, the board pushes the robot up, so force_sign is the sign
// of that change (force_sign * O_F_ext_hat_K = the environment's force on the robot).

#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <thread>

#include <Eigen/Dense>

#include "policy.h"

namespace policy {

struct Command {
  Eigen::Vector3d p_d;
  Eigen::Matrix3d rotation_d;
  double force = 0.0;  // N, feed-forward along base -z
  int phase = 0;
  int step = 0;
  bool finished = false;
};

// The actor in a worker thread: request() with an observation from the control thread, poll() for
// the target. One request at a time.
class AsyncActor {
 public:
  explicit AsyncActor(Runner& runner) : runner_(runner), worker_([this] { loop(); }) {}
  ~AsyncActor() {
    stop_ = true;
    worker_.join();
  }
  bool idle() const { return state_.load() == kIdle; }
  void request(const VectorObs& obs) {
    if (!idle()) {
      fail("the policy's previous step is still computing (the actor is slower than policy_dt)");
    }
    obs_ = obs;
    state_.store(kRequested);
  }
  bool poll(Target& target) {
    if (state_.load() != kDone) {
      return false;
    }
    target = target_;
    state_.store(kIdle);
    return true;
  }

 private:
  enum { kIdle = 0, kRequested = 1, kDone = 2 };
  void loop() {
    while (!stop_) {
      if (state_.load() == kRequested) {
        target_ = runner_.act(obs_);
        state_.store(kDone);
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }
  }
  Runner& runner_;
  VectorObs obs_;
  Target target_;
  std::atomic<int> state_{kIdle};
  std::atomic<bool> stop_{false};
  std::thread worker_;
};

struct EpisodeConfig {
  double clearance_mm = -1.0;      // selects the expected hole error the actor sees
  int episode_steps = -1;          // policy steps, -1: the simulation's (the observation has no time in it)
  double force_sign = 0.0;         // from peg_search force-sign
  double from_hole_depth = -1.0;   // m, tip below the board top at start (the peg starts seated)
  double board_z = NAN;            // m, base z of the board top (the tip starts above the hole)
  Eigen::Vector2d hole_offset = Eigen::Vector2d::Zero();  // m, base frame: believed - true hole
  double yaw_offset = 0.0;         // rad: believed - true hole yaw
  double move_speed = 0.003;       // m/s, lift, move, approach (robot: 0.01 grew a 30 Hz joint 2/4/6 oscillation)
  double turn_speed = 0.035;       // rad/s
  // rad/s, the run's orientation target turns toward the policy's at most this fast. Robot 2026-11-05: at
  // yaw stiffness 30 the wrist followed 3 deg policy yaw steps at 0.32 rad/s (rotation guard 0.3); the
  // simulation's 5 Nm/rad followed them slowly.
  double max_target_turn_rate = 0.15;
  double lift_timeout = 5.0;       // s
  double max_force = 30.0;         // N, |tared force estimate| during the episode
  double approach_press = 6.0;     // N, feed-forward press of the approach (the spiral's)
  double approach_band = 0.0005;   // m, approach done this close above start_height
  // The orientation target stays where it is (no level phase, the policy's tilt and yaw targets are
  // dropped, its positions kept). Robot 2026-11-05: the wrist sticks up to ~2 Nm (rotation stiffness
  // 50 moved a 2 deg target 0.04 deg) and once it breaks free at 100-200 Nm/rad the arm vibrates at
  // ~30 Hz into the speed guard; a still orientation target held calm.
  bool fixed_orientation = false;
  double max_bias = 8.0;           // N, |tare z| the bias press may cancel
  double max_start_error = 0.003;  // m, tip height error at the start of the run (robot: stiction left 6.6 mm without
                                   // the approach press, 1.8 mm with it and the bias press)
};

class PolicyEpisode {
 public:
  enum Phase { kLift = 30, kMove = 31, kSettle = 32, kRun = 33, kHold = 34, kApproach = 35, kLevel = 36, kBias = 37 };

  PolicyEpisode(const EpisodeConfig& c, const Task& task, Network& network, const Eigen::Vector3d& start_p,
                const Eigen::Matrix3d& start_rotation)
      : c_(c), task_(task), network_(network), start_rotation_(start_rotation) {
    if (c.clearance_mm <= 0.0) {
      fail("policy needs --clearance-mm");
    }
    task.expectedError(c.clearance_mm);  // fails for a clearance the policy file has no value for
    if (c.force_sign != 1.0 && c.force_sign != -1.0) {
      fail("policy needs --force-sign 1 or -1 (measure it with peg_search force-sign)");
    }
    above_ = !std::isnan(c.board_z);
    if (above_ == (c.from_hole_depth > 0.0)) {
      fail("policy needs one of --from-hole <tip depth below the board top, m> (the peg starts seated in the "
           "hole) and --board-z <base z of the board top, m> (the tip starts above the hole, placed by hand)");
    }
    if (!above_ && c.from_hole_depth > 0.02) {
      fail("--from-hole above 20 mm");
    }
    if (above_ && (c.hole_offset.norm() > 0.0 || c.yaw_offset != 0.0)) {
      fail("--hole-offset-xy and --yaw-offset-deg need --from-hole (above the hole, the believed hole is where "
           "the tip starts)");
    }
    if (above_ && (start_p.z() - c.board_z < task.start_height + c.approach_band || start_p.z() - c.board_z > 0.02)) {
      fail("the tip must start " + std::to_string((task.start_height + c.approach_band) * 1e3) +
           "-20 mm above --board-z (it is " + std::to_string((start_p.z() - c.board_z) * 1e3) + " mm above)");
    }
    if (c.hole_offset.norm() > task.target_box_xy - 0.005 || std::abs(c.yaw_offset) > task.target_box_yaw) {
      fail("hole offset outside the policy's target box");
    }
    board_z_ = above_ ? c.board_z : start_p.z() + c.from_hole_depth;
    phase_ = above_ ? kApproach : kLift;
    true_xy_ = start_p.head<2>();
    true_yaw_ = yawPitchRoll(start_rotation * task.hand_in_peg.transpose())(0);
    hole_ = Hole{Eigen::Vector3d(true_xy_.x() + c.hole_offset.x(), true_xy_.y() + c.hole_offset.y(), board_z_),
                 true_yaw_ + c.yaw_offset, true_yaw_ + c.yaw_offset};
    p_d_ = start_p;
    rotation_d_ = start_rotation;
    upright_ = rotZ(hole_.yaw) * task.hand_in_peg;  // the policy's target at the believed yaw
    // Built now, not in the 1 kHz loop (allocation, thread start).
    runner_ = std::make_unique<Runner>(task_, network_, hole_, c_.clearance_mm);
    actor_ = std::make_unique<AsyncActor>(*runner_);
  }

  Command step(double dt, const Eigen::Vector3d& p, const Eigen::Matrix3d& rotation,
               const Eigen::Matrix<double, 6, 1>& twist, const Eigen::Vector3d& f_ext) {
    time_ += dt;
    phase_time_ += dt;
    const double start_z = board_z_ + task_.start_height;
    if (phase_ == kApproach) {
      if (!approached_) {
        p_d_.z() = std::max(board_z_, p_d_.z() - c_.move_speed * dt);
        press_ = std::min(c_.approach_press, press_ + c_.approach_press * dt);  // full press after 1 s
        if (phase_time_ >= stall_check_time_) {
          stalled_ = press_ >= c_.approach_press && std::abs(p.z() - stall_z_) < 0.00005 &&
                     p.z() <= start_z + c_.max_start_error;
          stall_z_ = p.z();
          stall_check_time_ += 0.5;
        }
        if (p.z() <= start_z + c_.approach_band || stalled_) {
          approached_ = true;
          p_d_.z() = start_z;
          phase_time_ = 0.0;
        } else if (phase_time_ > 0.02 / c_.move_speed + c_.lift_timeout) {
          fail("the pressed approach did not bring the tip down to the start height");
        }
      } else {
        press_ = std::max(0.0, press_ - c_.approach_press * dt / 0.5);  // off in 0.5 s
        if (phase_time_ > 0.7) {
          next(kLevel);
        }
      }
    } else if (phase_ == kLift) {
      p_d_.z() = std::min(start_z, p_d_.z() + c_.move_speed * dt);
      if (p_d_.z() >= start_z && p.z() > board_z_ + 0.0015) {
        next(kMove);  // the tip is out of the hole: free to move sideways
      } else if (phase_time_ > (start_z - (board_z_ - c_.from_hole_depth)) / c_.move_speed + c_.lift_timeout) {
        fail("the tip did not come out of the hole (peg stuck, or a load model error sags it)");
      }
    } else if (phase_ == kMove) {
      const Eigen::Vector2d to_go = hole_.origin.head<2>() - p_d_.head<2>();
      const double max_step = c_.move_speed * dt;
      p_d_.head<2>() += to_go.norm() <= max_step ? to_go : Eigen::Vector2d(to_go / to_go.norm() * max_step);
      turned_ = std::abs(c_.yaw_offset - turned_) <= c_.turn_speed * dt
                    ? c_.yaw_offset
                    : turned_ + std::copysign(c_.turn_speed * dt, c_.yaw_offset - turned_);
      rotation_d_ = rotZ(turned_) * start_rotation_;
      if (to_go.norm() <= max_step && turned_ == c_.yaw_offset) {
        next(kLevel);
      }
    } else if (phase_ == kLevel && c_.fixed_orientation) {
      next(kSettle);
    } else if (phase_ == kLevel) {
      const Eigen::AngleAxisd to_go(upright_ * rotation_d_.transpose());
      const double max_step = c_.turn_speed * dt;
      if (to_go.angle() <= max_step) {
        rotation_d_ = upright_;
        next(kSettle);
      } else {
        rotation_d_ = Eigen::AngleAxisd(max_step, to_go.axis()).toRotationMatrix() * rotation_d_;
      }
    } else if (phase_ == kSettle) {
      if (phase_time_ > 0.5) {
        tare_ += f_ext;
        ++tare_count_;
      }
      if (phase_time_ > 1.0) {
        tare_ /= tare_count_;
        bias_ = c_.force_sign * tare_.z();  // the environment's force on the robot, up positive
        if (std::abs(bias_) > c_.max_bias) {
          fail("force estimate in the air " + std::to_string(bias_) + " N along z, above --max-bias (load model?)");
        }
        next(kBias);
      }
    } else if (phase_ == kBias) {
      press_ = bias_ * std::min(1.0, phase_time_ / 0.5);
      if (phase_time_ > 1.0) {
        if (std::abs(p.z() - start_z) > c_.max_start_error) {
          fail("the tip is " + std::to_string((p.z() - board_z_) * 1e3) + " mm above the board, not the start's " +
               std::to_string(task_.start_height * 1e3) + " mm (with a " + std::to_string(bias_) +
               " N bias press)");
        }
        next(kRun);
        next_policy_time_ = 0.0;
      }
    }
    if (phase_ == kRun) {
      const Eigen::Vector3d force = c_.force_sign * (f_ext - tare_);
      if (force.norm() > c_.max_force) {
        fail("contact force " + std::to_string(force.norm()) + " N above --max-force");
      }
      if (p.z() < board_z_ + task_.target_z_low - 0.005) {
        fail("the tip went below the policy's target box");
      }
      Target target;
      if (actor_->poll(target)) {
        p_d_ = target.p;
        if (!c_.fixed_orientation) {
          policy_rotation_ = target.rotation;
          has_policy_rotation_ = true;
        }
      }
      if (has_policy_rotation_) {
        const Eigen::AngleAxisd to_go(policy_rotation_ * rotation_d_.transpose());
        const double max_step = c_.max_target_turn_rate * dt;
        rotation_d_ = to_go.angle() <= max_step
                          ? policy_rotation_
                          : Eigen::Matrix3d(Eigen::AngleAxisd(max_step, to_go.axis()).toRotationMatrix() * rotation_d_);
      }
      const Eigen::Vector2d off = p.head<2>() - true_xy_;
      const double depth = board_z_ - p.z();
      if (first_success_ < 0.0 && (above_ || off.norm() < task_.centred) && depth > 0.96 * task_.success_depth) {
        first_success_ = phase_time_;
      }
      if (phase_time_ >= next_policy_time_) {
        if (requests_ >= steps()) {
          next(kHold);
        } else {
          actor_->request(runner_->observe(p, rotation, twist, force));
          ++requests_;
          next_policy_time_ += task_.policy_dt;
        }
      }
    } else if (phase_ == kHold && phase_time_ > 1.0) {
      finished_ = true;
    }
    Command command;
    command.p_d = p_d_;
    command.rotation_d = rotation_d_;
    command.force = press_;
    command.phase = phase_;
    command.step = requests_;
    command.finished = finished_;
    return command;
  }

  int steps() const { return c_.episode_steps > 0 ? c_.episode_steps : task_.episode_steps; }
  double boardZ() const { return board_z_; }
  bool above() const { return above_; }  // started above the hole: trueXy() is only the start xy
  const Eigen::Vector2d& trueXy() const { return true_xy_; }
  const Hole& hole() const { return hole_; }
  const Eigen::Vector3d& tare() const { return tare_; }
  double bias() const { return bias_; }  // N, feed-forward press from the bias phase on
  double firstSuccess() const { return first_success_; }  // s into the run, -1 if never

 private:
  void next(Phase phase) {
    phase_ = phase;
    phase_time_ = 0.0;
  }

  EpisodeConfig c_;
  const Task& task_;
  Network& network_;
  Eigen::Matrix3d start_rotation_;
  bool above_ = false;
  bool approached_ = false;
  bool stalled_ = false;          // approach: the tip stalled near the start height
  double stall_z_ = 1e9;          // m, tip height at the last stall check
  double stall_check_time_ = 0.5; // s into the approach  // the pressed approach reached the start height (press ramping off)
  double press_ = 0.0;       // N, feed-forward along base -z
  double bias_ = 0.0;        // N, the tare's z (up positive), pressed from the bias phase on
  double board_z_ = 0.0;
  Eigen::Vector2d true_xy_;
  double true_yaw_ = 0.0;
  Hole hole_;
  Eigen::Vector3d p_d_;
  Eigen::Matrix3d rotation_d_;
  Eigen::Matrix3d upright_;
  Eigen::Matrix3d policy_rotation_;    // the policy's orientation target (rotation_d_ turns toward it)
  bool has_policy_rotation_ = false;
  double turned_ = 0.0;
  Phase phase_ = kLift;
  double time_ = 0.0;
  double phase_time_ = 0.0;
  Eigen::Vector3d tare_ = Eigen::Vector3d::Zero();
  int tare_count_ = 0;
  double next_policy_time_ = 0.0;
  int requests_ = 0;  // policy steps observed (the worker owns the runner's own count)
  double first_success_ = -1.0;
  bool finished_ = false;
  std::unique_ptr<Runner> runner_;
  std::unique_ptr<AsyncActor> actor_;  // after runner_: destroyed (thread joined) first
};

class ForceSign {
 public:
  enum Phase { kLift = 40, kSettle = 41, kPress = 42, kRelease = 43 };

  ForceSign(const Eigen::Vector3d& start_p, const Eigen::Matrix3d& start_rotation)
      : start_p_(start_p), p_d_(start_p), rotation_d_(start_rotation) {}

  Command step(double dt, const Eigen::Vector3d& p, double f_ext_z) {
    phase_time_ += dt;
    double force = 0.0;
    if (phase_ == kLift) {
      p_d_.z() = std::min(start_p_.z() + 0.003, p_d_.z() + 0.005 * dt);
      if (phase_time_ > 1.0) {
        next(kSettle);
      }
    } else if (phase_ == kSettle) {
      if (phase_time_ > 0.5) {
        air_ += f_ext_z;
        ++air_count_;
      }
      if (phase_time_ > 1.0) {
        air_ /= air_count_;
        next(kPress);
      }
    } else if (phase_ == kPress) {
      p_d_.z() = std::max(start_p_.z() - 0.002, p_d_.z() - 0.005 * dt);
      force = std::min(4.0, 4.0 * phase_time_);
      if (phase_time_ > 2.0) {
        pressed_ += f_ext_z;
        board_z_ += p.z();
        ++pressed_count_;
      }
      if (phase_time_ > 2.5) {
        pressed_ /= pressed_count_;
        board_z_ /= pressed_count_;
        next(kRelease);
      }
    } else {
      p_d_.z() = std::min(start_p_.z() + 0.003, p_d_.z() + 0.005 * dt);
      force = std::max(0.0, 4.0 * (1.0 - phase_time_));
      finished_ = phase_time_ > 2.0;
    }
    Command command;
    command.p_d = p_d_;
    command.rotation_d = rotation_d_;
    command.force = force;
    command.phase = phase_;
    command.finished = finished_;
    return command;
  }

  // After the run: the sign, failing loudly when the press did not meet the board.
  double sign() const {
    if (std::abs(board_z_ - start_p_.z()) > 0.002) {
      fail("the tip did not stop on the board while pressing (" + std::to_string((board_z_ - start_p_.z()) * 1e3) +
           " mm from the start height): start with the tip resting on a flat part of the board");
    }
    if (std::abs(change()) < 3.0) {
      fail("pressing changed O_F_ext_hat_K z by only " + std::to_string(change()) + " N (expected ~6 N)");
    }
    return change() > 0.0 ? 1.0 : -1.0;
  }
  double change() const { return pressed_ - air_; }

 private:
  void next(Phase phase) {
    phase_ = phase;
    phase_time_ = 0.0;
  }
  Eigen::Vector3d start_p_, p_d_;
  Eigen::Matrix3d rotation_d_;
  Phase phase_ = kLift;
  double phase_time_ = 0.0;
  double air_ = 0.0, pressed_ = 0.0, board_z_ = 0.0;
  int air_count_ = 0, pressed_count_ = 0;
  bool finished_ = false;
};

}  // namespace policy
