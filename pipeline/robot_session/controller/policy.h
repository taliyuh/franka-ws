// RL insertion policy on the robot: the exported LSTM actor (peg_board_env/export_policy.py) and the
// observation / target maps of peg_board_env/insertion_rl.py, in the robot's frames.
//
// Frames. The simulation works in the TRUE hole frame (z up, origin on the board top at the hole);
// the actor only sees the tip relative to the BELIEVED hole. On the robot everything is expressed in
// the believed hole frame B: origin at the believed hole centre on the board top, z = base z, yaw
// believed_yaw about it. The peg body frame P (the simulation's peg: z along the peg axis, away from
// the tip; the hexagon's flats where the simulation has them) is fixed in the hand / EE frame E:
// R_EP = hand_in_peg^T (the grasp of gripper.py; E keeps the Franka Hand orientation, see
// peg_search.cpp). The simulation's peg state is (x, y, z, yaw, pitch, roll) of P in the hole
// frame with R = Rz(yaw) Ry(pitch) Rx(roll), and its velocity the joint rates of that chain.
//
// Force. The simulation's wrench sensor is the force of the robot on the peg in P. On the robot,
// O_F_ext_hat_K (base frame) is the external force with a sign convention measured on the robot
// (peg_search force-sign): force_sign * O_F_ext_hat_K = the force of the environment on the robot,
// so the robot's force on the peg is its negative (quasi-static). It is tared in the air just
// before the episode (the simulation has no gravity: the held weight never shows).
//
// Step k of the policy (every policy_dt): the force EMA takes the current force (not at k = 0: the
// simulation's first observation after a reset has a zero filtered force), the observation is
// built, the actor runs, the action (clipped to [-1, 1]) is smoothed, and the target position is
// the MEASURED position plus the smoothed action times action_scale, clipped to a box around the
// believed hole, with the peg upright. The yaw target is the previous yaw target (at first the
// believed yaw) plus the smoothed yaw action times its action_scale (policy_v2; v1 added it to the
// measured yaw, which dithered against the wrist's stiction). The target is held until the next step.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace policy {

constexpr int kObs = 21;
constexpr int kActions = 4;
using VectorObs = Eigen::Matrix<double, kObs, 1>;
using Vector4 = Eigen::Matrix<double, kActions, 1>;

[[noreturn]] inline void fail(const std::string& message) {
  throw std::runtime_error(message);
}

inline std::map<std::string, Eigen::MatrixXd> readBlocks(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    fail("cannot open policy file " + path);
  }
  std::string magic;
  file >> magic;
  if (magic != "policy_v2") {
    fail(path + " is not a policy_v2 file (export it with peg_board_env/export_policy.py; v1 policies run on "
         "the controller before the integrated yaw target)");
  }
  std::map<std::string, Eigen::MatrixXd> blocks;
  std::string name;
  while (file >> name) {
    int rows = 0, cols = 0;
    if (!(file >> rows >> cols) || rows <= 0 || cols <= 0) {
      fail(path + ": bad block header for " + name);
    }
    Eigen::MatrixXd value(rows, cols);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        if (!(file >> value(r, c))) {
          fail(path + ": block " + name + " is truncated");
        }
      }
    }
    blocks[name] = value;
  }
  return blocks;
}

inline const Eigen::MatrixXd& block(const std::map<std::string, Eigen::MatrixXd>& blocks, const std::string& name,
                                    int rows, int cols) {
  const auto it = blocks.find(name);
  if (it == blocks.end()) {
    fail("policy file has no block " + name);
  }
  if ((rows >= 0 && it->second.rows() != rows) || (cols >= 0 && it->second.cols() != cols)) {
    fail("policy block " + name + " is " + std::to_string(it->second.rows()) + "x" +
         std::to_string(it->second.cols()));
  }
  return it->second;
}

inline double scalar(const std::map<std::string, Eigen::MatrixXd>& blocks, const std::string& name) {
  return block(blocks, name, 1, 1)(0, 0);
}

// Task constants of the simulation (insertion_rl.InsertionRLConfig).
struct Task {
  double policy_dt, start_height, action_smoothing, force_ema, pos_scale, force_scale;
  double target_box_xy, target_box_yaw, target_z_low, target_z_high, yaw_period, success_depth, centred;
  double max_tip_speed, max_rot_speed;
  int episode_steps;
  Vector4 action_scale;
  Eigen::Matrix<double, 6, 1> stiffness;
  Eigen::Matrix3d hand_in_peg;   // columns: E axes in P
  Eigen::MatrixXd expected_error;  // rows: clearance [mm], RMS hole error [m]

  explicit Task(const std::map<std::string, Eigen::MatrixXd>& b) {
    policy_dt = scalar(b, "policy_dt");
    episode_steps = static_cast<int>(std::lround(scalar(b, "episode_steps")));
    start_height = scalar(b, "start_height");
    action_smoothing = scalar(b, "action_smoothing");
    force_ema = scalar(b, "force_ema");
    pos_scale = scalar(b, "pos_scale");
    force_scale = scalar(b, "force_scale");
    target_box_xy = scalar(b, "target_box_xy");
    target_box_yaw = scalar(b, "target_box_yaw");
    target_z_low = scalar(b, "target_z_low");
    target_z_high = scalar(b, "target_z_high");
    yaw_period = scalar(b, "yaw_period");
    success_depth = scalar(b, "success_depth");
    centred = scalar(b, "centred");
    max_tip_speed = scalar(b, "max_tip_speed");
    max_rot_speed = scalar(b, "max_rot_speed");
    action_scale = block(b, "action_scale", 1, kActions).transpose();
    stiffness = block(b, "stiffness", 1, 6).transpose();
    hand_in_peg = block(b, "hand_in_peg", 3, 3);
    expected_error = block(b, "expected_error", -1, 2);
    if ((hand_in_peg.transpose() * hand_in_peg - Eigen::Matrix3d::Identity()).norm() > 1e-9) {
      fail("hand_in_peg is not a rotation");
    }
  }

  double expectedError(double clearance_mm) const {
    for (int i = 0; i < expected_error.rows(); ++i) {
      if (std::abs(expected_error(i, 0) - clearance_mm) < 1e-9) {
        return expected_error(i, 1);
      }
    }
    fail("the policy file has no expected hole error for clearance " + std::to_string(clearance_mm) + " mm");
  }
};

// The actor: observation normalizer, 2-layer LSTM, ELU MLP; deterministic (the Gaussian's mean).
class Network {
 public:
  explicit Network(const std::map<std::string, Eigen::MatrixXd>& b) {
    mean_ = block(b, "norm_mean", 1, kObs).transpose();
    scale_ = (block(b, "norm_std", 1, kObs).transpose().array() + scalar(b, "norm_eps")).inverse().matrix();
    for (int l = 0; l < 2; ++l) {
      const std::string p = "lstm" + std::to_string(l) + "_";
      Layer layer;
      layer.w_ih = block(b, p + "weight_ih", -1, l == 0 ? kObs : -1);
      layer.w_hh = block(b, p + "weight_hh", layer.w_ih.rows(), -1);
      layer.bias = (block(b, p + "bias_ih", 1, layer.w_ih.rows()) + block(b, p + "bias_hh", 1, layer.w_ih.rows()))
                       .transpose();
      const int hidden = static_cast<int>(layer.w_hh.cols());
      if (layer.w_ih.rows() != 4 * hidden || (l == 1 && layer.w_ih.cols() != lstm_[0].w_hh.cols())) {
        fail("LSTM layer " + std::to_string(l) + " has inconsistent sizes");
      }
      lstm_.push_back(layer);
    }
    for (int i = 0; b.count("mlp" + std::to_string(i) + "_weight"); ++i) {
      const std::string p = "mlp" + std::to_string(i) + "_";
      const Eigen::MatrixXd w = block(b, p + "weight", -1, -1);
      mlp_w_.push_back(w);
      mlp_b_.push_back(block(b, p + "bias", 1, static_cast<int>(w.rows())).transpose());
    }
    if (mlp_w_.empty() || mlp_w_.front().cols() != lstm_[1].w_hh.cols() || mlp_w_.back().rows() != kActions) {
      fail("the MLP does not map the LSTM state to 4 actions");
    }
    reset();
  }

  void reset() {
    for (Layer& layer : lstm_) {
      layer.h = Eigen::VectorXd::Zero(layer.w_hh.cols());
      layer.c = Eigen::VectorXd::Zero(layer.w_hh.cols());
    }
  }

  Vector4 act(const VectorObs& obs) {
    Eigen::VectorXd x = (obs - mean_).cwiseProduct(scale_);
    for (Layer& layer : lstm_) {  // PyTorch gate order: input, forget, cell, output
      const int n = static_cast<int>(layer.h.size());
      const Eigen::VectorXd gates = layer.w_ih * x + layer.w_hh * layer.h + layer.bias;
      const auto sigmoid = [](const Eigen::VectorXd& v) -> Eigen::VectorXd {
        return (1.0 + (-v.array()).exp()).inverse().matrix();
      };
      const Eigen::VectorXd i = sigmoid(gates.segment(0, n));
      const Eigen::VectorXd f = sigmoid(gates.segment(n, n));
      const Eigen::VectorXd g = gates.segment(2 * n, n).array().tanh().matrix();
      const Eigen::VectorXd o = sigmoid(gates.segment(3 * n, n));
      layer.c = f.cwiseProduct(layer.c) + i.cwiseProduct(g);
      layer.h = o.cwiseProduct(layer.c.array().tanh().matrix());
      x = layer.h;
    }
    for (size_t k = 0; k < mlp_w_.size(); ++k) {
      x = mlp_w_[k] * x + mlp_b_[k];
      if (k + 1 < mlp_w_.size()) {
        x = x.unaryExpr([](double v) { return v > 0.0 ? v : std::expm1(v); });
      }
    }
    return x;
  }

 private:
  struct Layer {
    Eigen::MatrixXd w_ih, w_hh;
    Eigen::VectorXd bias, h, c;
  };
  VectorObs mean_, scale_;
  std::vector<Layer> lstm_;
  std::vector<Eigen::MatrixXd> mlp_w_;
  std::vector<Eigen::VectorXd> mlp_b_;
};

inline Eigen::Matrix3d rotZ(double a) {
  return Eigen::AngleAxisd(a, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}

// (yaw, pitch, roll) of R = Rz(yaw) Ry(pitch) Rx(roll).
inline Eigen::Vector3d yawPitchRoll(const Eigen::Matrix3d& r) {
  return Eigen::Vector3d(std::atan2(r(1, 0), r(0, 0)), std::asin(std::clamp(-r(2, 0), -1.0, 1.0)),
                         std::atan2(r(2, 1), r(2, 2)));
}

// insertion_rl's symmetric_yaw_error: yaw w.r.t. the nearest symmetric pose.
inline double symmetricYaw(double yaw, double period) {
  if (period == 0.0) {
    return 0.0;
  }
  const double shifted = std::fmod(yaw + 0.5 * period, period);
  return (shifted < 0.0 ? shifted + period : shifted) - 0.5 * period;
}

// The believed hole in the base frame. The simulation gives the actor the tip position relative
// to the believed hole but along the TRUE hole's axes (and the peg tilt in them); the robot only
// knows the believed hole, so on the robot axes_yaw = yaw (the axes are off by the yaw error,
// typically below 1 deg). policy_test sets the true axes to reproduce the simulation exactly.
struct Hole {
  Eigen::Vector3d origin;  // hole centre on the board top
  double yaw;              // believed hole yaw (the peg's yaw observation is relative to it)
  double axes_yaw;         // axes of positions, velocities and tilt
  Eigen::Matrix3d axes() const { return rotZ(axes_yaw); }
};

struct Target {
  Eigen::Vector3d p;        // tip, base frame
  Eigen::Matrix3d rotation;  // EE orientation, base frame
};

// Observation, actor and target of the simulation's insertion task, one policy step at a time.
class Runner {
 public:
  Runner(const Task& task, Network& network, const Hole& hole, double clearance_mm)
      : task_(task),
        network_(network),
        hole_(hole),
        yaw_offset_(hole.yaw - hole.axes_yaw),
        yaw_target_(yaw_offset_),
        log_error_(std::log(task.expectedError(clearance_mm) * 1e3)) {
    network_.reset();
  }

  // Peg frame P in the base frame from the EE orientation.
  Eigen::Matrix3d pegRotation(const Eigen::Matrix3d& ee_rotation) const {
    return ee_rotation * task_.hand_in_peg.transpose();
  }

  // The actor observation at policy step k from the measured tip position, EE orientation, tip
  // twist (base frame) and the force of the environment on the robot (base frame, tared).
  VectorObs observe(const Eigen::Vector3d& p, const Eigen::Matrix3d& ee_rotation,
                    const Eigen::Matrix<double, 6, 1>& twist, const Eigen::Vector3d& env_force) {
    const Eigen::Matrix3d rb = hole_.axes();
    const Eigen::Matrix3d peg = rb.transpose() * pegRotation(ee_rotation);  // P in the axes
    const Eigen::Vector3d ypr = yawPitchRoll(peg);
    const Eigen::Vector3d rel = rb.transpose() * (p - hole_.origin);
    const Eigen::Vector3d v = rb.transpose() * twist.head<3>();
    // Joint rates of the yaw-pitch-roll chain: w = yaw' z + pitch' Rz y + roll' Rz Ry x.
    const Eigen::Matrix3d rz = rotZ(ypr(0));
    const Eigen::Matrix3d ry = Eigen::AngleAxisd(ypr(1), Eigen::Vector3d::UnitY()).toRotationMatrix();
    Eigen::Matrix3d chain;
    chain << Eigen::Vector3d::UnitZ(), rz * Eigen::Vector3d::UnitY(), rz * ry * Eigen::Vector3d::UnitX();
    const Eigen::Vector3d rates = chain.colPivHouseholderQr().solve(rb.transpose() * twist.tail<3>());
    // The robot's force on the peg, in P.
    const Eigen::Vector3d force = -(pegRotation(ee_rotation).transpose() * env_force);
    if (step_ > 0) {
      filtered_ = task_.force_ema * force + (1.0 - task_.force_ema) * filtered_;
    }
    VectorObs obs;
    obs << rel * task_.pos_scale, symmetricYaw(ypr(0) - yaw_offset_, task_.yaw_period), ypr(1), ypr(2), v * task_.pos_scale,
        rates, filtered_ * task_.force_scale, smoothed_, yaw_target_ - yaw_offset_, log_error_;
    pose_ << rel, ypr(0);
    return obs;
  }

  // The actor's action for the last observation, and the target it sets.
  Target act(const VectorObs& obs) {
    last_action_ = network_.act(obs);
    return target(last_action_);
  }

  // The target of an action (from the pose of the last observation); advances the step.
  Target target(const Vector4& action) {
    const Vector4 clipped = action.cwiseMax(-1.0).cwiseMin(1.0);
    smoothed_ = task_.action_smoothing * clipped + (1.0 - task_.action_smoothing) * smoothed_;
    Vector4 t = pose_ + smoothed_.cwiseProduct(task_.action_scale);
    t(3) = yaw_target_ + smoothed_(3) * task_.action_scale(3);
    t(0) = std::clamp(t(0), -task_.target_box_xy, task_.target_box_xy);
    t(1) = std::clamp(t(1), -task_.target_box_xy, task_.target_box_xy);
    t(2) = std::clamp(t(2), task_.target_z_low, task_.target_z_high);
    t(3) = std::clamp(t(3), yaw_offset_ - task_.target_box_yaw, yaw_offset_ + task_.target_box_yaw);
    yaw_target_ = t(3);
    ++step_;
    const Eigen::Matrix3d rb = hole_.axes();
    return Target{hole_.origin + rb * t.head<3>(), rb * rotZ(t(3)) * task_.hand_in_peg};
  }

  int step() const { return step_; }
  const Vector4& lastAction() const { return last_action_; }
  const Vector4& smoothed() const { return smoothed_; }
  // Tip pose (x, y, z, yaw) in the hole axes at the last observation.
  const Vector4& pose() const { return pose_; }

 private:
  const Task& task_;
  Network& network_;
  Hole hole_;
  double yaw_offset_;  // believed yaw in the axes
  double yaw_target_;  // the policy's yaw target in the axes
  double log_error_;
  int step_ = 0;
  Eigen::Vector3d filtered_ = Eigen::Vector3d::Zero();
  Vector4 smoothed_ = Vector4::Zero();
  Vector4 pose_ = Vector4::Zero();
  Vector4 last_action_ = Vector4::Zero();
};

}  // namespace policy
