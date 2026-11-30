// policy.h against the simulation (no robot): ./policy_test <policy.txt> <policy_reference.csv>
//
// The reference (export_policy.py) is a noise-free simulated rollout: per step and world the sim's
// peg state in the true hole frame, its wrench sensor, the believed hole error, the actor
// observation, the actor's action and the target the sim set. Here the true hole frame is placed
// in a base frame rotated and shifted arbitrarily, the robot's measurements are made from the sim
// state (EE orientation through the grasp, tip twist, the environment's force on the robot), and
// the C++ observation, action and target must reproduce the simulation's.
//
// Then the robot sequences of policy_episode.h against a toy plant (the tip follows its target with
// a 20 ms lag, the board stops it): a policy episode runs lift, move, settle and every policy step
// with the actor in its thread, and force-sign finds both sign conventions.

#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>

#include <thread>

#include "policy_episode.h"

namespace {

// Toy plant: the tip follows the target with a first-order lag and stops on the board top (z_board)
// away from the hole; returns the environment's force on the robot along +z.
struct Plant {
  Eigen::Vector3d p;
  Eigen::Matrix3d rotation;
  double board_z;
  double step(const policy::Command& c, double dt) {
    p += (c.p_d - p) * (dt / 0.02);
    rotation = c.rotation_d;
    if (p.z() < board_z) {
      p.z() = board_z;
    }
    return p.z() <= board_z ? std::max(0.0, 1000.0 * (board_z - c.p_d.z()) + c.force) : 0.0;
  }
};

// above: the tip starts 8 mm above the board top (placed by hand) instead of seated in the hole.
bool episodeTest(const policy::Task& task, policy::Network& network, bool above) {
  policy::EpisodeConfig c;
  c.clearance_mm = 1.0;
  c.force_sign = 1.0;
  const Eigen::Vector3d start(0.5, 0.0, 0.1);
  if (above) {
    c.board_z = start.z() - 0.008;
  } else {
    c.from_hole_depth = 0.015;
    c.hole_offset = Eigen::Vector2d(0.0008, -0.0005);
    c.yaw_offset = 2.0 * M_PI / 180.0;
  }
  // Tilted 3 deg (as on the robot): the level phase turns it upright before the run.
  const Eigen::Matrix3d start_rotation =
      policy::rotZ(0.3) * Eigen::AngleAxisd(0.052, Eigen::Vector3d(1.0, 1.0, 0.0).normalized()).toRotationMatrix() *
      task.hand_in_peg;
  policy::PolicyEpisode episode(c, task, network, start, start_rotation);
  Plant plant{start, start_rotation, -1.0};  // no board: the toy only checks the sequence
  const double dt = 0.001;
  int last_step = 0, run_ticks = 0;
  double max_turn = 0.0;  // rad per tick of the target orientation, up to the policy's first target
  Eigen::Matrix3d last_rotation = start_rotation;
  bool finished = false;
  for (int tick = 0; tick < 120000 && !finished; ++tick) {
    policy::Command command =
        episode.step(dt, plant.p, plant.rotation, Eigen::Matrix<double, 6, 1>::Zero(), Eigen::Vector3d::Zero());
    if (command.step <= 1) {
      max_turn = std::max(max_turn, Eigen::AngleAxisd(command.rotation_d * last_rotation.transpose()).angle());
    }
    last_rotation = command.rotation_d;
    plant.step(command, dt);
    run_ticks += command.phase == policy::PolicyEpisode::kRun;
    if (command.step != last_step) {
      last_step = command.step;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));  // the worker has ~1 ms on the robot
    }
    finished = command.finished;
  }
  const double expected_run = task.episode_steps * task.policy_dt;
  // The first policy target turns at most action_scale's yaw times action_smoothing (upright already: no tilt step).
  const double max_policy_turn = task.action_scale(3) * task.action_smoothing + 1e-9;
  const bool ok = finished && last_step == task.episode_steps && std::abs(run_ticks * dt - expected_run) < 0.01 &&
                  max_turn <= max_policy_turn;
  std::printf("episode: largest target turn in one tick to the first target %.4f rad (at most %.4f)\n", max_turn,
              max_policy_turn);
  std::printf("episode (%s): finished %d, %d policy steps, run %.3f s (expected %.3f s), believed hole %.4f %.4f "
              "(true + offset), tare %.1f N\n",
              above ? "above the hole" : "from the hole", finished, last_step, run_ticks * dt, expected_run, episode.hole().origin.x(), episode.hole().origin.y(),
              episode.tare().norm());
  return ok;
}

bool forceSignTest(double convention) {
  const Eigen::Vector3d start(0.4, 0.1, 0.05);
  policy::ForceSign sign(start, Eigen::Matrix3d::Identity());
  Plant plant{start, Eigen::Matrix3d::Identity(), start.z()};
  double f = 0.0;
  for (int tick = 0; tick < 20000; ++tick) {
    const policy::Command command = sign.step(0.001, plant.p, convention * f);
    f = plant.step(command, 0.001);
    if (command.finished) {
      break;
    }
  }
  std::printf("force-sign (convention %+g): change %+.2f N -> sign %+g\n", convention, sign.change(), sign.sign());
  return sign.sign() == convention;
}

std::vector<std::vector<double>> readCsv(const std::string& path, std::vector<std::string>& header) {
  std::ifstream file(path);
  if (!file) {
    policy::fail("cannot open " + path);
  }
  std::string line, cell;
  std::getline(file, line);
  std::stringstream names(line);
  while (std::getline(names, cell, ',')) {
    header.push_back(cell);
  }
  std::vector<std::vector<double>> rows;
  while (std::getline(file, line)) {
    std::stringstream row(line);
    std::vector<double> values;
    while (std::getline(row, cell, ',')) {
      values.push_back(std::stod(cell));
    }
    if (values.size() != header.size()) {
      policy::fail("reference row with " + std::to_string(values.size()) + " values");
    }
    rows.push_back(values);
  }
  return rows;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: policy_test <policy.txt> <policy_reference.csv>" << std::endl;
    return 2;
  }
  const auto blocks = policy::readBlocks(argv[1]);
  const policy::Task task(blocks);
  std::vector<std::string> header;
  const auto rows = readCsv(argv[2], header);
  const auto col = [&](const std::string& name) -> int {
    for (size_t i = 0; i < header.size(); ++i) {
      if (header[i] == name) {
        return static_cast<int>(i);
      }
    }
    policy::fail("reference has no column " + name);
  };
  const int c_world = col("world"), c_obs = col("obs0"), c_q = col("q0"), c_v = col("v0"), c_s = col("sensor0"),
            c_err = col("err_x"), c_action = col("action0"), c_ctrl = col("ctrl0");
  const double clearances[] = {3.0, 1.0, 0.2};  // export_policy.py: 2 worlds per clearance

  // The true hole frame in the base frame.
  const double base_yaw = 0.7;
  const Eigen::Vector3d base_origin(0.5, -0.1, 0.2);
  const Eigen::Matrix3d r0 = policy::rotZ(base_yaw);

  std::array<double, policy::kObs> worst_component{};
  double worst_obs = 0.0, worst_action = 0.0, worst_pos = 0.0, worst_rot = 0.0;
  int checked = 0;
  double compute_us = 0.0;
  for (int world = 0; world < 6; ++world) {
    policy::Network network(blocks);
    std::unique_ptr<policy::Runner> runner;
    for (const auto& r : rows) {
      if (static_cast<int>(r[c_world]) != world) {
        continue;
      }
      if (!runner) {
        const Eigen::Vector3d err(r[c_err], r[c_err + 1], 0.0);
        runner = std::make_unique<policy::Runner>(
            task, network, policy::Hole{base_origin + r0 * err, base_yaw + r[c_err + 2], base_yaw}, clearances[world / 2]);
      }
      const Eigen::Vector3d q(r[c_q], r[c_q + 1], r[c_q + 2]);
      const double yaw = r[c_q + 3], pitch = r[c_q + 4], roll = r[c_q + 5];
      const Eigen::Matrix3d rz = policy::rotZ(yaw);
      const Eigen::Matrix3d ry = Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()).toRotationMatrix();
      const Eigen::Matrix3d rx = Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()).toRotationMatrix();
      const Eigen::Matrix3d peg = r0 * rz * ry * rx;
      const Eigen::Matrix3d ee = peg * task.hand_in_peg;
      const Eigen::Vector3d p = base_origin + r0 * q;
      Eigen::Matrix<double, 6, 1> twist;
      twist.head<3>() = r0 * Eigen::Vector3d(r[c_v], r[c_v + 1], r[c_v + 2]);
      twist.tail<3>() = r0 * (r[c_v + 3] * Eigen::Vector3d::UnitZ() + r[c_v + 4] * (rz * Eigen::Vector3d::UnitY()) +
                              r[c_v + 5] * (rz * ry * Eigen::Vector3d::UnitX()));
      const Eigen::Vector3d env_force = -(peg * Eigen::Vector3d(r[c_s], r[c_s + 1], r[c_s + 2]));

      const policy::VectorObs obs = runner->observe(p, ee, twist, env_force);
      for (int i = 0; i < policy::kObs; ++i) {
        worst_obs = std::max(worst_obs, std::abs(obs(i) - r[c_obs + i]));
        worst_component[i] = std::max(worst_component[i], std::abs(obs(i) - r[c_obs + i]));
      }
      const auto start = std::chrono::steady_clock::now();
      const policy::Target target = runner->act(obs);
      compute_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
      for (int i = 0; i < policy::kActions; ++i) {
        worst_action = std::max(worst_action, std::abs(runner->lastAction()(i) - r[c_action + i]));
      }
      const Eigen::Vector3d q_d = r0.transpose() * (target.p - base_origin);
      const Eigen::Vector3d ypr_d = policy::yawPitchRoll(r0.transpose() * target.rotation * task.hand_in_peg.transpose());
      for (int i = 0; i < 3; ++i) {
        worst_pos = std::max(worst_pos, std::abs(q_d(i) - r[c_ctrl + i]));
        worst_rot = std::max(worst_rot, std::abs(ypr_d(i) - r[c_ctrl + 3 + i]));
      }
      ++checked;
    }
  }
  std::printf("%d steps: max |obs - sim| %.2e, |action - sim| %.2e, |target - sim| %.2e m, %.2e rad; "
              "actor %.0f us per step\n",
              checked, worst_obs, worst_action, worst_pos, worst_rot, compute_us / checked);
  std::printf("max |obs - sim| per component:");
  for (double w : worst_component) {
    std::printf(" %.1e", w);
  }
  std::printf("\n");
  if (checked != static_cast<int>(rows.size()) || worst_obs > 1e-5 || worst_action > 1e-5 || worst_pos > 1e-8 ||
      worst_rot > 1e-7) {
    std::cout << "FAILED" << std::endl;
    return 1;
  }
  policy::Network network(blocks);
  const bool episode_ok = episodeTest(task, network, false) && episodeTest(task, network, true);
  const bool sign_ok = forceSignTest(1.0) && forceSignTest(-1.0);
  if (!episode_ok || !sign_ok) {
    std::cout << "FAILED" << std::endl;
    return 1;
  }
  std::cout << "all passed" << std::endl;
  return 0;
}
