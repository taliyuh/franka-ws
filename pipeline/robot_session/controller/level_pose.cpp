// Turn the peg upright about its tip with libfranka's internal Cartesian pose motion generator and
// joint impedance controller (no torque control):
//
//   level_pose <robot-ip> [--load-mass <kg> --load-com <x> <y> <z>]
//
// Robot 2026-11-05: peg_search's level mode (torque control) lags the turn at the wrist (~2 Nm
// stiction), breaks free and vibrates at ~30 Hz into the speed guard every time; move_home (the
// internal controller) runs smoothly. The EE frame is set to peg_search's tip TCP (flange -45 deg
// about z, then (0, -0.01649, 0.1424) m; +0.01649 until 2026-11-21), so the tip stays put. Cosine profile, peak 2 deg/s.

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <string>

#include <Eigen/Dense>
#include <franka/exception.h>
#include <franka/robot.h>

namespace {

double tiltDeg(const Eigen::Matrix3d& r) {
  return std::acos(std::clamp(-r.col(2).z(), -1.0, 1.0)) * 180.0 / M_PI;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 8) {
    std::cerr << "usage: level_pose <robot-ip> [--load-mass <kg> --load-com <x> <y> <z>]" << std::endl;
    return 1;
  }
  double load_mass = 0.0;
  std::array<double, 3> load_com{{0.0, 0.0, 0.0}};
  if (argc == 8) {
    if (std::string(argv[2]) != "--load-mass" || std::string(argv[4]) != "--load-com") {
      std::cerr << "usage: level_pose <robot-ip> [--load-mass <kg> --load-com <x> <y> <z>]" << std::endl;
      return 1;
    }
    load_mass = std::stod(argv[3]);
    load_com = {{std::stod(argv[5]), std::stod(argv[6]), std::stod(argv[7])}};
  }
  constexpr double peak_rate_deg = 2.0;
  try {
    franka::Robot robot(argv[1]);
    robot.automaticErrorRecovery();
    robot.setCollisionBehavior({{20, 20, 18, 18, 16, 14, 12}}, {{20, 20, 18, 18, 16, 14, 12}},
                               {{20, 20, 20, 25, 25, 25}}, {{20, 20, 20, 25, 25, 25}});
    if (load_mass > 0.0) {
      robot.setLoad(load_mass, load_com, {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}});
    }
    // peg_search's --tcp tip: NE_T_EE = F_T_NE^-1 * flange-to-tip.
    const Eigen::Affine3d f_t_ne(Eigen::Matrix4d::Map(robot.readOnce().F_T_NE.data()));
    Eigen::Affine3d flange_to_tip = Eigen::Affine3d::Identity();
    flange_to_tip.linear() = Eigen::AngleAxisd(-M_PI / 4.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    flange_to_tip.translate(Eigen::Vector3d(0.0, -0.01649, 0.1424));
    const Eigen::Affine3d ne_t_ee = f_t_ne.inverse() * flange_to_tip;
    std::array<double, 16> ne_t_ee_array{};
    Eigen::Map<Eigen::Matrix4d>(ne_t_ee_array.data()) = ne_t_ee.matrix();
    robot.setEE(ne_t_ee_array);

    const Eigen::Affine3d start(Eigen::Matrix4d::Map(robot.readOnce().O_T_EE.data()));
    const double tilt = tiltDeg(start.linear());
    std::cout << "tip at " << start.translation().transpose() << ", peg axis tilt from vertical " << tilt << " deg"
              << std::endl;
    if (tilt > 15.0) {
      std::cerr << "peg axis more than 15 deg from vertical: level it by hand first" << std::endl;
      return 1;
    }
    // Cosine profile: peak rate = pi/2 * tilt / duration.
    const double duration = std::max(2.0, M_PI_2 * tilt / peak_rate_deg);
    std::cout << "duration " << duration << " s" << std::endl
              << "WARNING: the robot will move. Keep the user stop at hand. Press Enter to start." << std::endl;
    std::cin.ignore();

    double time = 0.0;
    Eigen::Affine3d initial = Eigen::Affine3d::Identity();
    Eigen::Quaterniond q_start, q_level;
    robot.control([&](const franka::RobotState& state, franka::Duration period) -> franka::CartesianPose {
      time += period.toSec();
      if (time == 0.0) {
        // The commanded pose the generator continues from (libfranka's examples).
        initial = Eigen::Affine3d(Eigen::Matrix4d::Map(state.O_T_EE_c.data()));
        q_start = Eigen::Quaterniond(initial.linear());
        q_level = Eigen::Quaterniond(
            Eigen::Quaterniond::FromTwoVectors(initial.linear().col(2), -Eigen::Vector3d::UnitZ()).toRotationMatrix() *
            initial.linear());
      }
      const double s = 0.5 * (1.0 - std::cos(M_PI * std::min(1.0, time / duration)));
      Eigen::Affine3d pose = Eigen::Affine3d::Identity();
      pose.linear() = q_start.slerp(s, q_level).normalized().toRotationMatrix();
      pose.translation() = initial.translation();
      std::array<double, 16> command{};
      Eigen::Map<Eigen::Matrix4d>(command.data()) = pose.matrix();
      if (time >= duration) {
        return franka::MotionFinished(franka::CartesianPose(command));
      }
      return franka::CartesianPose(command);
    });

    const Eigen::Affine3d end(Eigen::Matrix4d::Map(robot.readOnce().O_T_EE.data()));
    std::cout << "peg axis tilt from vertical: " << tilt << " deg -> " << tiltDeg(end.linear())
              << " deg; tip moved " << (end.translation() - start.translation()).norm() * 1e3 << " mm" << std::endl;
  } catch (const franka::Exception& ex) {
    std::cerr << ex.what() << std::endl;
    return 1;
  }
  return 0;
}
