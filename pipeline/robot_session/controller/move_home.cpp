// Move the arm to the home joint configuration with libfranka's internal joint position
// controller (no torque control, no task inertia, no damping tuning):
//
//   move_home <robot-ip>
//
// q_home = [0, -pi/4, 0, -3pi/4, 0, pi/2, pi/4]: the hand points straight down, fingers along
// base y. Cosine profile, peak joint speed 0.2 rad/s (at least 3 s).

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>

#include <franka/exception.h>
#include <franka/robot.h>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: move_home <robot-ip>" << std::endl;
    return 1;
  }
  const std::array<double, 7> q_home{{0.0, -M_PI_4, 0.0, -3.0 * M_PI_4, 0.0, M_PI_2, M_PI_4}};
  constexpr double max_speed = 0.2;  // rad/s, peak of the cosine profile
  try {
    franka::Robot robot(argv[1]);
    robot.automaticErrorRecovery();
    robot.setCollisionBehavior({{20, 20, 18, 18, 16, 14, 12}}, {{20, 20, 18, 18, 16, 14, 12}},
                               {{20, 20, 20, 25, 25, 25}}, {{20, 20, 20, 25, 25, 25}});
    const std::array<double, 7> q_start = robot.readOnce().q;
    double max_delta = 0.0;
    std::cout << "joint    now   home  [rad]" << std::endl;
    for (int i = 0; i < 7; ++i) {
      max_delta = std::max(max_delta, std::abs(q_home[i] - q_start[i]));
      std::printf("  %d  %+6.3f %+6.3f\n", i + 1, q_start[i], q_home[i]);
    }
    // Cosine profile: peak speed = pi/2 * delta / duration.
    const double duration = std::max(3.0, M_PI_2 * max_delta / max_speed);
    std::cout << "largest joint change " << max_delta << " rad, duration " << duration << " s" << std::endl
              << "WARNING: the robot will move. Keep the user stop at hand. Press Enter to start." << std::endl;
    std::cin.ignore();

    double time = 0.0;
    robot.control([&](const franka::RobotState&, franka::Duration period) -> franka::JointPositions {
      time += period.toSec();
      const double s = 0.5 * (1.0 - std::cos(M_PI * std::min(1.0, time / duration)));
      std::array<double, 7> q{};
      for (int i = 0; i < 7; ++i) {
        q[i] = q_start[i] + s * (q_home[i] - q_start[i]);
      }
      franka::JointPositions command(q);
      if (time >= duration) {
        return franka::MotionFinished(command);
      }
      return command;
    });

    const franka::RobotState end = robot.readOnce();
    std::cout << "done. q:";
    for (double v : end.q) {
      std::cout << " " << v;
    }
    std::cout << "\nO_T_EE z axis (should be 0 0 -1): " << end.O_T_EE[8] << " " << end.O_T_EE[9] << " "
              << end.O_T_EE[10] << std::endl;
  } catch (const franka::Exception& ex) {
    std::cerr << ex.what() << std::endl;
    return 1;
  }
  return 0;
}
