// Open / close the Franka Hand with libfranka (no ROS):
//
//   gripper <robot-ip> state                      width, max width, is_grasped
//   gripper <robot-ip> home                       homing: finds the finger limits (after a power-up or
//                                                 a finger change; also opens fully)
//   gripper <robot-ip> open [width_m]             move to width (default: fully open)
//   gripper <robot-ip> close [force_N] [width_m]  grasp at force (default 20 N) towards width (default 0):
//                                                 succeeds wherever the fingers stop (an object of any
//                                                 width), prints is_grasped
//
// Speed 0.05 m/s. The fingers keep pressing after close returns, until open, home or a new grasp.
// Open releases whatever the hand holds.

#include <cstdlib>
#include <iostream>
#include <string>

#include <franka/exception.h>
#include <franka/gripper.h>

namespace {

void print_state(const franka::GripperState& s) {
  std::cout << "width " << s.width * 1e3 << " mm (max " << s.max_width * 1e3 << " mm), "
            << (s.is_grasped ? "grasped" : "not grasped") << ", temperature " << s.temperature << " C"
            << std::endl;
}

int usage() {
  std::cerr << "usage: gripper <robot-ip> state | home | open [width_m] | close [force_N] [width_m]" << std::endl;
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    return usage();
  }
  const std::string command = argv[2];
  constexpr double speed = 0.05;  // m/s
  try {
    franka::Gripper gripper(argv[1]);
    if (command == "state" && argc == 3) {
      print_state(gripper.readOnce());
    } else if (command == "home" && argc == 3) {
      if (!gripper.homing()) {
        std::cerr << "homing failed" << std::endl;
        return 1;
      }
      print_state(gripper.readOnce());
    } else if (command == "open" && argc <= 4) {
      const double max_width = gripper.readOnce().max_width;
      const double width = argc == 4 ? std::atof(argv[3]) : max_width;
      if (!(width >= 0.0 && width <= max_width)) {
        std::cerr << "width must be in [0, " << max_width << "] m (run home if max width is 0)" << std::endl;
        return 1;
      }
      if (!gripper.move(width, speed)) {
        std::cerr << "move failed" << std::endl;
        return 1;
      }
      print_state(gripper.readOnce());
    } else if (command == "close" && argc <= 5) {
      const double force = argc >= 4 ? std::atof(argv[3]) : 20.0;
      const double width = argc == 5 ? std::atof(argv[4]) : 0.0;
      if (!(force > 0.0 && force <= 70.0)) {
        std::cerr << "force must be in (0, 70] N" << std::endl;
        return 1;
      }
      // epsilon 1 m: any final width counts as a grasp (the fingers stop on the object).
      const bool ok = gripper.grasp(width, speed, force, 1.0, 1.0);
      const franka::GripperState s = gripper.readOnce();
      print_state(s);
      if (!ok || !s.is_grasped) {
        std::cerr << "grasp failed (nothing between the fingers?)" << std::endl;
        return 1;
      }
    } else {
      return usage();
    }
  } catch (const franka::Exception& ex) {
    std::cerr << ex.what() << std::endl;
    return 1;
  }
  return 0;
}
