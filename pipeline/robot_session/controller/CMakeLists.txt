cmake_minimum_required(VERSION 3.10)
project(peg_search CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# libfranka 0.9.x for Panda system 4.2.x (0.10 and later need FR3 / system 5).
find_package(Franka 0.9 REQUIRED)
if(Franka_VERSION VERSION_GREATER_EQUAL 0.10)
  message(FATAL_ERROR "found libfranka ${Franka_VERSION}: the Panda (system 4.2.x) needs 0.9.x")
endif()
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(Threads REQUIRED)

add_executable(peg_search peg_search.cpp)
target_link_libraries(peg_search Franka::Franka Eigen3::Eigen Threads::Threads)

# The tilt-slide state machine against a toy plant (no robot): ./tilt_slide_test
add_executable(tilt_slide_test tilt_slide_test.cpp)
target_link_libraries(tilt_slide_test Eigen3::Eigen)

# The spiral search (spiral_search.h, the simulation's path_yaw/spiral.py baseline) against a toy plant: ./spiral_search_test
add_executable(spiral_search_test spiral_search_test.cpp)
target_link_libraries(spiral_search_test Eigen3::Eigen)

# The spiral's modal damping (modal_damping.h) against its definition: ./modal_damping_test
add_executable(modal_damping_test modal_damping_test.cpp)
target_link_libraries(modal_damping_test Eigen3::Eigen)

# Open / close the Franka Hand: ./gripper <ip> state | home | open [width_m] | close [force_N] [width_m]
add_executable(gripper gripper.cpp)
target_link_libraries(gripper Franka::Franka)

# The arm-angle kinematics and self-motion (arm_angle.h): ./posture_test
add_executable(posture_test posture_test.cpp)
target_link_libraries(posture_test Eigen3::Eigen)
