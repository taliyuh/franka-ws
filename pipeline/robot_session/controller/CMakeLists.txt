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
# trial header.json's source_sha256 (contact_trial.h): the sources hashed at run time from here.
target_compile_definitions(peg_search PRIVATE CONTACT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

# The RL policy (policy.h, policy_episode.h) against its exported simulation rollout and a toy plant:
# ./policy_test ../policies/hexagon_849.txt ../policies/hexagon_849_reference.csv
add_executable(policy_test policy_test.cpp)
target_link_libraries(policy_test Eigen3::Eigen Threads::Threads)

# The tilt-slide state machine against a toy plant (no robot): ./tilt_slide_test
add_executable(tilt_slide_test tilt_slide_test.cpp)
target_link_libraries(tilt_slide_test Eigen3::Eigen)

# The spiral search (spiral_search.h, the simulation's path_yaw/spiral.py baseline) against a toy plant: ./spiral_search_test
add_executable(spiral_search_test spiral_search_test.cpp)
target_link_libraries(spiral_search_test Eigen3::Eigen)

# The spiral's modal damping (modal_damping.h) against its definition: ./modal_damping_test
add_executable(modal_damping_test modal_damping_test.cpp)
target_link_libraries(modal_damping_test Eigen3::Eigen)

# D3 contact episode (docs/rl_io_spec.md v2): the exported network vs its float64 reference rollouts,
#   ./contact_parity_test ../policies/s1_vi_152.txt ../policies/s1_vi_152_reference.csv
# the observation builder vs S2's rebuild of the robot's historical dips (sil/reallog_dump.py),
#   ./contact_reallog_test ../sil/out/reallog_inputs.txt
# and the handoff / episode / end on tilt_slide_test's toy plant (optionally with a policy's network):
#   ./contact_robot_test [../policies/s1_vi_152.txt]
add_executable(contact_parity_test contact_parity_test.cpp)
target_link_libraries(contact_parity_test Eigen3::Eigen)
add_executable(contact_reallog_test contact_reallog_test.cpp)
target_link_libraries(contact_reallog_test Eigen3::Eigen)
add_executable(contact_robot_test contact_robot_test.cpp)
target_link_libraries(contact_robot_test Eigen3::Eigen)

# Move to the home joint configuration (internal joint position controller): ./move_home <ip>
add_executable(move_home move_home.cpp)
target_link_libraries(move_home Franka::Franka)

# Open / close the Franka Hand: ./gripper <ip> state | home | open [width_m] | close [force_N] [width_m]
add_executable(gripper gripper.cpp)
target_link_libraries(gripper Franka::Franka)

# Turn the peg upright about its tip (internal Cartesian pose generator): ./level_pose <ip> [$LOAD]
add_executable(level_pose level_pose.cpp)
target_link_libraries(level_pose Franka::Franka Eigen3::Eigen)

add_executable(posture_test posture_test.cpp)
target_link_libraries(posture_test Eigen3::Eigen)

# The real-time mock (D3 item 11): peg_search's contact cycle at 1 kHz under SCHED_FIFO, record (toy plant) / replay.
#   ./contact_rt_mock record states.csv --policy ../policies/s1_fk_152.txt --timing timing.csv
#   ./contact_rt_mock replay states.csv --policy ../policies/s1_fk_152.txt --timing timing_replay.csv
find_package(Threads REQUIRED)
add_executable(contact_rt_mock contact_rt_mock.cpp)
target_link_libraries(contact_rt_mock Eigen3::Eigen Threads::Threads)
