cmake_minimum_required(VERSION 3.0.2)
project(panda_calibration)

find_package(catkin REQUIRED)
catkin_python_setup()
catkin_package()

catkin_install_python(PROGRAMS
  scripts/run_calibration_capture
  scripts/probe_board
  scripts/pivot_calibration
  scripts/set_load
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
