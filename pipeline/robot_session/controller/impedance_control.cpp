// Copyright (c) 2023 Franka Robotics GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <string>




#include <Eigen/Dense>




#include <franka/duration.h>
#include <franka/exception.h>
#include <franka/model.h>
#include <franka/robot.h>




#include "examples_common.h"




namespace {




using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Matrix7d = Eigen::Matrix<double, 7, 7>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using Vector7d = Eigen::Matrix<double, 7, 1>;




// Computes a smooth, bounded inverse for the 6x6 task-space inertia inverse.
// Unlike a hard SVD cutoff, the smooth filter does not abruptly change rank as
// the robot moves through a poorly conditioned configuration.
Matrix6d dampedInverse(const Matrix6d& matrix, double relative_damping) {
 Eigen::JacobiSVD<Matrix6d> svd(matrix, Eigen::ComputeFullU | Eigen::ComputeFullV);
 const Vector6d singular_values = svd.singularValues();
 const double damping = relative_damping * singular_values(0);




 Matrix6d inverse = Matrix6d::Zero();
 if (singular_values(0) == 0.0) {
  return inverse;
}




for (int i = 0; i < 6; ++i) {
   const double singular_value = singular_values(i);
   if (singular_value > 0.0) {
     const double filtered_inverse =
         singular_value / (singular_value * singular_value + damping * damping);
     inverse.noalias() += filtered_inverse * svd.matrixV().col(i) * svd.matrixU().col(i).transpose();
   }
 }
return inverse;
}




}  // namespace




/**
* @example cartesian_impedance_control_inertia_shaped.cpp
* Joint-space impedance control by default, with optional anisotropic Cartesian
* TCP impedance and operational-space inertia shaping.
*
* The equilibrium is the initial end-effector pose. Compared with the basic
* Cartesian impedance example, the controller uses the robot mass matrix to
* compensate configuration-dependent task-space inertia. This makes the
* commanded Cartesian motion response much less dependent on robot posture
* and force direction.
*
* @warning collision thresholds are set to high values. Make sure you have
* the user stop at hand!
*/




int main(int argc, char** argv) {
if (argc < 2 || argc > 3) {
  std::cerr << "Usage: " << argv[0] << " <robot-hostname> [--tcp]" << std::endl;
  return -1;
}


const bool use_tcp_controller = argc == 3 && std::string(argv[2]) == "--tcp";
if (argc == 3 && !use_tcp_controller) {
  std::cerr << "Unknown option: " << argv[2] << ". Use --tcp or omit the option."
            << std::endl;
  return -1;
}




// Cartesian acceleration gains used by the optional TCP controller. These
// gains are expressed in the robot base frame O: x, y, z, roll, pitch, yaw.
// Lower lateral and tilt gains allow the peg to self-align at the hole.
const double lateral_position_gain{200.0};
const double insertion_position_gain{10.0};
const double tilt_gain{200.0};
const double yaw_gain{15.0};
const double damping_ratio{1.5};
const Vector6d cartesian_gain =
    (Vector6d() << lateral_position_gain, lateral_position_gain,
     insertion_position_gain, tilt_gain, tilt_gain, yaw_gain)
        .finished();
const Vector6d cartesian_damping =
    (damping_ratio * 2.0 * cartesian_gain.array().sqrt()).matrix();
const Matrix6d stiffness = cartesian_gain.asDiagonal();
const Matrix6d damping = cartesian_damping.asDiagonal();




// Joint-space impedance gains. In the default mode these directly determine
// the torque restoring the startup joint configuration. In TCP mode they are
// used for the secondary null-space task.
const Vector7d joint_gain =
    (Vector7d() << 75.0, 75.0, 50.0, 50.0, 40.0, 25.0, 25.0).finished();
const Vector7d joint_damping =
     (damping_ratio * 2.0 * joint_gain.array().sqrt()).matrix();




constexpr double task_inertia_relative_damping = 1e-3;




try {
  franka::Robot robot(argv[1]);
  setDefaultBehavior(robot);




  // Configure the custom gripper tip as the end-effector frame. The
  // translation is expressed in the nominal end-effector frame NE and the
  // matrix is stored column-major. This assumes the tool extends 16 cm along
  // the local +z tool axis from the gripper base. Use -0.16 if its tool axis
  // points in the opposite direction, or add the tool rotation here.
  constexpr double tcp_length = 0.16;
  const std::array<double, 16> nominal_ee_to_tcp{{
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, tcp_length, 1.0}};
  robot.setEE(nominal_ee_to_tcp);




  franka::Model model = robot.loadModel();




  // The target is captured at script start, rather than being a fixed home
  // pose configured elsewhere.
  franka::RobotState start_state = robot.readOnce();




  // Store both the TCP pose and the full joint configuration at script start.
  Eigen::Affine3d start_transform(Eigen::Matrix4d::Map(start_state.O_T_EE.data()));
  Eigen::Vector3d start_position_d(start_transform.translation());
  Eigen::Quaterniond start_orientation_d(start_transform.rotation());
  const Vector7d start_joint_position_d =
      Eigen::Map<const Vector7d>(start_state.q.data());




  robot.setCollisionBehavior({{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                             {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                             {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                             {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}});




std::function<franka::Torques(const franka::RobotState&, franka::Duration)>
      impedance_control_callback = [&](const franka::RobotState& robot_state,
                                        franka::Duration /*duration*/) -> franka::Torques {
    const std::array<double, 7> coriolis_array = model.coriolis(robot_state);
    Eigen::Map<const Vector7d> coriolis(coriolis_array.data());
    Eigen::Map<const Vector7d> joint_position(robot_state.q.data());
    Eigen::Map<const Vector7d> joint_velocity(robot_state.dq.data());


    if (!use_tcp_controller) {
      const Vector7d tau_d =
          joint_gain.cwiseProduct(start_joint_position_d - joint_position) -
          joint_damping.cwiseProduct(joint_velocity) + coriolis;


      std::array<double, 7> tau_d_array{};
      Eigen::Map<Vector7d>(tau_d_array.data()) = tau_d;
      return tau_d_array;
    }


    const std::array<double, 49> mass_array = model.mass(robot_state);
    const std::array<double, 42> jacobian_array =
        model.zeroJacobian(franka::Frame::kEndEffector, robot_state);
    Eigen::Map<const Matrix7d> mass(mass_array.data());
    Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian(jacobian_array.data());




    const Eigen::Affine3d transform(Eigen::Matrix4d::Map(robot_state.O_T_EE.data()));
    const Eigen::Vector3d position(transform.translation());
    Eigen::Quaterniond orientation(transform.rotation());




    Vector6d error;
    error.head<3>() = position - start_position_d;




    if (start_orientation_d.coeffs().dot(orientation.coeffs()) < 0.0) {
      orientation.coeffs() = -orientation.coeffs();
    }




    const Eigen::Quaterniond error_quaternion(orientation.inverse() * start_orientation_d);
    error.tail<3>() << error_quaternion.x(), error_quaternion.y(), error_quaternion.z();
    error.tail<3>() = -transform.rotation() * error.tail<3>();




    // Operational-space inertia, matching the second controller:
    // Lambda = (J * M^-1 * J^T)^-1.
    const Matrix7d mass_inverse = mass.ldlt().solve(Matrix7d::Identity());
    Matrix6d task_inertia_inverse =
        jacobian * mass_inverse * jacobian.transpose();
    task_inertia_inverse = 0.5 * (task_inertia_inverse + task_inertia_inverse.transpose());
    const Matrix6d task_inertia =
        dampedInverse(task_inertia_inverse, task_inertia_relative_damping);




    // Desired Cartesian acceleration. Multiplication by Lambda converts it
    // into torques while cancelling configuration-dependent task inertia in
    // the commanded motion response.
    const Vector6d cartesian_velocity = jacobian * joint_velocity;
    const Vector6d desired_acceleration =
        -stiffness * error - damping * cartesian_velocity;
    const Vector7d tau_task =
        jacobian.transpose() * task_inertia * desired_acceleration;
    Vector7d tau_d = tau_task + coriolis;




    // Dynamically consistent null-space projector, matching the second
    // controller. The secondary spring cannot directly alter the Cartesian
    // pose task, but brings redundant joints back to their initial posture.
    const Eigen::Matrix<double, 7, 6> jacobian_bar =
        mass_inverse * jacobian.transpose() * task_inertia;
    const Matrix7d nullspace_projector =
        Matrix7d::Identity() - jacobian.transpose() * jacobian_bar.transpose();
    const Vector7d start_joint_acceleration =
        joint_gain.cwiseProduct(start_joint_position_d - joint_position) -
        joint_damping.cwiseProduct(joint_velocity);
    tau_d += nullspace_projector * start_joint_acceleration;




    std::array<double, 7> tau_d_array{};
    Eigen::Map<Vector7d>(tau_d_array.data()) = tau_d;
    return tau_d_array;
  };




  std::cout << "Control mode: "
            << (use_tcp_controller ? "Cartesian TCP impedance" : "joint-space impedance")
            << std::endl
            << "WARNING: Collision thresholds are set to high values. "
            << "Make sure you have the user stop at hand!" << std::endl
            << "After starting try to push the robot and see how it reacts." << std::endl
            << "Press Enter to continue..." << std::endl;
  std::cin.ignore();
  // Enable torque-rate limiting and use a lower command cutoff to smooth the
  // release transient after an external contact.
  robot.control(impedance_control_callback, true, 50.0);




} catch (const franka::Exception& ex) {
  std::cout << ex.what() << std::endl;
}




return 0;
}
