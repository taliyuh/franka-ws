// arm_angle.h without a robot: ./posture_test
// The FK's Jacobian, the arm angle against posture.py, and the self-motion from robot start postures
// (logs/ts21_*, hand guided) to the arm angle peg_search holds by default (0) and +-10 deg about it.

#include <cstdio>
#include <iostream>
#include <string>

#include "arm_angle.h"

namespace {

using arm_angle::Vector7d;

int failures = 0;

void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok    " : "  FAIL  ") << what << std::endl;
  failures += ok ? 0 : 1;
}

// peg_search's --tcp tip: the hand frame (flange -45 deg about z), tip at (0, -0.01649, 0.1424) in it.
Eigen::Affine3d flangeToTip() {
  Eigen::Affine3d t = Eigen::Affine3d::Identity();
  t.rotate(Eigen::AngleAxisd(-M_PI / 4.0, Eigen::Vector3d::UnitZ()));
  t.translate(Eigen::Vector3d(0.0, -0.01649, 0.1424));
  return t;
}

}  // namespace

int main() {
  const double deg = M_PI / 180.0;
  const Eigen::Affine3d f_t_ee = flangeToTip();

  std::cout << "home posture" << std::endl;
  const Vector7d home = (Vector7d() << 0.0, -M_PI_4, 0.0, -3.0 * M_PI_4, 0.0, M_PI_2, M_PI_4).finished();
  check(std::abs(arm_angle::psi(home)) < 1e-9, "arm angle 0 (elbow up) at q_home");
  const Eigen::Affine3d flange = arm_angle::frames(home)[7];
  check(std::abs(flange.linear().col(2).z() + 1.0) < 1e-9, "flange z axis points down at q_home");

  // Start postures from the robot logs and posture.py's arm angle for them.
  struct Start {
    const char* name;
    Vector7d q;
    double psi_deg;
  };
  const Start starts[] = {
      {"ts21_rect2", (Vector7d() << 0.6815765461, 0.6022888055, -0.7728686304, -2.303996147, 0.8509880692, 2.60278429, 0.5327154456).finished(), -23.64},
      {"ts21_rect6_tight", (Vector7d() << 0.8084541529, 0.7970074303, -0.9122139977, -2.141119442, 1.005853167, 2.426132972, 1.554099583).finished(), -34.90},
      {"ts21_hex_above5", (Vector7d() << 1.354906647, 1.134662163, -1.224071056, -2.194147639, 1.37593522, 2.093721555, -1.61477603).finished(), -59.52},
      {"ts21_hex1", (Vector7d() << 0.01724270408, 0.4352884491, 0.07364518648, -2.311284749, -0.1010508095, 2.748082044, -0.7170609399).finished(), 1.80},
      {"ts21_tri1", (Vector7d() << 0.3083061999, 0.4567109803, -0.3197701789, -2.314298689, 0.3306780472, 2.734073773, -0.3344031391).finished(), -8.08},
  };

  std::cout << "Jacobian against finite differences of the FK (ts21_rect2)" << std::endl;
  {
    const Vector7d q = starts[0].q;
    const arm_angle::Matrix67d j = arm_angle::jacobian(q, f_t_ee);
    arm_angle::Matrix67d numeric;
    const double h = 1e-7;
    for (int i = 0; i < 7; ++i) {
      Vector7d a = q;
      a(i) += h;
      numeric.col(i) = arm_angle::poseError(arm_angle::tcp(a, f_t_ee), arm_angle::tcp(q, f_t_ee)) / h;
    }
    check((j - numeric).cwiseAbs().maxCoeff() < 1e-5, "geometric Jacobian = d(pose)/dq");
    const Vector7d n = arm_angle::selfMotion(q, f_t_ee);
    check((j * n).norm() < 1e-9 && std::abs(n.norm() - 1.0) < 1e-12, "self-motion: unit joint velocity, no TCP twist");
    check(arm_angle::gradient(q).dot(n) > 0.1, "self-motion turns the arm angle positive");
  }

  for (const Start& start : starts) {
    std::cout << start.name << std::endl;
    const double psi = arm_angle::psi(start.q);
    check(std::abs(psi / deg - start.psi_deg) < 0.01, "arm angle " + std::to_string(psi / deg) + " deg = posture.py's");
    const Eigen::Affine3d pose = arm_angle::tcp(start.q, f_t_ee);
    try {
      const arm_angle::Path path = arm_angle::walk(start.q, f_t_ee, 0.0, 0.15);
      const Vector7d q0 = path.q.back();
      const Eigen::Matrix<double, 6, 1> e = arm_angle::poseError(pose, arm_angle::tcp(q0, f_t_ee));
      check(std::abs(arm_angle::psi(q0)) < 1e-6 && e.norm() < 1e-9,
            "to arm angle 0 in " + std::to_string(path.q.size()) + " steps, TCP pose kept; elbow moves " +
                std::to_string((arm_angle::frames(q0)[3].translation() - arm_angle::frames(start.q)[3].translation())
                                   .norm() * 1e3) + " mm");
      std::printf("        q at 0 (deg):");
      for (int i = 0; i < 7; ++i) {
        std::printf(" %+7.2f", q0(i) / deg);
      }
      std::printf("\n");
      for (const double target : {10.0, -10.0}) {
        const arm_angle::Path side = arm_angle::walk(q0, f_t_ee, target * deg, 0.15);
        check(std::abs(arm_angle::psi(side.q.back()) - target * deg) < 1e-6,
              "elbow-sweep to " + std::to_string(target) + " deg within the joint limits");
      }
    } catch (const std::exception& ex) {
      check(false, std::string("self-motion: ") + ex.what());
    }
  }

  std::cout << "posture move legs (ts21_rect2): up 20 mm, to arm angle -25 deg, down" << std::endl;
  {
    const Vector7d q = starts[0].q;
    const Eigen::Affine3d pose = arm_angle::tcp(q, f_t_ee);
    const arm_angle::Path up = arm_angle::lift(q, f_t_ee, 0.02, 0.15);
    const arm_angle::Path turn = arm_angle::walk(up.q.back(), f_t_ee, -25.0 * deg, 0.15, 0.002);
    const arm_angle::Path down = arm_angle::lift(turn.q.back(), f_t_ee, -0.02, 0.15);
    const Eigen::Affine3d top = arm_angle::tcp(up.q.back(), f_t_ee);
    check(std::abs(top.translation().z() - pose.translation().z() - 0.02) < 1e-9 &&
              (top.translation().head<2>() - pose.translation().head<2>()).norm() < 1e-9,
          "up: the tip 20 mm straight up");
    check(arm_angle::poseError(pose, arm_angle::tcp(down.q.back(), f_t_ee)).norm() < 1e-9,
          "down: back at the start pose");
    check(std::abs(arm_angle::psi(down.q.back()) / deg + 25.0) < 0.5,
          "arm angle after the down leg " + std::to_string(arm_angle::psi(down.q.back()) / deg) + " deg (-25 +- 0.5)");
    double step = 0.0;
    for (const arm_angle::Path* leg : {&up, &turn, &down}) {
      for (size_t i = 1; i < leg->q.size(); ++i) {
        step = std::max(step, (leg->q[i] - leg->q[i - 1]).norm());
      }
    }
    check(step < 0.01, "joint steps along the legs at most " + std::to_string(step) + " rad");
  }

  std::cout << "joint limit: a walk that runs into one fails" << std::endl;
  {
    bool threw = false;
    try {
      arm_angle::walk(starts[0].q, f_t_ee, 170.0 * deg, 0.15);
    } catch (const std::exception& ex) {
      threw = true;
      std::cout << "        (" << ex.what() << ")" << std::endl;
    }
    check(threw, "walk to 170 deg throws");
  }

  std::cout << "link6ToFlange matches frames(q)[5].inverse() * frames(q)[7]" << std::endl;
  {
    for (const double q7 : {-2.4, -0.8, 0.0, 0.785, 2.1}) {
      Vector7d q = starts[0].q;
      q(6) = q7;
      const auto f = arm_angle::frames(q);
      const Eigen::Affine3d expected = f[5].inverse() * f[7];
      const Eigen::Affine3d actual = arm_angle::link6ToFlange(q7);
      check((expected.matrix() - actual.matrix()).norm() < 1e-12,
            "link6ToFlange exact at q7=" + std::to_string(q7));
    }
  }

  std::cout << "calibrated joint offsets (dq) in walk, line, and lift" << std::endl;
  {
    const Vector7d dq = (Vector7d() << 0.0, -0.002435, 0.004534, -0.003619, 0.007163, -0.008342, 0.0).finished();
    const Vector7d q_meas = starts[0].q;
    const Eigen::Affine3d p0 = arm_angle::tcp(q_meas + dq, f_t_ee);
    const arm_angle::Path up = arm_angle::lift(q_meas, f_t_ee, 0.02, 0.15, 0.0002, dq);
    const arm_angle::Path turn = arm_angle::walk(up.q.back(), f_t_ee, 0.0, 0.15, 0.002, dq);
    const arm_angle::Path down = arm_angle::lift(turn.q.back(), f_t_ee, -0.02, 0.15, 0.0002, dq);
    check((up.q.front() - q_meas).norm() < 1e-12, "path starts at encoder q_meas (zero jump)");
    const Eigen::Affine3d p_top = arm_angle::tcp(up.q.back() + dq, f_t_ee);
    check(std::abs(p_top.translation().z() - p0.translation().z() - 0.02) < 1e-9 &&
              (p_top.translation().head<2>() - p0.translation().head<2>()).norm() < 1e-9,
          "calibrated lift moves true tip +20 mm straight up");
    check(arm_angle::poseError(p0, arm_angle::tcp(down.q.back() + dq, f_t_ee)).norm() < 1e-9,
          "calibrated walk + down returns true tip to exact start pose");
    check(std::abs(arm_angle::psi(turn.q.back() + dq)) < 1e-6, "calibrated walk reaches psi(q + dq) = 0");
  }

  std::cout << (failures == 0 ? "all passed" : std::to_string(failures) + " FAILED") << std::endl;
  return failures == 0 ? 0 : 1;
}
