// Nominal Panda kinematics and the arm angle: the one free posture of the 7-joint arm at a fixed tip pose.
//
// The arm angle psi is the angle about the shoulder-wrist line between the plane through that line and the
// elbow and the vertical plane through it: 0 = elbow straight up, + = counter-clockwise looking from the
// shoulder to the wrist. Shoulder, elbow and wrist are the origins of the DH frames of joints 2, 4 and 6.
// (posture.py is the same in Python.)
//
// Why: the robot's tip pose comes from the joint angles through its kinematic model, and that model's errors
// depend on the joint angles. The same tip pose reached with another elbow posture is reported somewhere
// else (robot 2026-11-21: the board top seen 0.6 mm apart at one spot, the arm angle 3 deg apart, after hand
// guiding). peg_search holds psi at a fixed value (--arm-angle-deg) with a null-space task, so the posture
// is a function of the tip pose only and the errors repeat from run to run.
//
// The FK is libfranka's documented DH (Craig convention); peg_search checks it against O_T_EE at the start.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace arm_angle {

using Vector7d = Eigen::Matrix<double, 7, 1>;
using Matrix67d = Eigen::Matrix<double, 6, 7>;

// Panda joint limits (rad).
inline const Vector7d kQMin = (Vector7d() << -2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973).finished();
inline const Vector7d kQMax = (Vector7d() << 2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973).finished();

// a_{i-1}, d_i, alpha_{i-1}; the flange is d 0.107 past joint 7.
constexpr std::array<std::array<double, 3>, 7> kDh{{{{0.0, 0.333, 0.0}},
                                                    {{0.0, 0.0, -M_PI / 2}},
                                                    {{0.0, 0.316, M_PI / 2}},
                                                    {{0.0825, 0.0, M_PI / 2}},
                                                    {{-0.0825, 0.384, -M_PI / 2}},
                                                    {{0.0, 0.0, M_PI / 2}},
                                                    {{0.088, 0.0, M_PI / 2}}}};
constexpr double kFlangeD = 0.107;

inline Eigen::Affine3d link(double a, double d, double alpha, double theta) {
  Eigen::Affine3d t = Eigen::Affine3d::Identity();
  t.rotate(Eigen::AngleAxisd(alpha, Eigen::Vector3d::UnitX()));
  t.translate(Eigen::Vector3d(a, 0.0, 0.0));
  t.rotate(Eigen::AngleAxisd(theta, Eigen::Vector3d::UnitZ()));
  t.translate(Eigen::Vector3d(0.0, 0.0, d));
  return t;
}

// O_T_1 ... O_T_7, O_T_F.
inline std::array<Eigen::Affine3d, 8> frames(const Vector7d& q) {
  std::array<Eigen::Affine3d, 8> out;
  Eigen::Affine3d t = Eigen::Affine3d::Identity();
  for (int i = 0; i < 7; ++i) {
    t = t * link(kDh[i][0], kDh[i][1], kDh[i][2], q(i));
    out[i] = t;
  }
  out[7] = t * link(0.0, kFlangeD, 0.0, 0.0);
  return out;
}

// Base -> TCP; f_t_ee is the flange -> TCP transform (libfranka's F_T_EE).
inline Eigen::Affine3d tcp(const Vector7d& q, const Eigen::Affine3d& f_t_ee) {
  return frames(q)[7] * f_t_ee;
}

// panda_link6 -> flange (panda_link8) at joint 7 angle q7. Used to map a link6-mounted camera payload into the
// flange frame for libfranka's setLoad().
inline Eigen::Affine3d link6ToFlange(double q7) {
  return link(kDh[6][0], kDh[6][1], kDh[6][2], q7) * link(0.0, kFlangeD, 0.0, 0.0);
}

// Geometric Jacobian at the TCP, base frame: rows linear (TCP velocity), angular.
inline Matrix67d jacobian(const Vector7d& q, const Eigen::Affine3d& f_t_ee) {
  const auto f = frames(q);
  const Eigen::Vector3d p = (f[7] * f_t_ee).translation();
  Matrix67d j;
  for (int i = 0; i < 7; ++i) {
    const Eigen::Vector3d z = f[i].linear().col(2);
    j.block<3, 1>(0, i) = z.cross(p - f[i].translation());
    j.block<3, 1>(3, i) = z;
  }
  return j;
}

// rad. Fails where it is undefined (shoulder-wrist line near vertical, arm near straight).
inline double psi(const Vector7d& q) {
  const auto f = frames(q);
  const Eigen::Vector3d s = f[1].translation(), e = f[3].translation(), w = f[5].translation();
  const Eigen::Vector3d u = (w - s).normalized();
  const Eigen::Vector3d z = Eigen::Vector3d::UnitZ();
  if (std::abs(u.dot(z)) > 0.95) {
    throw std::runtime_error("arm angle: shoulder-wrist line within 18 deg of vertical (undefined there)");
  }
  const Eigen::Vector3d v = (z - u.dot(z) * u).normalized();
  Eigen::Vector3d el = e - s;
  el -= el.dot(u) * u;
  if (el.norm() < 0.05) {
    throw std::runtime_error("arm angle: elbow within 5 cm of the shoulder-wrist line (arm near straight)");
  }
  return std::atan2(u.dot(v.cross(el)), v.dot(el));
}

// d psi / d q, central differences.
inline Vector7d gradient(const Vector7d& q) {
  constexpr double h = 1e-6;
  Vector7d g;
  for (int i = 0; i < 7; ++i) {
    Vector7d a = q, b = q;
    a(i) += h;
    b(i) -= h;
    g(i) = std::remainder(psi(a) - psi(b), 2.0 * M_PI) / (2.0 * h);
  }
  return g;
}

// Unit joint velocity that leaves the TCP pose unchanged (the self-motion), turning psi positive.
inline Vector7d selfMotion(const Vector7d& q, const Eigen::Affine3d& f_t_ee) {
  const Eigen::JacobiSVD<Matrix67d> svd(jacobian(q, f_t_ee), Eigen::ComputeFullV);
  if (svd.singularValues()(5) < 1e-3 * svd.singularValues()(0)) {
    throw std::runtime_error("arm angle: Jacobian near singular");
  }
  Vector7d n = svd.matrixV().col(6);
  if (gradient(q).dot(n) < 0.0) {
    n = -n;
  }
  return n;
}

// Base-frame pose error target - current: position, rotation vector.
inline Eigen::Matrix<double, 6, 1> poseError(const Eigen::Affine3d& target, const Eigen::Affine3d& current) {
  Eigen::Matrix<double, 6, 1> e;
  e.head<3>() = target.translation() - current.translation();
  const Eigen::AngleAxisd aa(target.linear() * current.linear().transpose());
  e.tail<3>() = aa.angle() * aa.axis();
  return e;
}

struct Path {
  std::vector<double> psi;     // rad, monotonic from the start
  std::vector<Vector7d> q;     // joint angles, same TCP pose throughout
};

// The self-motion from measured joints q_start (calibrated TCP pose tcp(q + dq) kept) until psi(q + dq) reaches
// psi_target; joint steps of at most `step` rad. Returns encoder-space joint angles q_meas checked against encoder
// joint limits. Fails if a joint comes within `margin` of its limit or psi stops responding to the self-motion.
inline Path walk(const Vector7d& q_start, const Eigen::Affine3d& f_t_ee, double psi_target, double margin = 0.1,
                 double step = 0.005, const Vector7d& dq = Vector7d::Zero()) {
  const Eigen::Affine3d pose = tcp(q_start + dq, f_t_ee);
  Path path;
  Vector7d q = q_start;
  double angle = psi(q + dq);
  path.psi.push_back(angle);
  path.q.push_back(q);
  for (int k = 0; k < 20000; ++k) {
    const double remaining = std::remainder(psi_target - angle, 2.0 * M_PI);
    if (std::abs(remaining) < 1e-7) {
      return path;
    }
    const Vector7d n = selfMotion(q + dq, f_t_ee);
    const double rate = gradient(q + dq).dot(n);  // d psi per rad of joint motion
    if (rate < 0.1) {
      throw std::runtime_error("arm angle: psi barely moves with the self-motion at psi " +
                               std::to_string(angle * 180.0 / M_PI) + " deg");
    }
    const double ds = std::clamp(remaining / rate, -step, step);
    q += ds * n;
    // Back onto the pose (Gauss-Newton, minimum-norm steps).
    for (int it = 0; it < 5; ++it) {
      const Eigen::Matrix<double, 6, 1> e = poseError(pose, tcp(q + dq, f_t_ee));
      if (e.norm() < 1e-12) {
        break;
      }
      q += jacobian(q + dq, f_t_ee).completeOrthogonalDecomposition().solve(e);
    }
    const Eigen::Matrix<double, 6, 1> e = poseError(pose, tcp(q + dq, f_t_ee));
    if (e.norm() > 1e-9) {
      throw std::runtime_error("arm angle: self-motion left the TCP pose");
    }
    for (int i = 0; i < 7; ++i) {
      if (q(i) < kQMin(i) + margin || q(i) > kQMax(i) - margin) {
        throw std::runtime_error("arm angle: joint " + std::to_string(i + 1) + " reaches " + std::to_string(q(i)) +
                                 " rad (within " + std::to_string(margin) + " of its limit) at psi " +
                                 std::to_string(psi(q + dq) * 180.0 / M_PI) + " deg, short of " +
                                 std::to_string(psi_target * 180.0 / M_PI) + " deg");
      }
    }
    const double next = path.psi.back() + std::remainder(psi(q + dq) - path.psi.back(), 2.0 * M_PI);
    if ((next - path.psi.back()) * remaining <= 0.0) {
      throw std::runtime_error("arm angle: psi not monotonic along the self-motion");
    }
    angle = next;
    path.psi.push_back(angle);
    path.q.push_back(q);
  }
  throw std::runtime_error("arm angle: self-motion did not reach the target psi");
}

// Straight in joint space from a to b, steps of at most `step` rad (the TCP moves as it may).
inline Path straight(const Vector7d& a, const Vector7d& b, double step, const Vector7d& dq = Vector7d::Zero()) {
  const int n = std::max(1, static_cast<int>(std::ceil((b - a).norm() / step)));
  Path path;
  for (int k = 0; k <= n; ++k) {
    const Vector7d q = a + (b - a) * static_cast<double>(k) / n;
    path.psi.push_back(psi(q + dq));
    path.q.push_back(q);
  }
  return path;
}

// The calibrated TCP (tcp(q + dq)) along a straight line by `offset` (base frame), its orientation turned (slerp) from
// the start's to `rotation` (NaN entries: kept), minimum-norm joint steps; returns encoder-space q_meas.
inline Path line(const Vector7d& q_start, const Eigen::Affine3d& f_t_ee, const Eigen::Vector3d& offset,
                 const Eigen::Matrix3d& rotation, double margin = 0.1, double step = 0.0002,
                 const Vector7d& dq = Vector7d::Zero()) {
  const Eigen::Affine3d pose = tcp(q_start + dq, f_t_ee);
  const bool turn = rotation.allFinite();
  const Eigen::Quaterniond r0(pose.linear());
  const Eigen::Quaterniond r1 = turn ? Eigen::Quaterniond(rotation) : r0;
  const int n = std::max({1, static_cast<int>(std::ceil(offset.norm() / step)),
                          static_cast<int>(std::ceil(r0.angularDistance(r1) / 0.002))});
  Path path;
  Vector7d q = q_start;
  path.psi.push_back(psi(q + dq));
  path.q.push_back(q);
  for (int k = 1; k <= n; ++k) {
    Eigen::Affine3d target = pose;
    target.translation() += offset * k / n;
    target.linear() = r0.slerp(static_cast<double>(k) / n, r1).toRotationMatrix();
    for (int it = 0; it < 5; ++it) {
      const Eigen::Matrix<double, 6, 1> e = poseError(target, tcp(q + dq, f_t_ee));
      if (e.norm() < 1e-12) {
        break;
      }
      q += jacobian(q + dq, f_t_ee).completeOrthogonalDecomposition().solve(e);
    }
    if (poseError(target, tcp(q + dq, f_t_ee)).norm() > 1e-9) {
      throw std::runtime_error("arm angle: the straight move did not reach its pose");
    }
    for (int i = 0; i < 7; ++i) {
      if (q(i) < kQMin(i) + margin || q(i) > kQMax(i) - margin) {
        throw std::runtime_error("arm angle: joint " + std::to_string(i + 1) + " within " + std::to_string(margin) +
                                 " rad of its limit in the straight move");
      }
    }
    path.psi.push_back(psi(q + dq));
    path.q.push_back(q);
  }
  return path;
}

// The calibrated TCP straight up by dz (down if negative) at its orientation.
inline Path lift(const Vector7d& q_start, const Eigen::Affine3d& f_t_ee, double dz, double margin = 0.1,
                 double step = 0.0002, const Vector7d& dq = Vector7d::Zero()) {
  return line(q_start, f_t_ee, Eigen::Vector3d(0.0, 0.0, dz), Eigen::Matrix3d::Constant(std::nan("")), margin, step,
              dq);
}

}  // namespace arm_angle
