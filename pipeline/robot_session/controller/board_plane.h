// Board plane from contact points: weighted least squares z = h + g . xy with a ridge on the slope g, as
// peg_board_env/board_plane.py (2026-11-19). On the robot the tip went 15-22 um lower per mm of slide at the
// rectangle holes (the board tilted ~1 deg in the base frame, logs/ts21_rect*), and against one board height the
// lead drifted past the 0.1 mm dip threshold within 5-7 mm of slide; the plane's height under the lead is the
// reference instead.
// Each sample (weight in s of contact) first scales the statistics by exp(-weight / memory): the plane is that
// many seconds of contact long. The ridge is span^2 per unit weight: the slope only along directions the samples
// spread over more than ~span, however long the contact (a total ridge shrank per unit weight and a line's ~0.05 mm
// wobble across it set a 3 deg slope across a 0.4 deg board in simulation, 2026-11-19). xy is taken relative to the
// first sample (base-frame coordinates are ~0.5 m, their squares would swamp the mm-scale spread).

#pragma once

#include <cmath>
#include <stdexcept>

#include <Eigen/Core>

namespace board_plane {

class BoardPlane {
 public:
  BoardPlane(double memory, double span) : memory_(memory), ridge_(span * span) {
    if (!(memory > 0.0) || !(span > 0.0)) {
      throw std::runtime_error("board plane: memory and span must be positive");
    }
  }

  void add(const Eigen::Vector2d& xy, double z, double weight) {
    if (!(weight >= 0.0) || !std::isfinite(z) || !xy.allFinite()) {
      throw std::runtime_error("board plane: a sample needs a weight >= 0 and a finite point");
    }
    if (s_(0) == 0.0) {
      origin_ = xy;
    }
    const Eigen::Vector2d r = xy - origin_;
    Eigen::Matrix<double, 9, 1> sample;
    sample << 1.0, r.x(), r.y(), z, r.x() * r.x(), r.x() * r.y(), r.y() * r.y(), r.x() * z, r.y() * z;
    s_ = std::exp(-weight / memory_) * s_ + weight * sample;
  }

  bool known() const { return s_(0) > 0.0; }

  double height(const Eigen::Vector2d& xy) const {
    const Eigen::Vector3d fit = this->fit();
    const Eigen::Vector2d r = xy - origin_;
    return fit(0) + fit(1) * r.x() + fit(2) * r.y();
  }

  // dz/dx, dz/dy.
  Eigen::Vector2d slope() const { return fit().tail<2>(); }

 private:
  // (height at the origin, dz/dx, dz/dy).
  Eigen::Vector3d fit() const {
    if (!known()) {
      throw std::runtime_error("board plane: no samples");
    }
    const double w = s_(0);
    const double mx = s_(1) / w, my = s_(2) / w, mz = s_(3) / w;
    const double cxx = s_(4) / w - mx * mx, cxy = s_(5) / w - mx * my, cyy = s_(6) / w - my * my;
    const double cxz = s_(7) / w - mx * mz, cyz = s_(8) / w - my * mz;
    const double a = cxx + ridge_, b = cxy, d = cyy + ridge_;
    const double det = a * d - b * b;
    const double gx = (d * cxz - b * cyz) / det;
    const double gy = (a * cyz - b * cxz) / det;
    return Eigen::Vector3d(mz - gx * mx - gy * my, gx, gy);
  }

  double memory_;
  double ridge_;
  Eigen::Vector2d origin_ = Eigen::Vector2d::Zero();
  Eigen::Matrix<double, 9, 1> s_ = Eigen::Matrix<double, 9, 1>::Zero();
};

}  // namespace board_plane
