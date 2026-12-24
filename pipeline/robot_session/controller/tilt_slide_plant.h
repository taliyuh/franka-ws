// The toy plant of tilt_slide_test.cpp (not physics; tilt_insertion.py is the simulation): the board top is z = 0; while
// pressing, dry friction holds the tip `lag` behind the target; the lead point dips `dip` into
// the hole only within `band` of the hole axis across the slide (the band tilt_insertion.py
// finds), where the far wall stops it and centres it; an upright peg within the clearance of
// the hole axis goes in at 10 mm/s. The yaw follows its target (first order) and, in the hole, stays
// within yaw_wall of the hole's yaw. lock: the inserted peg stops lock deep until the tilt has moved
// 0.006 rad from where it locked (the 0.2 mm L-hole's press fit at its yaw limit, freed by a tilt
// wiggle in simulation); yaw_key: it stops yaw_key deep until its yaw is within 0.3 deg of the hole's;
// wall_lock: it stops wall_lock deep while its yaw target is 0.3 deg or more off its yaw (the target's
// torque presses it into a wall: the L-shape wedged at the 0.2 mm hole's yaw limit in simulation).
// slope: the board top is z = slope x (tilted about y; the robot's 2026-11-19 rectangle holes ~1 deg). slot: the
// hole goes on along +x (no far wall: the lead slides on dipped). caught: the tip does not move sideways in the
// move between lines (a peg caught on the board). tilted_hole: the hole's axis is the tilted board's normal (an
// upright peg goes in only along it).

#pragma once

#include <algorithm>
#include <cmath>

#include "tilt_slide.h"

namespace tilt_slide_test {

struct Plant {
  Eigen::Vector2d hole{0.0145, 0.0};  // tip centre 14.5 mm before it
  double hole_radius = 0.006015;
  double peg_radius = 0.006;
  double band = 0.0006;
  double dip = 0.0003;
  double lag = 0.0012;
  bool board = true;
  bool jam = false;  // the upright peg never goes in
  int jams_left = 0;  // ... in its next this many entries (an aligned peg at the hole, then lifted off)
  bool jam_seen = false;
  double wedge = 0.0;  // > 0: the peg wedges this deep until an upward push lifts it 1 mm
  bool wedged = false, freed = false;
  double stiction = 0.0;  // > 0: z moves only when the target is this far off (Coulomb, z spring)
  double tilt_stiction = 0.0;  // > 0: the tilt moves only when its target is this far off (rad; joint stiction)
  double model_bias = 0.0;  // N added to the force estimate's z everywhere (the load model's error)
  // The tip sits z_bias above its target, the press feed-forward does not move it (robot 2026-11-21, triangle_c1mm
  // near the base: 1.7 mm; the vertex slid above the board). Without stiction only; not once in the hole.
  double z_bias = 0.0;
  // With stiction: the feed-forward shifts the z spring's rest (force / 1000 N/m), so an upward force
  // frees a stuck lift. sticky_air: a stuck tip in the air shows friction_fext of the spring force in
  // the force estimate (robot: 45-70 %), a press without a board does not drop it, and the stiction
  // lets go in the slide (the moving joints): the stall taken for contact, then the slide sinks.
  bool sticky_air = false;
  double friction_fext = 0.7;
  double yaw = 0.0;  // rad about z
  double hole_yaw = 0.0;
  double yaw_wall = 0.035;  // rad
  double lock = 0.0;
  bool locked = false, unlocked = false;
  double lock_phi = 0.0;
  double yaw_key = 0.0;
  double wall_lock = 0.0;
  double yaw_target = 0.0;
  double slope = 0.0;
  bool slot = false;
  bool caught = false;
  bool tilted_hole = false;

  Eigen::Vector3d p{0.0, 0.0, 0.002};
  double phi = 0.0;
  double z_free = 0.002;
  bool dipped = false;
  bool inserted = false;
  double aligned = 0.0;  // s upright within 0.004 rad (passing through it while turning does not insert)

  Eigen::Matrix3d rotation(const Eigen::Matrix3d& start) const {
    return Eigen::AngleAxisd(phi, Eigen::Vector3d::UnitY()).toRotationMatrix() *
           Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() * start;
  }

  void step(double dt, const tilt_slide::Command& c, const Eigen::Matrix3d& start) {
    // Commanded tilt about +y (slide direction +x) and yaw about z.
    const Eigen::Matrix3d r = c.rotation_d * start.transpose();
    const double yaw_d = std::atan2(r(1, 0) - r(0, 1), r(0, 0) + r(1, 1));
    const Eigen::AngleAxisd commanded(r * Eigen::AngleAxisd(-yaw_d, Eigen::Vector3d::UnitZ()).toRotationMatrix());
    const double phi_d = commanded.angle() * commanded.axis().y();
    yaw += (yaw_d - yaw) * dt / 0.05;
    yaw_target = yaw_d;
    if (inserted) {
      yaw = std::clamp(yaw, hole_yaw - yaw_wall, hole_yaw + yaw_wall);
    }
    if (tilt_stiction > 0.0) {
      phi = std::clamp(phi, phi_d - tilt_stiction, phi_d + tilt_stiction);
    } else {
      phi += (phi_d - phi) * dt / 0.05;
    }
    if (stiction > 0.0) {
      const double rest = c.p_d.z() - c.force / 1000.0;
      const double s = sticky_air && c.phase == tilt_slide::kSlide ? 0.0 : stiction;
      z_free = std::clamp(z_free, rest - s, rest + s);
    } else {
      z_free += (c.p_d.z() + (inserted ? 0.0 : z_bias) - z_free) * dt / 0.3;
    }
    if (!board && c.force > 0.0 && !sticky_air) {
      z_free -= 0.01 * c.force * dt;  // a press with nothing under the tip drops it
    }
    if (z_free > dip_support() + 0.0005) {
      dipped = false;  // lifted off
      if (jam_seen) {
        --jams_left;
        jam_seen = false;
      }
    }

    const bool pressing = board && c.force > 0.0 && z_free <= support() + 1e-9;
    Eigen::Vector2d xy = p.head<2>();
    const Eigen::Vector2d target = c.p_d.head<2>();
    if (inserted) {
      xy = hole + (xy - hole).normalized() * std::min((xy - hole).norm(), hole_radius - peg_radius);
    } else if (pressing) {
      const Eigen::Vector2d e = target - xy;
      if (e.norm() > lag) {
        xy = target - lag * e.normalized();
      }
    } else if (!(caught && c.phase == tilt_slide::kMove)) {
      xy += (target - xy) * dt / 0.05;
    }

    // Lead point (+x edge of the tip face) and the far wall.
    Eigen::Vector2d lead(xy.x() + peg_radius * std::cos(phi), xy.y());
    const bool over = std::abs(lead.y() - hole.y()) < band &&
                      ((lead - hole).norm() < hole_radius || (slot && lead.x() > hole.x()));
    if (dipped && !over && lead.x() <= hole.x() && (lead - hole).norm() > hole_radius) {
      dipped = false;  // slid back out over the near rim (a spiral)
    } else if (board && !inserted && (over || dipped) && z_free <= dip_support() + 1e-9) {
      dipped = true;
      if (!slot && ((lead - hole).norm() > hole_radius || lead.x() > hole.x())) {
        lead.y() = hole.y();  // the curved far wall centres the lead
        lead.x() = std::min(lead.x(), hole.x() + hole_radius);
      }
      xy = Eigen::Vector2d(lead.x() - peg_radius * std::cos(phi), lead.y());
    }
    p.head<2>() = xy;
    aligned = std::abs(phi + (tilted_hole ? std::asin(slope) : 0.0)) < 0.004 ? aligned + dt : 0.0;
    if (board && !inserted && z_free <= support() + 1e-9 && aligned >= 0.2 &&
        (xy - hole).norm() < hole_radius - peg_radius + 2e-6) {
      if (jam || jams_left > 0) {
        jam_seen = jams_left > 0;
      } else {
        inserted = true;
      }
    }
    if (inserted && lock > 0.0 && !unlocked && p.z() <= -lock) {
      if (!locked) {
        locked = true;
        lock_phi = phi;
      }
      unlocked = std::abs(phi - lock_phi) > 0.006;
    } else if (inserted && wall_lock > 0.0 && p.z() <= -wall_lock && std::abs(yaw_target - yaw) >= 0.3 * M_PI / 180.0) {
      // pressed into the wall by the yaw target
    } else if (inserted && yaw_key > 0.0 && p.z() <= -yaw_key && std::abs(yaw - hole_yaw) > 0.3 * M_PI / 180.0) {
      // keyed: not deeper at this yaw
    } else if (inserted && wedge > 0.0 && !freed) {
      p.z() = c.force < 0.0 ? p.z() + 0.005 * dt : std::max(p.z() - 0.01 * dt, -wedge);
      wedged = wedged || p.z() <= -wedge;
      freed = wedged && p.z() > -wedge + 0.001;
    } else if (inserted) {
      p.z() = std::max(p.z() - 0.01 * dt, -0.02);
    } else {
      p.z() = board ? std::max(z_free, support()) : z_free;
    }
  }

  // The board's push: the z spring (1000 N/m) plus the press when the tip rests on it.
  double f_ext_z(const tilt_slide::Command& c) const {
    const bool on = board && !inserted && p.z() <= support() + 1e-9;
    const double friction = sticky_air && !on ? friction_fext * 1000.0 * (p.z() - c.p_d.z()) : 0.0;
    return model_bias + friction + (on ? 1000.0 * std::max(0.0, p.z() - c.p_d.z()) + c.force : 0.0);
  }
  double support() const { return (dipped ? -dip : 0.0) + dip_support(); }
  double dip_support() const {
    const Eigen::Vector2d lead(p.x() + peg_radius * std::cos(phi), p.y());
    return peg_radius * std::sin(phi) + slope * lead.x();
  }
};

}  // namespace tilt_slide_test
