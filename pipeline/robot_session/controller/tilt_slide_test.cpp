// Checks tilt_slide.h's phases against a toy plant (no robot, no libfranka):
//   ./build/tilt_slide_test (CMakeLists.txt), or g++ -std=c++17 -O2 -I/usr/include/eigen3 controller/tilt_slide_test.cpp
// Toy plant (not physics; tilt_insertion.py is the simulation): the board top is z = 0; while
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
// upright peg goes in only along it). pit: the board top is pit_depth lower within pit_radius of pit (a hole or an
// edge under a probe point).

#include <algorithm>
#include <cstdio>
#include <iostream>

#include "tilt_slide.h"

namespace {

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
  bool in_hole = false;  // starts inserted; a target above the tip lifts it out
  bool stuck = false;  // and the hole holds it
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
  double fk_tilt = 0.0;  // rad about y: the kinematics' error (reported = true + fk_tilt; commands likewise)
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
  Eigen::Vector2d pit{0.0, 0.0};
  double pit_radius = 0.0;
  double pit_depth = 0.0;

  Eigen::Vector3d p{0.0, 0.0, 0.002};
  double phi = 0.0;
  double z_free = 0.002;
  bool dipped = false;
  bool inserted = false;
  double aligned = 0.0;  // s upright within 0.004 rad (passing through it while turning does not insert)

  Eigen::Matrix3d rotation(const Eigen::Matrix3d& start) const {
    return Eigen::AngleAxisd(phi + fk_tilt, Eigen::Vector3d::UnitY()).toRotationMatrix() *
           Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() * start;
  }

  void step(double dt, const tilt_slide::Command& c, const Eigen::Matrix3d& start) {
    // Commanded tilt about +y (slide direction +x) and yaw about z.
    const Eigen::Matrix3d r = c.rotation_d * start.transpose();
    const double yaw_d = std::atan2(r(1, 0) - r(0, 1), r(0, 0) + r(1, 1));
    const Eigen::AngleAxisd commanded(r * Eigen::AngleAxisd(-yaw_d, Eigen::Vector3d::UnitZ()).toRotationMatrix());
    const double phi_d = commanded.angle() * commanded.axis().y() - fk_tilt;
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
    if (inserted && in_hole && stuck) {
      // held in the hole
    } else if (inserted && in_hole && z_free > p.z()) {
      p.z() = z_free;
      if (p.z() > 0.0) {
        inserted = in_hole = false;
      }
    } else if (inserted && lock > 0.0 && !unlocked && p.z() <= -lock) {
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
    return peg_radius * std::sin(phi) + slope * lead.x() - ((lead - pit).norm() < pit_radius ? pit_depth : 0.0);
  }
};

int run(const char* name, Plant plant, tilt_slide::Config config, int expect_line, int expect_outcome) {
  const Eigen::Matrix3d start = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
  const double dt = 0.001;
  tilt_slide::Command c{};
  int steps = 0;
  std::vector<int> outcomes;
  double stall_depth = 0.0;
  try {
    tilt_slide::TiltSlide ts(config, plant.p, plant.rotation(start));
    Eigen::Vector3d previous = plant.p;
    while (!c.finished) {
      tilt_slide::Vector6d twist = tilt_slide::Vector6d::Zero();
      twist.head<3>() = (plant.p - previous) / dt;
      previous = plant.p;
      c = ts.step(dt, plant.p, plant.rotation(start), twist, plant.f_ext_z(c));
      plant.step(dt, c, start);
      if (++steps > 600000) {
        std::printf("%s: FAIL, still running at phase %d\n", name, c.phase);
        return 1;
      }
    }
    outcomes = ts.outcomes();
    stall_depth = ts.stallDepth();
  } catch (const std::exception& e) {
    const bool ok = expect_outcome < 0;
    std::printf("%s: %s, threw \"%s\"\n", name, ok ? "ok" : "FAIL", e.what());
    return ok ? 0 : 1;
  }
  std::printf("%s: %.1f s, lines:", name, steps * dt);
  for (int o : outcomes) {
    std::printf(" %s", tilt_slide::outcomeName(o));
  }
  // expect_line < -1: at least -expect_line lines, the first with the outcome.
  const bool ok = expect_line < -1
                      ? static_cast<int>(outcomes.size()) >= -expect_line && outcomes.front() == expect_outcome
                      : static_cast<int>(outcomes.size()) == expect_line + 1 && outcomes.back() == expect_outcome;
  std::printf(", tip z %.2f mm, stall depth %.0f um -> %s\n", plant.p.z() * 1e3, stall_depth * 1e6,
              ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

// probe_only: the probe, lift to the start height, done; no lines. The probed slope must be the plant's.
int probeOnly(const char* name, Plant plant, tilt_slide::Config config, const Eigen::Vector2d& slope) {
  config.probe_only = true;
  const Eigen::Matrix3d start = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
  const double dt = 0.001;
  const Eigen::Vector3d start_p = plant.p;
  tilt_slide::Command c{};
  int steps = 0;
  tilt_slide::TiltSlide ts(config, plant.p, plant.rotation(start));
  Eigen::Vector3d previous = plant.p;
  while (!c.finished) {
    tilt_slide::Vector6d twist = tilt_slide::Vector6d::Zero();
    twist.head<3>() = (plant.p - previous) / dt;
    previous = plant.p;
    c = ts.step(dt, plant.p, plant.rotation(start), twist, plant.f_ext_z(c));
    plant.step(dt, c, start);
    if (++steps > 600000) {
      std::printf("%s: FAIL, still running at phase %d\n", name, c.phase);
      return 1;
    }
  }
  const Eigen::Vector2d g = ts.probeSlope();
  const double back = std::abs(plant.p.z() - start_p.z());
  const bool ok = ts.probed() && ts.outcomes().empty() && back < config.lift_tolerance && (g - slope).norm() < 2e-3;
  std::printf("%s: %.1f s, slope %.4f %.4f (plant %.4f %.4f), %zu lines, tip %.2f mm from the start height -> %s\n",
              name, steps * dt, g.x(), g.y(), slope.x(), slope.y(), ts.outcomes().size(), back * 1e3, ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

}  // namespace

int main() {
  tilt_slide::Config config;
  config.yaw_stiffness = 30.0;
  config.approach = 0.002;
  config.force_sign = 1.0;
  config.spiral = false;  // the lines first
  // The toy plant's geometry (tip centre 14.5 mm before the hole, a 0.6 mm band): tilt_slide.h's search
  // defaults until 2026-11-19 (its 5 mm error disc defaults: "5 mm error disc" below).
  config.lead_run_up = 0.0085;
  config.slide_length = 0.018;
  config.lines = 1;
  config.line_spacing = 0.00075;
  config.spiral_pitch = 0.003;
  config.spiral_radius = 0.006;
  config.located_radius = 0.0;  // no located search (until 2026-11-19): "located search" below
  int failures = 0;
  Plant plant;
  failures += run("hole on the line", plant, config, 0, tilt_slide::kInserted);
  plant.hole.y() = 0.0004;
  failures += run("hole 0.4 mm across", plant, config, 0, tilt_slide::kInserted);
  plant.hole.y() = 0.0009;
  failures += run("hole 0.9 mm across, 1 line", plant, config, 0, tilt_slide::kMissed);
  {
    tilt_slide::Config centred = config;  // --line-centre: the line 0.9 mm across (along a = z x d, here +y)
    centred.line_centre = 0.0009;
    failures += run("hole 0.9 mm across, 1 line, --line-centre 0.9 mm", plant, centred, 0, tilt_slide::kInserted);
    centred.line_centre = -0.0009;
    failures += run("hole 0.9 mm across, 1 line, --line-centre -0.9 mm (wrong side)", plant, centred, 0,
                    tilt_slide::kMissed);
    // --line-offsets (the belief grid's plan): the given offsets in their order, the run ends after them.
    tilt_slide::Config listed = config;
    listed.lines = 10;
    listed.line_offsets = {-0.0009, 0.0009, 0.0};
    failures += run("hole 0.9 mm across, --line-offsets -0.9 +0.9 0: the second line", plant, listed, 1,
                    tilt_slide::kInserted);
    listed.line_offsets = {-0.0009, 0.003, -0.003};
    failures += run("hole 0.9 mm across, --line-offsets missing it: 3 lines, done", plant, listed, 2,
                    tilt_slide::kMissed);
    listed.spiral = true;
    failures += run("--line-offsets with the spiral", plant, listed, 0, -1);
    listed.spiral = false;
    listed.line_offsets = {0.02};
    failures += run("--line-offsets beyond the hole error + 10 mm", plant, listed, 0, -1);
  }
  config.lines = 3;
  failures += run("hole 0.9 mm across, 3 lines", plant, config, 1, tilt_slide::kInserted);
  plant.hole.y() = -0.0009;
  failures += run("hole -0.9 mm across, 3 lines", plant, config, 2, tilt_slide::kInserted);
  plant.hole.y() = 0.003;
  failures += run("hole 3 mm across, 3 lines", plant, config, 2, tilt_slide::kMissed);
  Plant stuck;
  stuck.jam = true;
  stuck.hole.y() = 0.0004;  // within the band of line 0 (0) and line 1 (+0.75 mm)
  config.lines = 2;
  failures += run("jammed, 2 lines", stuck, config, 1, tilt_slide::kJammed);
  Plant tilted;
  tilted.tilt_stiction = 0.02;  // the upright ends ~1.1 deg tilted (simulation: ~1 deg wedged the peg)
  tilt_slide::Config one_line = config;
  one_line.lines = 1;
  failures += run("tilt stiction 0.02 rad, hold tilt correction", tilted, one_line, 0, tilt_slide::kInserted);
  tilt_slide::Config uncorrected = one_line;
  uncorrected.hold_tilt_gain = 0.0;
  failures += run("tilt stiction 0.02 rad, no correction", tilted, uncorrected, 0, tilt_slide::kJammed);
  Plant start_tilted;
  start_tilted.phi = 0.0105;  // levelling left 0.6 deg: upright is the vertical, not the start
  failures += run("start tilted 0.6 deg", start_tilted, one_line, 0, tilt_slide::kInserted);
  start_tilted.phi = 0.05;
  failures += run("start tilted 2.9 deg", start_tilted, one_line, 0, -1);
  Plant biased;
  biased.model_bias = 4.0;
  failures += run("force model bias 4 N", biased, one_line, 0, tilt_slide::kInserted);
  biased.model_bias = 10.0;
  failures += run("force model bias 10 N", biased, one_line, 0, -1);
  tilt_slide::Config no_sign = one_line;
  no_sign.force_sign = 0.0;
  failures += run("no force sign", plant, no_sign, 0, -1);
  Plant air;
  air.board = false;
  failures += run("no board", air, config, 0, -1);
  Plant sticky = air;
  sticky.stiction = 0.003;  // the descent stalls in the air: taken for contact, then the press drops it
  failures += run("no board, z stiction 3 mm", sticky, config, 0, -1);
  Plant hole;
  hole.hole = Eigen::Vector2d::Zero();
  hole.p = Eigen::Vector3d(0.0, 0.0, -0.015);
  hole.z_free = hole.p.z();
  hole.inserted = hole.in_hole = true;
  tilt_slide::Config from_hole = config;
  from_hole.lines = 3;
  from_hole.hole_depth = 0.015;
  from_hole.hole_offset = 0.0004;
  failures += run("from the hole, 0.4 mm across", hole, from_hole, 0, tilt_slide::kInserted);
  from_hole.hole_offset = 0.0009;  // lines at 0.9, 1.65, 0.15 mm from the hole axis
  failures += run("from the hole, 0.9 mm across, 3 lines", hole, from_hole, 2, tilt_slide::kInserted);
  Plant held = hole;
  held.stuck = true;
  failures += run("from the hole, stuck in it", held, from_hole, 0, -1);
  Plant lift_sticky = hole;
  lift_sticky.stiction = 0.0035;  // Kz 1000: the 7 mm stall of the robot, 2026-11-12, at half
  tilt_slide::Config lift = config;
  lift.lines = 1;
  lift.hole_depth = 0.015;
  lift.approach = 0.004;
  lift.lift_tolerance = 0.002;
  failures += run("from the hole, z stiction 3.5 mm, lift force", lift_sticky, lift, 0, tilt_slide::kInserted);
  tilt_slide::Config no_lift = lift;
  no_lift.lift_force = 0.0;
  failures += run("from the hole, z stiction 3.5 mm, no lift force", lift_sticky, no_lift, 0, -1);
  tilt_slide::Config loose = no_lift;
  loose.lift_tolerance = 0.004;
  loose.approach = 0.003;  // the lagging tip passes the tolerance 0.5 mm below the board top
  failures += run("from the hole, lift tolerance above approach, tip still in", lift_sticky, loose, 0, -1);
  Plant air_stall = air;
  air_stall.sticky_air = true;
  air_stall.stiction = 0.008;
  tilt_slide::Config one_line_unprobed = one_line;
  one_line_unprobed.probe_points = 0;  // with the probe the stuck tip throws in the probe's lift instead
  failures += run("air, stiction taken for contact, sinks at slide start", air_stall, one_line_unprobed, 0, -1);
  Plant seated = hole;
  seated.fk_tilt = 0.026;  // seated upright in the hole, the kinematics say 1.5 deg off vertical
  tilt_slide::Config seated_cfg = lift;
  seated_cfg.hold_tilt_gain = 0.0;
  failures += run("seated 1.5 deg off vertical, upright = vertical", seated, seated_cfg, 0, tilt_slide::kJammed);
  seated_cfg.start_is_upright = true;
  failures += run("seated 1.5 deg off vertical, --start-upright", seated, seated_cfg, 0, tilt_slide::kInserted);
  tilt_slide::Config by_hand = one_line;
  by_hand.start_is_upright = true;
  failures += run("--start-upright without --from-hole", plant, by_hand, 0, -1);
  {  // pipeline insert (2026-11-21): start over the hole / anywhere with --hole-xy, the located start, a given plane
    Plant above;
    above.p.head<2>() = above.hole;  // the tip over the hole (pipeline: the probe's last pose)
    tilt_slide::Config above_cfg = one_line;
    above_cfg.start_above_hole = true;
    failures += run("--start-above-hole: moves back, then the line", above, above_cfg, 0, tilt_slide::kInserted);
    above_cfg.spiral = true;
    failures += run("--start-above-hole, spiral", above, above_cfg, 0, tilt_slide::kInserted);
    above_cfg.spiral = false;
    above_cfg.hole_depth = 0.015;
    failures += run("--start-above-hole with --from-hole", hole, above_cfg, 0, -1);
    Plant anywhere;
    anywhere.p.head<2>() = Eigen::Vector2d(0.006, 0.004);
    tilt_slide::Config xy = one_line;
    xy.has_hole_xy = true;
    xy.hole_xy = anywhere.hole;
    failures += run("--hole-xy, start 9 mm off it", anywhere, xy, 0, tilt_slide::kInserted);
    xy.hole_xy = anywhere.hole + Eigen::Vector2d(0.0, 0.003);  // the vision belief 3 mm off across the slide
    failures += run("--hole-xy 3 mm off, 1 line", anywhere, xy, 0, tilt_slide::kMissed);
    tilt_slide::Config located = xy;
    located.located_radius = 0.002;
    located.has_located_xy = true;
    located.located_xy = anywhere.hole + Eigen::Vector2d(0.0, 0.0003);  // an earlier run's hold
    failures += run("--hole-xy 3 mm off, --located-xy at the hole", anywhere, located, 0, tilt_slide::kInserted);
    tilt_slide::Config no_hole = located;
    no_hole.has_hole_xy = false;
    failures += run("--located-xy without a start above the hole", anywhere, no_hole, 0, -1);
    tilt_slide::Config planed = xy;
    planed.hole_xy = anywhere.hole;
    planed.has_board_plane = true;  // the plant's board top is z = 0
    failures += run("--board-plane (no probe)", anywhere, planed, 0, tilt_slide::kInserted);
    {  // --start-in-hole (2026-11-25): the lead starts 1 mm inside the near rim (hole_radius 6.015 mm), the slide
       // ends 1 mm past the far rim; the given plane stays the reference.
      tilt_slide::Config corner_in = planed;
      corner_in.start_in_hole = true;
      corner_in.lead_run_up = anywhere.hole_radius - 0.001;
      corner_in.slide_length = corner_in.lead_run_up + anywhere.hole_radius + 0.001;
      failures += run("--start-in-hole, lead 1 mm inside the near rim", anywhere, corner_in, 0,
                      tilt_slide::kInserted);
      Plant corner_off = anywhere;
      corner_off.hole.y() = 0.0003;  // the hole 0.3 mm across the slide (the estimate's error)
      failures += run("--start-in-hole, hole 0.3 mm across", corner_off, corner_in, 0, tilt_slide::kInserted);
      tilt_slide::Config no_plane = corner_in;
      no_plane.has_board_plane = false;
      failures += run("--start-in-hole without --board-plane", anywhere, no_plane, 0, -1);
    }
    const tilt_slide::Config planed_flat = planed;
    planed.plane_slope = Eigen::Vector2d(0.05, 0.0);
    failures += run("--board-plane 2.9 deg off level", anywhere, planed, 0, -1);
    // --plunge (2026-11-21): straight down over the hole first; in -> done, on the board -> the search as before.
    tilt_slide::Config plunge = one_line;
    plunge.start_above_hole = true;
    plunge.plunge_board_z = 0.0;  // the plant's board top
    failures += run("--plunge over the hole: straight in", above, plunge, 0, tilt_slide::kInserted);
    tilt_slide::Config plunge_off = xy;
    plunge_off.hole_xy = anywhere.hole;
    plunge_off.plunge_board_z = 0.0;
    Plant beside = anywhere;
    beside.p.head<2>() = anywhere.hole + Eigen::Vector2d(0.0, 0.005);  // the tip 5 mm beside the hole
    failures += run("--plunge 5 mm beside the hole: on the board, then the line", beside, plunge_off, 0,
                    tilt_slide::kInserted);
    Plant mouth = above;
    mouth.jam = true;  // the upright peg stops in the hole mouth
    plunge.lines = 2;
    failures += run("--plunge over a jamming hole: the hold (jammed), then the search", mouth, plunge, -2, tilt_slide::kJammed);
    tilt_slide::Config high = plunge;
    high.plunge_board_z = -0.02;  // the start 22 mm above it, beyond approach + 10 mm
    failures += run("--plunge with the board 22 mm below the start", above, high, 0, -1);
    // Robot 2026-11-21 (hexagon_c3mm): the tip trails a descending target by 3-5 mm of friction in free air and the
    // force estimate shows it; lag and force alone took that for the board 15 mm above it. From 12 mm up:
    Plant air_lag = above;
    air_lag.p.z() = air_lag.z_free = 0.012;
    air_lag.stiction = 0.0045;
    air_lag.sticky_air = true;  // the stuck tip shows 70 % of the spring force in the force estimate
    tilt_slide::Config plunge_high = plunge;
    plunge_high.lines = 1;
    plunge_high.approach = 0.016;
    failures += run("--plunge from 12 mm, 4.5 mm friction lag in the air: straight in", air_lag, plunge_high, 0,
                    tilt_slide::kInserted);
    Plant air_lag_beside = air_lag;
    air_lag_beside.p.head<2>() = anywhere.hole + Eigen::Vector2d(0.0, 0.005);
    tilt_slide::Config plunge_off_high = plunge_off;
    plunge_off_high.approach = 0.016;
    failures += run("--plunge from 12 mm beside the hole, 4.5 mm friction lag: the board, then the line", air_lag_beside,
                    plunge_off_high, 0, tilt_slide::kInserted);
    tilt_slide::Config probe_high = plunge_off_high;
    probe_high.plunge_board_z = std::nan("");
    probe_high.board_z_hint = 0.0;
    probe_high.probe_points = 4;
    probe_high.probe_radius = 0.02;
    failures += run("--board-z, probe from 12 mm, 4.5 mm friction lag: the board, then the line", air_lag_beside,
                    probe_high, 0, tilt_slide::kInserted);
    tilt_slide::Config no_window = probe_high;
    no_window.board_z_hint = std::nan("");
    failures += run("same without --board-z, the air push frees the stuck tip: the board, then the line",
                    air_lag_beside, no_window, 0, tilt_slide::kInserted);
    no_window.air_push_max = 0.0;
    failures += run("same without --board-z or the air push: the stuck start taken for contact (the old failure)",
                    air_lag_beside, no_window, 0, -1);
    // Robot 2026-11-21, triangle_c1mm attempts 2-5 (after a jam, the plane known): the tip trailed the descending
    // target by ~9 mm in free air; the target used up approach + 10 mm with the tip 1.9 mm above the board, "no board
    // contact" four times. 9 mm of z stiction from 7.5 mm up, the force estimate showing 70 % of it:
    Plant friction9 = anywhere;
    friction9.p.z() = friction9.z_free = 0.0075;
    friction9.stiction = 0.009;
    friction9.sticky_air = true;
    tilt_slide::Config planed_high = planed_flat;
    planed_high.approach = 0.009;
    failures += run("--board-plane, 9 mm friction lag from 7.5 mm up: air push, tip-bounded descent", friction9,
                    planed_high, 0, tilt_slide::kInserted);
    tilt_slide::Config no_push = planed_high;
    no_push.air_push_max = 0.0;
    failures += run("same without the air push: stuck at the lead cap, taken for contact in the air (throws)",
                    friction9, no_push, 0, -1);
    Plant stuck_quiet = friction9;  // stuck for good, the force estimate quiet: the stall test ends it
    stuck_quiet.sticky_air = false;
    stuck_quiet.stiction = 0.03;
    failures += run("tip stuck 30 mm, quiet force estimate: the descent's stall test throws", stuck_quiet, planed_high,
                    0, -1);
    {  // the air push lets go once the descent ends: no push left in the press or the slide
      const Eigen::Matrix3d start = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
      Plant plant9 = friction9;
      tilt_slide::TiltSlide ts(planed_high, plant9.p, plant9.rotation(start));
      tilt_slide::Command c{};
      Eigen::Vector3d previous = plant9.p;
      double in_slide = -1.0;
      for (int steps = 0; !c.finished && steps < 600000; ++steps) {
        tilt_slide::Vector6d twist = tilt_slide::Vector6d::Zero();
        twist.head<3>() = (plant9.p - previous) / 0.001;
        previous = plant9.p;
        c = ts.step(0.001, plant9.p, plant9.rotation(start), twist, plant9.f_ext_z(c));
        plant9.step(0.001, c, start);
        if (c.phase == tilt_slide::kSlide && in_slide < 0.0) {
          in_slide = ts.airPush();
        }
      }
      const bool ok = ts.airPushPeak() > 1.0 && in_slide == 0.0;
      std::printf("air push: peak %.1f N in the descent, %.1f N at the slide start -> %s\n", ts.airPushPeak(),
                  in_slide, ok ? "ok" : "FAIL");
      failures += ok ? 0 : 1;
    }
    tilt_slide::Config bad_lead = planed_flat;
    bad_lead.descent_max_lead = bad_lead.contact_lag_cap;
    failures += run("descent max lead not above the contact lag cap", anywhere, bad_lead, 0, -1);
    // Board follow: the tip 1.7 mm above its target (the press does not bring the lead onto the board).
    Plant floating = anywhere;
    floating.z_bias = 0.0017;
    failures += run("--board-plane, the tip 1.7 mm above its target: board follow", floating, planed_flat, 0,
                    tilt_slide::kInserted);
    tilt_slide::Config no_follow = planed_flat;
    no_follow.board_follow = false;
    failures += run("same without board follow: the lead slides above the board (the robot's miss)", floating,
                    no_follow, 0, tilt_slide::kMissed);
    // --lift-at-end and the belief: a jam leaves the hold's xy (on the hole axis) and the dip; the tip back up.
    Plant jam = anywhere;
    jam.jam = true;
    tilt_slide::Config end_cfg = xy;
    end_cfg.hole_xy = jam.hole + Eigen::Vector2d(0.0, 0.0003);
    end_cfg.lift_at_end = true;
    const Eigen::Matrix3d start = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
    const double start_z = jam.p.z();
    tilt_slide::TiltSlide ts(end_cfg, jam.p, jam.rotation(start));
    tilt_slide::Command c{};
    Eigen::Vector3d previous = jam.p;
    for (int steps = 0; !c.finished && steps < 600000; ++steps) {
      tilt_slide::Vector6d twist = tilt_slide::Vector6d::Zero();
      twist.head<3>() = (jam.p - previous) / 0.001;
      previous = jam.p;
      c = ts.step(0.001, jam.p, jam.rotation(start), twist, jam.f_ext_z(c));
      jam.step(0.001, c, start);
    }
    const bool ok = c.finished && ts.outcomes().size() == 1 && ts.outcomes().back() == tilt_slide::kJammed &&
                    ts.held() && (ts.holdXy() - jam.hole).norm() < 0.0005 && ts.dipped() &&
                    std::abs(jam.p.z() - start_z) < end_cfg.lift_tolerance && ts.planeKnown();
    std::printf("--lift-at-end, jammed: hold %.2f mm from the hole, dip %s, tip %.2f mm from the start height -> %s\n",
                (ts.holdXy() - jam.hole).norm() * 1e3, ts.dipped() ? "yes" : "no", (jam.p.z() - start_z) * 1e3,
                ok ? "ok" : "FAIL");
    failures += ok ? 0 : 1;
  }
  tilt_slide::Config low = config;
  low.approach = 0.0005;
  failures += run("approach below the tilt drop", plant, low, 0, -1);
  Plant wedged;
  wedged.wedge = 0.008;
  failures += run("wedged at 8 mm, retry frees it", wedged, one_line, 0, tilt_slide::kInserted);
  tilt_slide::Config no_retry = one_line;
  no_retry.max_retries = 0;
  failures += run("wedged at 8 mm, no retries", wedged, no_retry, 0, tilt_slide::kJammed);
  // Spiral from the expected hole centre (the plant's band is 0.6 mm either side: pitch 1 mm).
  tilt_slide::Config spiral = config;
  spiral.spiral = true;
  spiral.spiral_pitch = 0.001;
  spiral.spiral_radius = 0.004;
  spiral.lines = 3;
  Plant off;
  failures += run("spiral, hole at its centre", off, spiral, 0, tilt_slide::kInserted);
  off.hole = Eigen::Vector2d(0.0145, 0.0025);
  failures += run("spiral, hole 2.5 mm across", off, spiral, 0, tilt_slide::kInserted);
  off.hole = Eigen::Vector2d(0.0125, -0.002);
  failures += run("spiral, hole 2 mm before and across", off, spiral, 0, tilt_slide::kInserted);
  off.hole = Eigen::Vector2d(0.0145, 0.012);
  failures += run("spiral, hole 12 mm across", off, spiral, 0, tilt_slide::kMissed);
  Plant spiral_jam = stuck;
  spiral_jam.hole = Eigen::Vector2d(0.0145, 0.002);
  failures += run("spiral, jammed, 2 attempts", spiral_jam, spiral, -2, tilt_slide::kJammed);
  from_hole.spiral = true;
  from_hole.spiral_pitch = 0.001;
  from_hole.spiral_radius = 0.004;
  from_hole.hole_offset = 0.002;
  failures += run("spiral from the hole, 2 mm across", hole, from_hole, 0, tilt_slide::kInserted);
  // The search defaults (5 mm error disc: 11 lines 1.08 mm apart, run-up 14.5 mm, slide 28 mm).
  tilt_slide::Config disc;
  disc.yaw_stiffness = 30.0;
  disc.approach = 0.002;
  disc.force_sign = 1.0;
  disc.spiral = false;
  disc.hole_depth = 0.015;
  disc.hole_offset = 0.003;  // line 6 (-3.24 mm) passes 0.24 mm from the hole axis
  disc.hole_offset_along = 0.005;
  failures += run("5 mm error disc, 3 mm across, 5 mm closer along", hole, disc, 6, tilt_slide::kInserted);
  disc.hole_offset_along = -0.005;
  failures += run("5 mm error disc, 3 mm across, 5 mm further along", hole, disc, 6, tilt_slide::kInserted);
  disc.hole_offset = 0.007;
  disc.hole_offset_along = 0.0;
  failures += run("5 mm error disc, 7 mm across: outside the lines", hole, disc, 10, tilt_slide::kMissed);
  disc.spiral = true;
  disc.spiral_pitch = 0.001;  // the plant's band (the default 1.08 mm is the round peg's 0.2 mm hole's)
  disc.hole_offset = 0.003;
  disc.hole_offset_along = -0.004;
  failures += run("5 mm error disc, spiral, 3 mm across, 4 mm further along", hole, disc, 0, tilt_slide::kInserted);
  // The located search after a jam (located_radius 2 mm): the first entry jams, the next line goes through it.
  Plant jam_once = hole;
  jam_once.jams_left = 1;
  tilt_slide::Config located = disc;
  located.spiral = false;
  located.hole_offset = 0.003;
  located.hole_offset_along = 0.0;
  failures += run("located search: jammed on line 6, the next line through the hold", jam_once, located, 7,
                  tilt_slide::kInserted);
  {  // explicit lines with a jam: the located search about the hold runs in between, then the list goes on
    tilt_slide::Config listed = located;
    listed.line_offsets = {0.001, -0.003, 0.003};
    failures += run("--line-offsets, jammed on the hole's line: the located search, inserted", jam_once, listed, -2,
                    tilt_slide::kMissed);
    Plant jam_always = hole;
    jam_always.jam = true;
    failures += run("--line-offsets, always jams: each jam a located search again, until --lines", jam_always, listed,
                    -3, tilt_slide::kMissed);
  }
  tilt_slide::Config unlocated = located;
  unlocated.located_radius = 0.0;
  failures += run("no located search: jammed on line 6, lines 7-10 miss", jam_once, unlocated, 10, tilt_slide::kMissed);
  Plant jam_twice = hole;
  jam_twice.jams_left = 1;
  located.hole_offset = 0.0;
  failures += run("located search: jammed on line 0, line 1 through the hold", jam_twice, located, 1,
                  tilt_slide::kInserted);
  tilt_slide::Config located_spiral = disc;  // spiral, 3 mm across, 4 mm further along
  failures += run("located search: spiral jammed, restarts about the hold", jam_once, located_spiral, 1,
                  tilt_slide::kInserted);
  tilt_slide::Config bad_located = located;
  bad_located.located_radius = 0.006;
  failures += run("located radius above the hole error", plant, bad_located, 0, -1);
  // The hold's wiggle, yaw sweep, levelling, and their absence.
  Plant locked;
  locked.lock = 0.001;
  failures += run("locked 1 mm deep, the wiggle frees it", locked, one_line, 0, tilt_slide::kInserted);
  tilt_slide::Config no_wiggle = one_line;
  no_wiggle.wiggle_amp_deg = 0.0;
  no_wiggle.max_retries = 0;
  no_wiggle.sweep_range_deg = 0.0;
  failures += run("locked 1 mm deep, no wiggle, retry or sweep", locked, no_wiggle, 0, tilt_slide::kJammed);
  Plant keyed;
  keyed.yaw_key = 0.002;
  keyed.hole_yaw = 0.025;  // 1.4 deg off the start yaw, the walls +-2 deg about it
  failures += run("yaw 1.4 deg off, keyed 2 mm deep, the sweep finds it", keyed, one_line, 0, tilt_slide::kInserted);
  tilt_slide::Config no_sweep = one_line;
  no_sweep.sweep_range_deg = 0.0;
  no_sweep.max_retries = 0;
  failures += run("yaw 1.4 deg off, keyed 2 mm deep, no sweep", keyed, no_sweep, 0, tilt_slide::kJammed);
  Plant walled;
  walled.wall_lock = 0.002;
  walled.hole_yaw = 0.025;
  walled.yaw_wall = 0.002;  // the walls hold the yaw within 0.1 deg of the hole's, 1.4 deg off the start yaw
  failures += run("yaw 1.4 deg off, held by the walls, yaw follow", walled, no_sweep, 0, tilt_slide::kInserted);
  tilt_slide::Config no_follow = no_sweep;
  no_follow.hold_yaw_follow = false;
  no_follow.wiggle_amp_deg = 0.0;
  failures += run("yaw 1.4 deg off, held by the walls, no yaw follow", walled, no_follow, 0, tilt_slide::kJammed);
  tilt_slide::Config lead_across = one_line;
  lead_across.lead_across = 0.0083;  // the plant's lead is on the axis: only the believed lead's xy moves
  failures += run("lead across 8.3 mm (on the axis in the plant)", Plant(), lead_across, 0, tilt_slide::kInserted);
  // The board tilted in the base frame (the plane reference), the funnel's line end, the move guard.
  // A board tilted 1 deg along the slide, the hole's axis along its normal: the dip against the plane, the upright
  // levelled to the normal. The hole 10 mm further than the others: the plane takes the slope from the 12 mm before
  // the dip (the defaults' 14.5 mm run-up); from 3 mm it was 10 % short and with the hold's deadband the peg stayed
  // 0.004 rad (the plant's tolerance) off the axis.
  tilt_slide::Config long_line = one_line;
  long_line.slide_length = 0.028;
  long_line.level_to_board = true;
  Plant downhill;
  downhill.hole.x() = 0.0245;
  downhill.slope = -0.0175;  // the lead 0.4 mm lower at the hole than at the line's start
  downhill.tilted_hole = true;
  failures += run("board 1 deg downhill, the hole's axis along its normal", downhill, long_line, 0, tilt_slide::kInserted);
  Plant uphill = downhill;
  uphill.slope = 0.0175;
  failures += run("board 1 deg uphill, the hole's axis along its normal", uphill, long_line, 0, tilt_slide::kInserted);
  Plant vertical_axis = uphill;
  vertical_axis.tilted_hole = false;  // the slope a kinematic error, the hole vertical: levelled off its axis
  failures += run("board 1 deg uphill, the hole vertical, --level-to-board", vertical_axis, long_line, 0,
                  tilt_slide::kJammed);
  tilt_slide::Config vertical = long_line;
  vertical.level_to_board = false;  // the default
  vertical.probe_points = 0;  // without the probe (which levels to the board)
  failures += run("board 1 deg uphill, the hole vertical, levelled to the vertical", vertical_axis, vertical, 0,
                  tilt_slide::kInserted);
  Plant sloped_across;
  sloped_across.slope = -0.0175;
  sloped_across.tilted_hole = true;
  sloped_across.hole.y() = 0.0009;
  failures += run("board 1 deg downhill, hole 0.9 mm across, 3 lines", sloped_across, config, -2, tilt_slide::kMissed);
  Plant slot;
  slot.slot = true;
  slot.dip = 0.0005;
  slot.jam = true;  // the slot is off the hole axis: the uprighted peg does not go in
  failures += run("slot: the lead slides on 0.5 mm deep to the line's end, uprights", slot, one_line, 0,
                  tilt_slide::kJammed);
  slot.dip = 0.0002;  // above end_upright_depth: the line's end as before
  failures += run("slot: the lead 0.2 mm deep at the line's end, missed", slot, one_line, 0, tilt_slide::kMissed);
  Plant late_dip;
  late_dip.lag = 0.003;
  // Far wall at x = 0.030515 (tip x = 0.02452): past slide_length (0.023), within kFunnel's +6 mm extension (0.029).
  late_dip.hole.x() = 0.0245;
  tilt_slide::Config short_slide = one_line;
  short_slide.preload = 0.003;
  short_slide.slide_length = 0.023;
  failures += run("funnel extends +6 mm past slide_length when lag delays the dip", late_dip, short_slide, 0,
                  tilt_slide::kInserted);
  Plant caught;
  caught.hole.y() = 0.003;  // line 0 misses, the move to line 1 is caught
  caught.caught = true;
  tilt_slide::Config unprobed = config;
  unprobed.probe_points = 0;  // the probe's first move would be caught
  failures += run("caught in the move between lines", caught, unprobed, 0, -1);
  // The probe (the default; all the above ran it on a flat board): 4 points 25 mm about the expected hole centre.
  tilt_slide::Config probed = one_line;
  probed.slide_length = 0.028;
  failures += run("probe: board 1 deg downhill, the hole's axis along its normal", downhill, probed, 0,
                  tilt_slide::kInserted);
  failures += run("probe: board 1 deg uphill, the hole's axis along its normal", uphill, probed, 0,
                  tilt_slide::kInserted);
  failures += run("probe: board 1 deg uphill, the hole vertical (levelled off its axis)", vertical_axis, probed, 0,
                  tilt_slide::kJammed);
  Plant pitted;
  pitted.pit = Eigen::Vector2d(0.0145 + 0.025 * std::cos(M_PI / 4.0), 0.025 * std::sin(M_PI / 4.0));
  pitted.pit_radius = 0.003;
  pitted.pit_depth = 0.0002;
  failures += run("probe: a point 0.2 mm low (a hole under it)", pitted, probed, 0, -1);
  Plant steep;
  steep.slope = 0.0436;  // 2.5 deg
  failures += run("probe: board 2.5 deg off level", steep, probed, 0, -1);
  tilt_slide::Config two_points = probed;
  two_points.probe_points = 2;
  failures += run("probe: 2 points", plant, two_points, 0, -1);
  failures += probeOnly("probe only: flat board", plant, probed, Eigen::Vector2d::Zero());
  failures += probeOnly("probe only: board 1 deg downhill", downhill, probed, Eigen::Vector2d(downhill.slope, 0.0));
  {  // Robot 2026-11-23 (triangle_c0p2mm): (1) a given --board-plane from upright peck sits ~0.2 mm above the tilted
     // 6 N lead (must re-anchor height at settle without losing slope); (2) descent lag at kDescend->kPress must not
     // trigger positive-feedback windup in board_follow's follow_dz_.
    Plant lag_plane = plant;
    lag_plane.p = Eigen::Vector3d(0.0, 0.0, 0.008);
    lag_plane.z_free = 0.008;
    lag_plane.stiction = 0.0045;
    lag_plane.sticky_air = true;
    tilt_slide::Config cfg = one_line;
    cfg.approach = 0.010;
    cfg.has_hole_xy = true;
    cfg.hole_xy = lag_plane.hole;
    cfg.has_board_plane = true;
    cfg.plane_point = Eigen::Vector3d(lag_plane.hole.x(), lag_plane.hole.y(), 0.00025);  // +0.25 mm upright offset
    cfg.plane_slope = Eigen::Vector2d::Zero();
    const Eigen::Matrix3d start = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
    tilt_slide::TiltSlide ts(cfg, lag_plane.p, lag_plane.rotation(start));
    tilt_slide::Command c{};
    Eigen::Vector3d previous = lag_plane.p;
    double min_follow_dz = 0.0;
    for (int steps = 0; !c.finished && steps < 600000; ++steps) {
      tilt_slide::Vector6d twist = tilt_slide::Vector6d::Zero();
      twist.head<3>() = (lag_plane.p - previous) / 0.001;
      previous = lag_plane.p;
      c = ts.step(0.001, lag_plane.p, lag_plane.rotation(start), twist, lag_plane.f_ext_z(c));
      min_follow_dz = std::min(min_follow_dz, ts.followDz());
      lag_plane.step(0.001, c, start);
    }
    const bool ok = c.finished && ts.outcomes().size() == 1 && ts.outcomes().back() == tilt_slide::kInserted &&
                    min_follow_dz > -0.0005;
    std::printf("--board-plane +0.25 mm offset & 4.5 mm descent lag: %s, min follow_dz %.3f mm -> %s\n",
                ts.outcomes().empty() ? "none" : tilt_slide::outcomeName(ts.outcomes().back()),
                min_follow_dz * 1e3, ok ? "ok" : "FAIL");
    failures += ok ? 0 : 1;
  }
  {  // Robot 2026-11-23 (L-shape 0.2 / 0.03 mm): once the slide starts, the lead reads 0.06 mm below a given plane
     // (0.01 at the settle), and the start sticks (the tip still while the target runs 1.8 mm ahead). Without
     // --board-ref-travel the stall at the start is taken for the hole (upright on the board); with it the plane
     // follows the lead there and the stall is stiction: the slide goes on to the hole.
    auto slide_sink = [&](double ref_travel, std::string* outcome) {
      Plant sink = plant;
      sink.lag = 0.0018;
      tilt_slide::Config cfg = one_line;
      cfg.has_hole_xy = true;
      cfg.hole_xy = sink.hole;
      cfg.has_board_plane = true;
      cfg.plane_point = Eigen::Vector3d(sink.hole.x(), sink.hole.y(), 0.0);
      cfg.plane_slope = Eigen::Vector2d::Zero();
      cfg.board_ref_travel = ref_travel;
      const Eigen::Matrix3d start = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
      tilt_slide::TiltSlide ts(cfg, sink.p, sink.rotation(start));
      tilt_slide::Command c{};
      Eigen::Vector3d previous = sink.p;
      double slide_time = 0.0;
      for (int steps = 0; !c.finished && steps < 600000; ++steps) {
        if (c.phase == tilt_slide::kSlide || c.phase == tilt_slide::kFunnel || slide_time > 0.0) {
          slide_time += 0.001;
        }
        Eigen::Vector3d reported = sink.p;
        if (!sink.inserted) {
          reported.z() -= 0.00006 * std::min(1.0, slide_time / 0.3);
        }
        tilt_slide::Vector6d twist = tilt_slide::Vector6d::Zero();
        twist.head<3>() = (reported - previous) / 0.001;
        previous = reported;
        c = ts.step(0.001, reported, sink.rotation(start), twist, sink.f_ext_z(c));
        sink.step(0.001, c, start);
      }
      *outcome = ts.outcomes().empty() ? "none" : tilt_slide::outcomeName(ts.outcomes().back());
      return c.finished && ts.outcomes().size() == 1 && ts.outcomes().back() == tilt_slide::kInserted;
    };
    std::string without, with;
    const bool bug = !slide_sink(0.0, &without);
    const bool fixed = slide_sink(0.002, &with);
    std::printf("lead 0.06 mm below a given plane once sliding, start stiction: without --board-ref-travel %s "
                "(expected not inserted), with 2 mm %s -> %s\n", without.c_str(), with.c_str(),
                bug && fixed ? "ok" : "FAIL");
    failures += bug && fixed ? 0 : 1;
  }
  {  // Robot 2026-11-23 (L-shape after a jam): the line's start hangs 2.2 mm below its target in free air; the
     // lift_tolerance check counts from that sag, so the descent goes on to the board and the hole.
    // The sag grows in the move (robot: 1.97 mm at the lift's end, 2.3 mm at the descent's start).
    Plant sag = plant;
    sag.p = Eigen::Vector3d(0.0, 0.0, 0.008);
    sag.z_free = 0.008;
    tilt_slide::Config cfg = one_line;
    cfg.approach = 0.010;
    cfg.lift_tolerance = 0.002;
    cfg.has_hole_xy = true;
    cfg.hole_xy = sag.hole;
    const Eigen::Matrix3d start = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
    tilt_slide::TiltSlide ts(cfg, sag.p, sag.rotation(start));
    tilt_slide::Command c{};
    Eigen::Vector3d previous = sag.p;
    std::string error;
    try {
      for (int steps = 0; !c.finished && steps < 600000; ++steps) {
        const bool lifting = c.phase == tilt_slide::kLift || c.phase == tilt_slide::kRelease;
        sag.z_bias = lifting ? -0.0019 : -0.0023;
        tilt_slide::Vector6d twist = tilt_slide::Vector6d::Zero();
        twist.head<3>() = (sag.p - previous) / 0.001;
        previous = sag.p;
        c = ts.step(0.001, sag.p, sag.rotation(start), twist, sag.f_ext_z(c));
        sag.step(0.001, c, start);
      }
    } catch (const std::exception& e) {
      error = e.what();
    }
    const bool ok = error.empty() && c.finished && !ts.outcomes().empty() &&
                    ts.outcomes().back() == tilt_slide::kInserted;
    std::printf("free-air sag 2.3 mm at the descent's start (lift_tolerance 2 mm): %s -> %s\n",
                error.empty() ? (ts.outcomes().empty() ? "none" : tilt_slide::outcomeName(ts.outcomes().back()))
                              : error.c_str(), ok ? "ok" : "FAIL");
    failures += ok ? 0 : 1;
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}
