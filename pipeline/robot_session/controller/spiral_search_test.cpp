// Checks spiral_search.h against a toy plant (no robot, no libfranka):
//   ./build/spiral_search_test (CMakeLists.txt), or g++ -std=c++17 -O2 -I/usr/include/eigen3 controller/spiral_search_test.cpp
// The plant (not physics): the board top is z = slope x + offset; a pressed tip on it lags its target sideways by at
// most `lag` (dry friction); z follows the target less force / 1000 N/m; the tip goes into the hole once it is within
// `gap` of the hole axis (and its yaw within key_deg of the hole's, if keyed), down to jam_depth while jammed (until
// the yaw has swung free_swing_deg peak to peak), else to the floor; in the hole the walls keep the tip within the gap.
// Joint 7: the yaw moves only once its target is breakaway / k_yaw off (Coulomb). sticky: z moves only once its target
// is that far off (the descent's friction stall in the air).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <memory>
#include <string>

#include "spiral_search.h"

namespace {

struct Plant {
  Eigen::Vector2d hole{0.001, 0.0};
  double gap = 1.0e-4;
  double lag = 5.0e-4;
  double slope = 0.0;
  double offset = 0.0;  // the true board above the board the search is told
  bool key = false;
  double hole_yaw = 0.0;
  double key_deg = 0.25;
  double jam_depth = 0.0;  // > 0: stops this deep until the yaw swung free_swing_deg
  double free_swing_deg = 0.4;
  double yaw_stiction = 0.85 / 30.0;  // rad
  double sticky = 0.0;  // m
  double model_bias = 0.0;  // N on the force estimate
  double tilt = 0.0;  // rad about y at start (the peg's)
  // The wrist's buzz (robot 2026-12-21): pressed on the board or in the hole harder than buzz_force (N; 0: never), a
  // 37 Hz tilt rate about base x grows at 1 rad/s per N over per s; else it dies out (50 ms).
  double buzz_force = 0.0;
  double buzz_amp = 0.0, buzz_peak = 0.0, time = 0.0;
  double contact = 0.0;  // N, the board's (or the hole floor's) push up on the tip

  Eigen::Vector3d p{0.0, 0.0, 0.005};
  double z_free = 0.005;
  double yaw = 0.0;
  bool in_hole = false;
  bool freed = false;
  double yaw_lo = 1e9, yaw_hi = -1e9;
  double max_r = 0.0;  // the tip's largest distance from the start xy on the board

  double board(const Eigen::Vector2d& xy) const { return slope * xy.x() + offset; }
  Eigen::Matrix3d rotation(const Eigen::Matrix3d& start) const {
    return Eigen::AngleAxisd(tilt, Eigen::Vector3d::UnitY()).toRotationMatrix() *
           Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() * start;
  }
  double tiltRate() const { return buzz_amp * std::sin(2.0 * M_PI * 37.0 * time); }
  void step(double dt, const tilt_slide::Command& c, const Eigen::Matrix3d& start) {
    time += dt;
    if (buzz_force > 0.0) {
      const bool touching = in_hole || p.z() <= board(p.head<2>()) + 1e-9;
      const double down = std::max(0.0, p.z() - c.p_d.z()) * 2000.0 + c.force;
      if (touching && down > buzz_force) {
        buzz_amp += dt * (down - buzz_force);
      } else {
        buzz_amp *= std::exp(-dt / 0.05);
      }
      buzz_peak = std::max(buzz_peak, buzz_amp);
    }
    const Eigen::Matrix3d r = c.rotation_d * start.transpose();
    const double yaw_d = std::atan2(r(1, 0) - r(0, 1), r(0, 0) + r(1, 1));
    tilt *= std::max(0.0, 1.0 - dt / 0.1);  // the impedance turns it out
    if (std::abs(yaw_d - yaw) > yaw_stiction) {
      const double rest = yaw_d - std::copysign(yaw_stiction, yaw_d - yaw);
      yaw += (rest - yaw) * std::min(1.0, dt / 0.02);
    }
    if (in_hole) {
      yaw = std::clamp(yaw, hole_yaw - 0.02, hole_yaw + 0.02);
      yaw_lo = std::min(yaw_lo, yaw);
      yaw_hi = std::max(yaw_hi, yaw);
      freed = freed || (yaw_hi - yaw_lo) * 180.0 / M_PI >= free_swing_deg;
    }
    const double rest = c.p_d.z() - c.force / 1000.0;
    if (sticky > 0.0) {
      z_free = std::clamp(z_free, rest - sticky, rest + sticky);
    } else {
      z_free += (rest - z_free) * std::min(1.0, dt / 0.05);
    }
    const double top = board(p.head<2>());
    const bool on_board = p.z() <= top + 1e-9;
    Eigen::Vector2d xy = p.head<2>();
    const Eigen::Vector2d target = c.p_d.head<2>();
    if (in_hole) {
      xy = hole + (target - hole) * std::min(1.0, gap / std::max((target - hole).norm(), 1e-12));
    } else if (on_board && rest < top) {
      const Eigen::Vector2d e = target - xy;
      if (e.norm() > lag) {
        xy = target - lag * e.normalized();
      }
    } else {
      xy += (target - xy) * std::min(1.0, dt / 0.05);
    }
    p.head<2>() = xy;
    const bool yaw_ok = !key || std::abs(yaw - hole_yaw) <= key_deg * M_PI / 180.0;
    if (!in_hole && (xy - hole).norm() <= gap && yaw_ok && p.z() <= top + 1e-4) {
      in_hole = true;
    }
    if (in_hole) {
      const double floor = top - (jam_depth > 0.0 && !freed ? jam_depth : 0.02);
      p.z() = std::max(std::max(z_free, p.z() - 0.02 * dt), floor);  // into the bore at most 20 mm/s
      if (p.z() > top + 1e-4) {
        in_hole = false;
      }
    } else {
      p.z() = std::max(z_free, top);
      if (p.z() <= top + 1e-9) {
        max_r = std::max(max_r, (xy - Eigen::Vector2d(0.0, 0.0)).norm());
      }
    }
    const bool held_up = in_hole ? p.z() > z_free + 1e-9 : p.z() <= top + 1e-9;
    contact = held_up ? std::max(0.0, p.z() - rest) * 1000.0 : 0.0;
  }
  // force_sign -1 (the robot's): pressing on the board reads negative.
  double f_ext_z() const { return model_bias - contact; }
};

spiral_search::Config base() {
  spiral_search::Config c;
  c.speed = 0.005;
  c.pitch = 1.5e-4;  // 1.5 x the 0.2 mm hole's 0.1 mm radial gap
  c.radius = 0.003;  // 1.5 x the told 2 mm
  c.approach = 0.0075;
  c.board_z = 0.0;
  c.z_stiffness = 2000.0;
  c.yaw_stiffness = 30.0;
  c.lateral_stiffness = 3000.0;
  c.force_sign = -1.0;
  c.insert_depth = 0.004;
  c.lift_at_end = true;
  return c;
}

struct Result {
  bool threw = false;
  std::string error;
  int outcome = 0;
  double seconds = 0.0;
  std::unique_ptr<spiral_search::SpiralSearch> search;
  Plant plant;
};

Result simulate(Plant plant, const spiral_search::Config& config,
                const std::function<void(const tilt_slide::Command&, const Plant&)>& watch = nullptr) {
  const Eigen::Matrix3d start = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
  const double dt = 0.001;
  Result out;
  try {
    out.search = std::make_unique<spiral_search::SpiralSearch>(config, plant.p, plant.rotation(start));
    tilt_slide::Command c{};
    Eigen::Vector3d previous = plant.p;
    int steps = 0;
    while (!c.finished) {
      tilt_slide::Vector6d twist = tilt_slide::Vector6d::Zero();
      twist.head<3>() = (plant.p - previous) / dt;
      twist(3) = plant.tiltRate();
      previous = plant.p;
      c = out.search->step(dt, plant.p, plant.rotation(start), twist, plant.f_ext_z());
      plant.step(dt, c, start);
      if (watch) {
        watch(c, plant);
      }
      if (++steps > 200000) {
        out.threw = true;
        out.error = "still running at phase " + std::to_string(c.phase);
        break;
      }
    }
    out.seconds = steps * dt;
    out.outcome = out.search->outcome();
  } catch (const std::exception& e) {
    out.threw = true;
    out.error = e.what();
  }
  out.plant = plant;
  return out;
}

int failures = 0;

void check(const char* name, bool ok, const Result& r) {
  if (r.threw) {
    std::printf("%s: %s, threw \"%s\"\n", name, ok ? "ok" : "FAIL", r.error.c_str());
  } else {
    const auto& s = *r.search;
    std::printf("%s: %s after %.1f s (insert at %.1f s), captures %d, stalls %d, lost %d, passes %d, wiggles %d, "
                "lag %.2f mm, comp (%.2f, %.2f) mm, tip on the board out to %.2f mm, tip z %.2f mm -> %s\n",
                name, tilt_slide::outcomeName(r.outcome), r.seconds, s.insertTime(), s.captures(), s.stalls(),
                s.losts(), s.passes(), s.wiggles(), s.meanLag() * 1e3, s.comp().x() * 1e3, s.comp().y() * 1e3,
                r.plant.max_r * 1e3, r.plant.p.z() * 1e3, ok ? "ok" : "FAIL");
  }
  failures += ok ? 0 : 1;
}

bool inserted(const Result& r) { return !r.threw && r.outcome == tilt_slide::kInserted; }

}  // namespace

int main() {
  {
    Plant p;
    p.hole = Eigen::Vector2d(0.0, 0.0);
    Result r = simulate(p, base());
    check("hole under the start: in on the descent", inserted(r) && r.search->passes() == 0, r);
  }
  for (const auto& at : {Eigen::Vector2d(0.001, 0.0), Eigen::Vector2d(-0.0007, 0.0012), Eigen::Vector2d(0.0, -0.0025)}) {
    Plant p;
    p.hole = at;
    Result r = simulate(p, base());
    const std::string name = "0.2 mm hole at (" + std::to_string(at.x() * 1e3).substr(0, 5) + ", " +
                             std::to_string(at.y() * 1e3).substr(0, 5) + ") mm";
    check(name.c_str(), inserted(r) && r.search->captures() >= 1, r);
  }
  {
    Plant p;
    p.hole = Eigen::Vector2d(0.0025, 0.0);
    spiral_search::Config c = base();
    c.speed = 0.010;
    c.pitch = 7.5e-4;  // 1 mm hole: 1.5 x 0.5 mm
    p.gap = 5.0e-4;
    Result r = simulate(p, c);
    check("1 mm hole at 2.5 mm, 10 mm/s", inserted(r), r);
  }
  {
    // Friction compensation: the pressed tip stays on the path point (the simulation's purpose: the tip lags the target
    // along the path by friction / stiffness); without it, by the lag. Both reach the radius (the target dwells at the
    // turn).
    Plant p;
    p.hole = Eigen::Vector2d(0.05, 0.0);  // none within reach
    p.lag = 0.0008;
    spiral_search::Config c = base();
    c.timeout = 45.0;  // one pass out to 3 mm: pi r^2 / (pitch speed) = 38 s
    Result with = simulate(p, c);
    check("friction compensation: the tip on the path", !with.threw && with.outcome == tilt_slide::kTimeout &&
                                                          with.search->meanLag() < 0.1 * p.lag &&
                                                          with.plant.max_r > 0.98 * c.radius, with);
    c.comp_gain = 0.0;
    Result without = simulate(p, c);
    check("without it the tip lags the path by the friction", !without.threw && without.search->meanLag() > 0.8 * p.lag,
          without);
  }
  {
    Plant p;
    p.hole = Eigen::Vector2d(0.05, 0.0);
    spiral_search::Config c = base();
    c.timeout = 45.0;
    Result r = simulate(p, c);
    check("no hole: timeout, lifted back to the start height",
          !r.threw && r.outcome == tilt_slide::kTimeout && std::abs(r.plant.p.z() - 0.005) < 0.0006 &&
              r.search->passes() >= 1,
          r);
  }
  {
    // The hole's yaw 0.6 deg off: pass 0 passes over it, pass 1 (+0.67 deg, closed loop against joint 7's
    // stiction: 0.67 deg x 30 Nm/rad is below its 0.85 Nm) goes in. A 2 mm spiral (17 s a pass): at 3 mm a pass takes
    // 38 s and the 60 s barely reach pass 1.
    // (The plant's yaw is about base +z, the search's about the peg axis, base -z: the search's +0.6 deg is -0.6 here.)
    Plant p;
    p.hole = Eigen::Vector2d(0.0012, 0.0005);
    p.key = true;
    p.hole_yaw = -0.6 * M_PI / 180.0;
    spiral_search::Config c = base();
    c.radius = 0.002;
    Result r = simulate(p, c);
    check("keyed hole at +0.6 deg: in on a + pass", inserted(r) && r.search->passes() == 1 &&
                                                       r.search->yawPeakOffset() > 0.5 * M_PI / 180.0, r);
    spiral_search::Config open_loop = c;
    open_loop.yaw_gain = 0.0;  // open loop: the target alone, the stiction holds the peg
    Result open = simulate(p, open_loop);
    check("... open loop the stiction keeps it out", !open.threw && open.outcome == tilt_slide::kTimeout, open);
    p.hole_yaw = 0.6 * M_PI / 180.0;
    Result minus = simulate(p, c);
    check("keyed hole at -0.6 deg: in on a - pass", inserted(minus) && minus.search->passes() == 2, minus);
  }
  {
    // Jammed 2 mm deep until the yaw swings: the wiggle frees it (0.5 deg against joint 7's stiction).
    Plant p;
    p.hole = Eigen::Vector2d(0.0008, -0.0004);
    p.jam_depth = 0.002;
    Result r = simulate(p, base());
    check("jam freed by the yaw wiggle", inserted(r) && r.search->wiggles() >= 1, r);
    std::printf("  the wiggle's slip brake held the yaw target %d cycle(s)\n", r.search->yawBrakes());
    spiral_search::Config no_brake = base();
    no_brake.wiggle_max_rate = 0.0;
    Result nb = simulate(p, no_brake);
    check("... the slip brake off: freed too, never braked", inserted(nb) && nb.search->yawBrakes() == 0, nb);
    p.free_swing_deg = 10.0;  // never
    spiral_search::Config c = base();
    c.timeout = 25.0;
    Result stuck = simulate(p, c);
    check("a jam that never frees: stalls back to the spiral, timeout, lifted out",
          !stuck.threw && stuck.outcome == tilt_slide::kTimeout && stuck.search->stalls() >= 1, stuck);
  }
  {
    // The robot reads the flat board tilted (20 um/mm): with the plane's slope no false capture over 3 mm.
    Plant p;
    p.hole = Eigen::Vector2d(-0.002, 0.0015);
    p.slope = 0.02;
    spiral_search::Config c = base();
    c.has_board_plane = true;
    c.plane_point = Eigen::Vector3d(0.0, 0.0, 0.0);
    c.plane_slope = Eigen::Vector2d(0.02, 0.0);
    Result r = simulate(p, c);
    check("board sloped 20 um/mm (given plane)", inserted(r) && r.search->captures() == 1, r);
  }
  for (const double off : {0.0008, -0.0009}) {
    // The board the search is told is off (the height model's error): the contact sets the reference.
    Plant p;
    p.hole = Eigen::Vector2d(0.0015, 0.0);
    p.offset = off;
    p.p.z() = p.z_free = 0.005 + off;
    Result r = simulate(p, base());
    const std::string name = "the board " + std::to_string(off * 1e3).substr(0, 5) + " mm off the told one";
    check(name.c_str(), inserted(r) && r.search->captures() == 1, r);
  }
  {
    // z sticks in the air: the target leads by descent_max_lead and the tip hangs: "stalled".
    Plant p;
    p.sticky = 0.007;
    Result r = simulate(p, base());
    check("a tip hung in the air: the descent throws", r.threw && r.error.find("stalled") != std::string::npos, r);
  }
  {
    Plant p;
    p.tilt = 0.05;
    Result r = simulate(p, base());
    check("a start 2.9 deg off upright throws", r.threw && r.error.find("level it first") != std::string::npos, r);
  }
  {
    Plant p;
    p.model_bias = 12.0;
    Result r = simulate(p, base());
    check("a force estimate of 12 N in the air throws", r.threw && r.error.find("max_bias") != std::string::npos, r);
  }
  {
    Plant p;
    p.p.z() = p.z_free = 0.012;
    Result r = simulate(p, base());
    check("a start above --approach throws", r.threw && r.error.find("--approach") != std::string::npos, r);
  }
  {
    spiral_search::Config c = base();
    c.pitch = -1.0;
    Result r = simulate(Plant(), c);
    check("no pitch given throws", r.threw && r.error.find("--spiral-pitch") != std::string::npos, r);
  }
  {  // The board 1.8 mm above the told one (the triangle 2026-12-21): the stop pressing on it is the board, the board
     // shifts there, and the insertion depth counts from it.
    Plant p;
    p.hole = Eigen::Vector2d(0.001, 0.0);
    p.offset = 0.0018;
    spiral_search::Config c = base();
    c.contact_force = 3.0;  // the toy's z spring is 1000 N/m (the robot's 2000: ~10 N there, 4.8 N here)
    Result r = simulate(p, c);
    const bool ok = inserted(r) && std::abs(r.search->boardShift() - 0.0018) < 2e-4 &&
                    r.plant.p.z() < p.offset - 0.0039;
    std::printf("  board shift %.2f mm, tip %.2f mm below the true board\n", r.search ? r.search->boardShift() * 1e3 : 0.0,
                (p.offset - r.plant.p.z()) * 1e3);
    check("the board 1.8 mm above the told one: contact by force, shifted, in 4 mm below the true board", ok, r);
    spiral_search::Config narrow = c;
    narrow.board_window_high = narrow.board_window;
    Result n = simulate(p, narrow);
    check("... without the force window the descent throws (the robot's triangle)",
          n.threw && n.error.find("stalled") != std::string::npos, n);
  }
  {  // The board 4.5 mm above the told one: beyond the force window, it throws.
    Plant p;
    p.p.z() = p.z_free = 0.007;
    p.offset = 0.0045;
    Result r = simulate(p, base());
    check("the board 4.5 mm above the told one throws", r.threw && r.error.find("stalled") != std::string::npos, r);
  }
  {  // The wrist buzzes above 7 N: the guard drops the press and caps it below that; the search goes on and inserts.
    Plant p;
    p.hole = Eigen::Vector2d(0.001, 0.0);
    p.buzz_force = 7.0;
    double max_force = 0.0;
    Result r = simulate(p, base(), [&](const tilt_slide::Command& c, const Plant& plant) {
      if (plant.time > 8.0 && c.phase == tilt_slide::kSpiral) {
        max_force = std::max(max_force, c.force);
      }
    });
    const bool ok = inserted(r) && r.search->buzzes() >= 1 && r.search->buzzCap() < 1.0 && r.plant.buzz_peak < 0.3;
    std::printf("  buzz: %d buzzes, press cap %.2f, peak tilt-rate amplitude %.3f rad/s (guard 0.3), RMS peak %.3f, "
                "feed-forward after 8 s at most %.2f N\n", ok ? r.search->buzzes() : -1, r.search ? r.search->buzzCap() : 0.0,
                r.plant.buzz_peak, r.search ? r.search->buzzRmsPeak() : 0.0, max_force);
    check("buzzing above 7 N: the guard caps the press, below the rotation guard, and it inserts", ok, r);
    spiral_search::Config off = base();
    off.buzz_rms = 0.0;
    Result o = simulate(p, off);
    std::printf("  without the guard: peak tilt-rate amplitude %.3f rad/s\n", o.plant.buzz_peak);
    check("without the guard the buzz grows past the 0.3 rad/s rotation guard", o.plant.buzz_peak > 0.3, o);
  }
  {  // No buzz: the guard stays out; the hold's force ramps in from the press's feed-forward (no step to 12 N).
    Plant p;
    p.hole = Eigen::Vector2d(0.001, 0.0);
    p.jam_depth = 0.001;  // stops in the hole mouth: a hold long enough to ramp
    int hold_steps = 0;
    double early = 0.0, late = 0.0;
    Result r = simulate(p, base(), [&](const tilt_slide::Command& c, const Plant&) {
      if (c.phase != tilt_slide::kHold) {
        hold_steps = 0;
        return;
      }
      ++hold_steps;
      (hold_steps <= 200 ? early : late) = std::max(hold_steps <= 200 ? early : late, c.force);
    });
    std::printf("  hold: at most %.2f N in its first 0.2 s, %.2f N after\n", early, late);
    check("no buzz: no guard action; the hold ramps (<= 8.5 N in 0.2 s, then 12 N)",
          inserted(r) && r.search->buzzes() == 0 && r.search->buzzCap() == 1.0 && early <= 8.5 && late > 11.5, r);
  }
  std::printf(failures == 0 ? "all passed\n" : "%d FAILED\n", failures);
  return failures == 0 ? 0 : 1;
}
