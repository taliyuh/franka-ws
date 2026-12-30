// Tilt-and-slide peg search (B v3 of peg_board_env/tilt_insertion.py) as a state machine.
// Plain C++/Eigen (no libfranka): peg_search.cpp runs it in the 1 kHz loop, tilt_slide_test.cpp
// against a toy plant.
//
// Base frame, z up, the board top horizontal; untilted is the peg axis straight down at the start
// yaw (a start tilt up to max_start_tilt is turned out first). The peg starts in the air
// with its tip face at most `approach` above the board and its tip centre lead_run_up + peg_radius
// before the expected hole centre along the slide direction d (in the board plane): the lead point
// (peg_radius further along d) then starts lead_run_up before it, the simulation's line start (its
// 5 mm hole error disc + the hole's near rim + 3 mm; peg_board_env.tilt_search --screen, "run-up").
// Or (has_hole_xy, pipeline insert) it starts anywhere within `approach` above the board, the expected hole at hole_xy,
// and moves to the search itself; has_board_plane takes the touched (or modelled) board plane as the reference,
// lift_at_end lifts a run that did not insert back to the start height.
// Before the first line:
//   tare     1 s still in the air; the force estimate's z is cancelled by a bias press from then on.
// Per line:
//   tilt     rotate about the tip centre by `tilt` about a = z x d (the top towards +d), so the
//            +d edge of the tip face (the lead point) is the lowest point.
//   descend  the target goes down at approach_speed until the tip lags it by contact_detect more
//            than when the descent started AND the external force estimate along z (f_ext_z, from
//            the link-side torque sensors, which do not see joint friction) changed by contact_force
//            (on the robot, 2026-11-02, joint stiction stalled the tip in the air with a 3.3 mm lag
//            while f_ext_z moved 1.1 N); then the target sits contact_depth below the tip. No contact
//            within approach + descent_margin of the TIP's travel: "no board contact" (the target's until
//            2026-11-21). The target leads the tip by at most descent_max_lead; a tip lagging in the air gets
//            the air push (Config, "Descent in friction").
//   press    feed-forward press ramps up, then settle; the lead point height is the board top.
//   preload  the target runs ahead by `preload` (about the friction lag) at move_speed.
//   slide    the target moves along d at slide_speed; the leads on the board enter the board plane.
//            Over the hole the lead point dips in: dip_depth below the reference, the slide goes on as the
//            funnel. The slide or funnel ends on a stall (the tip moves < stall_fraction of the target
//            over stall_window), trusted as the far wall if the lead point is trust_depth below the board
//            top (the curved far wall centres the lead on the hole axis), else "shallow". No stall within
//            slide_length: "missed".
//   funnel   (tilt_search.py's, without its target lag cap and 10 N push along d: the stall test here is
//            relative) the slide over the hole: back to the slide if the lead comes back within lost_depth
//            of the reference; upright after funnel_time, or at the line's end with the lead
//            end_upright_depth deep (robot 2026-11-19, ts21_rect4 / rect6_tight: leads 0.5-1.1 mm in the
//            hole slid on to the line's end, "missed").
// Board reference (tilt_search.py 2026-11-19): the height under the lead (the tip, for the tip's depths) of a
// plane (board_plane.h) fitted to the settles and the slides' leads on the board. One height per settle until
// 2026-11-19: the tip went 15-22 um lower per mm of slide at the rectangle holes (logs/ts21_rect*, the board ~1 deg
// off level in the base frame), 0.1 mm within 5-7 mm.
// Level: with a given board plane the upright's levelling, the hold's and the retry's tilt integrator, its bound and leak
// are about the plane's normal (from its slope), not the vertical: on a board tilted 1.5 deg the simulated 0.2 mm
// L-shape hole jammed the vertical peg 4-13 mm deep. The given plane is the reference for good (the settles and slides
// feed no plane, they only move its height); without one the plane is fitted to the contacts, the level is the vertical.
// Sideways moves (lift, move) throw once the target leads the tip by max_move_force / lateral_stiffness.
//   upright  the tilt target ramps to 0 at upright_rate while the tip target rotates about the
//            current lead point, pushed towards the far wall (wall_push * press / lateral
//            stiffness) and down.
//            Once the tilt target is 0 it levels: the tilt target integrates against the measured tilt
//            (as the hold's) until that is within upright_tilt_tol, at most upright_settle.
//   hold     untilted (the tilt target integrates against the measured tilt: joint stiction; deeper than
//            jam_depth and level within the deadband it leaks back to 0 at hold_tilt_leak), the xy and z
//            targets on the tip, the yaw target on the measured yaw deeper than jam_depth
//            (the walls set it), a feed-forward push of hold_force scaled down with the downward speed.
//            A hold that has not gone hold_progress deeper for wiggle_stall wiggles: the tilt target circles
//            wiggle_amp_deg at wiggle_hz (once per hold and after each retry). Not hold_progress deeper for
//            hold_stall (hold_shallow_stall above jam_depth) from the wiggle's start: deeper than jam_depth
//            it sweeps the yaw (once per hold and after each retry: the yaw target to the + wall, the - wall,
//            then their midpoint, at yaw_rate_deg, leading the yaw by at most min(yaw_lead_deg, yaw_torque /
//            yaw_stiffness); ends when the tip goes deeper or after sweep_time); stalled again after the
//            sweep, it backs off (retry: no press, retry_force up until the tip is retry_lift above where it
//            stuck, for retry_time) and holds again, max_retries times, then "jammed". "jammed" also if the
//            tip is not jam_depth in after post_upright (not while wiggling or sweeping), stalled above
//            jam_depth, or not inserted after hold_timeout.
//            As peg_board_env/tilt_search.py 2026-11-18 (simulation, yaw error +-1 deg, L-shape 3 / 1 /
//            0.2 mm: 0.97 / 0.97 / 0.91, hexagon, triangle 1.0, the wiggle in 19 of 29 0.2 mm L successes).
// A line that fails (shallow, missed, jammed) lifts and goes on with the next; `lines` is the number of such attempts.
// Located search (tilt_search.py located_radius, 2026-11-19): a jammed line (it reached the hold) found the
// hole where the tip held: the next lines search a disc of located_radius about the tip's xy at the
// hold's start instead of the hole_error disc the run-up, slide length and lines are sized for
// (each less hole_error - located_radius; line offsets from 0 again). Once the located lines have all missed, the
// hole_error disc again from its start.
// Lifts (between lines, at the end) push up with a feed-forward while the tip
// lags (joint stiction) and wait for the tip to follow, and to clear the board top, before any
// sideways move; once clear the yaw target turns back to the start yaw at yaw_rate_deg.
// "inserted" once the tip is insert_depth below the board top (any phase from the slide on).
// Then the press is released; after inserted or the last line the program ends, otherwise the
// target lifts to the start height and moves to the next line (offsets along a: 0, +s, -s,
// +2s, ... with s = line_spacing) and starts again with the tilt.
//
// Simulation (tilt_insertion.py, 0.03 mm clearance, 3000 N/m, 200 Nm/rad, 3 deg, joint friction
// 0-1x): one line inserts a hole within about +-0.6 mm of it (+-0.5 mm with low contact force).

#pragma once

#include <algorithm>
#include <cmath>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "board_plane.h"

namespace tilt_slide {

using Vector6d = Eigen::Matrix<double, 6, 1>;

struct Config {
  double slide_dir_deg = 0.0;  // slide direction d in the board plane, from base +x towards +y
  double tilt_deg = 3.0;
  double peg_radius = 0.006;  // the lead point's distance from the peg axis along the slide direction
  // ... and across it (along a = z x d): an off-axis corner lead (the L-shape's corner along (-1, -1) in
  // tilt_search.py: 10.8 mm along, 8.3 mm across). The lead's line then runs lead_across beside the hole
  // centre, and its far-wall stall has the tip on the hole centre, as a lead on the axis.
  double lead_across = 0.0;
  // The lines' centre this far across the slide (along a) from the expected hole / the last hold
  // (2026-11-21, pipeline insert: the dip band's middle less lead_across, so that line 0 covers hole errors either
  // side; the L-shape's corner 8.3 mm across had line 0 covering -2.3..+19 mm).
  double line_centre = 0.0;
  // Explicit lines (2026-11-21, pipeline insert's belief grid): the disc search's line offsets across the slide (from
  // line_centre, m), in this order, instead of 0, +s, -s, ...; the run ends once they are used (a jam's located
  // search about its hold still runs in between, as a ring of line_spacing).
  std::vector<double> line_offsets;
  double approach = -1.0;  // tip face above the board at start, at most (m); must be set
  // Start above the board anywhere (within approach above it): the expected hole centre (the tip xy that puts the
  // peg on the hole axis, base frame) is hole_xy (has_hole_xy); the search moves to its first point in the air
  // itself. Else the tip starts lead_run_up + peg_radius before the expected hole along d.
  bool has_hole_xy = false;
  Eigen::Vector2d hole_xy = Eigen::Vector2d::Zero();
  // A known board plane (the board touches', or the board height model's): through plane_point with slope
  // plane_slope (dz/dx, dz/dy), at most max_plane_tilt_deg off level (the lead must stay the lowest point of the peg).
  bool has_board_plane = false;
  Eigen::Vector3d plane_point = Eigen::Vector3d::Zero();
  Eigen::Vector2d plane_slope = Eigen::Vector2d::Zero();
  double max_plane_tilt_deg = 2.0;
  // After the last line, if it did not insert: lift to the start height before done (the next run starts in the air).
  bool lift_at_end = false;
  // Plunge (pipeline insert, 2026-11-21: the 3 mm round hole would have taken the peg straight down): after the tare,
  // upright at the start xy (over the expected hole), the target goes down at approach_speed until the descent's
  // contact test (lag and force change) or the tip insert_depth below plunge_board_z (the board top as vision has it:
  // inserted). A contact deeper than plunge_in_depth below it is the peg in the hole mouth: the hold (as after an
  // upright). A contact above that is the board: lift to the start height, then the search as without
  // it. NaN: no plunge.
  double plunge_board_z = std::nan("");
  double plunge_in_depth = 0.003;  // m below plunge_board_z
  // Descent contacts (the plunge and the lines' descents; robot 2026-11-21, hexagon_c3mm): in free air the
  // tip trails a descending target by 3-5 mm of joint friction (16 mm from 40 mm up) and the force estimate moves
  // with it by about 6 N, so lag and force change alone "found" the board 15-40 mm above it. A contact also needs
  // the tip stopped (its z speed, filtered over contact_speed_filter, slower than contact_stall_fraction of
  // approach_speed) and the lead within board_window above the board: the known plane, else board_z_hint (vision's
  // board top; NaN: plunge_board_z, NaN too: no window). Above the window a lag beyond contact_lag_cap is contact
  // anyway (a board much higher than expected).
  // Board follow (robot 2026-11-21, triangle_c1mm): after the descent's contact the press raised the target to 1 mm
  // below the contact, the tip sat 1.7 mm above its target (stiction, the load model; the press feed-forward did not
  // move it) and the vertex slid 0.2-0.7 mm above the board, over the hole. With the board plane known, from the press
  // on the z target goes down at follow_rate x (the lead's height above the plane) while the lead is more than
  // follow_band above it, at most follow_max below the plain target; kept while the lead is dipped (funnel, upright,
  // hold: unwinding it floated the lead out of the hole in the toy plant); back up after the lift, at move_speed.
  double follow_rate = 4.0;     // 1/s
  double follow_band = 0.0;     // m
  double follow_max = 0.003;    // m
  double follow_slack = 0.0003;  // m
  double board_z_hint = std::nan("");
  double board_window = 0.0025;
  double contact_lag_cap = 0.008;
  double contact_stall_fraction = 0.25;
  double contact_speed_filter = 0.1;  // s
  // Descent in friction (robot 2026-11-21, triangle_c1mm attempts 2-5 after a jam: the tip trailed the descending
  // target by up to 9 mm in free air, the target used up approach + descent_margin with the tip still 1.9 mm above
  // the board: "no board contact" four times). The descents (the plunge's and the lines') end on the
  // TIP's travel: approach + descent_margin below the line's start height (the plunge: insert_depth + descent_margin
  // below its board z). The target runs at most descent_max_lead below the tip beyond the descent's start lag (above
  // contact_lag_cap, so that test still fires). While the tip lags the target by more than air_push_lag beyond that
  // start lag with the lead above the board window (or no board expected), a feed-forward push down grows at
  // air_push_rate up to air_push_max (tilt_search.py's air push); it holds until the descent ends, decaying at
  // lift_ff_slew only while the tip is not above its target beyond the start lag; it is scaled down linearly with the tip's downward speed to 0 at air_push_max_speed and
  // slewed to 0 outside the descents. A tip that has not gone descent_stall_progress deeper for descent_stall_time
  // with the target at the lead cap: "stalled". air_push_max 0: no push.
  double descent_max_lead = 0.009;  // m
  double air_push_lag = 0.002;  // m
  double air_push_rate = 10.0;  // N/s
  double air_push_max = 8.0;  // N
  double air_push_max_speed = 0.01;  // m/s
  double descent_stall_time = 3.0;  // s
  double descent_stall_progress = 0.0005;  // m
  // The lead point starts this far before the expected hole centre. 8.5 mm until 2026-11-19 (the simulation's
  // then 3 x clearance hole error); defaults since: the round peg (the default peg_radius) at the 1 mm hole
  // with the 5 mm error disc (tilt_search --screen: run-up 14.5, slide 28.0, spacing 1.64 x 9 lines; 0.2 mm
  // hole 14.1, 27.2, 1.08 x 11), the denser lines of the two.
  double lead_run_up = 0.0145;
  double press = 6.0;  // N
  double lateral_stiffness = 3000.0;  // N/m, for the wall push
  double contact_depth = 0.001;  // z target below the contact (the press is the feed-forward)
  double approach_speed = 0.002;
  double contact_detect = 0.0025;
  double contact_force = 2.0;  // N
  double descent_margin = 0.01;
  double move_speed = 0.01;
  double max_target_speed = 0.05;  // target rate limit (the simulation's action cap)
  double tilt_rate = 0.1;  // rad/s
  double press_ramp = 1.0;  // s
  double settle = 0.5;
  double preload = 0.001;  // about (mu press + arm friction) / lateral stiffness
  double slide_speed = 0.002;
  double slide_length = 0.028;  // target travel after the preload: the disc + 3 mm past the far rim (0.018 until 2026-11-19)
  double stall_window = 0.2;
  double stall_fraction = 0.2;
  double trust_depth = 2.0e-5;
  double wall_push = 0.25;
  double upright_rate = 0.1;  // rad/s
  // s: then jammed if the tip is not jam_depth below the board top (tilt_search.py hold_s; 2 until 2026-11-18)
  double post_upright = 4.0;
  // m below the board top: above it the peg is on the rim (shallow), below it in the hole (yaw follow, sweep,
  // retry). 3 mm until 2026-11-18 (tilt_search.py 2026-11-17: an L-shape peg centred 1-3 mm deep in the 0.2 mm hole
  // was treated as on the rim and wedged).
  double jam_depth = 0.001;
  double hold_timeout = 40.0;  // s in hold and retry: then jammed (20 until 2026-11-18: the wiggle and sweep take ~15 s)
  // Upright levelling (tilt_search.py 2026-11-17: joint stiction left 1.3-2.3 deg, the press dropped the tilted peg
  // into the 0.2 mm L-hole and straightening it there levered it into the hole's yaw limit).
  double upright_tilt_tol = 0.0052;  // rad (0.3 deg)
  double upright_settle = 2.0;  // s
  // Hold, as peg_board_env/tilt_search.py (2026-11-11, 0.2 mm hole 0.31 -> 0.88 in simulation):
  // the tilt target integrates -hold_tilt_gain x the measured tilt from upright beyond
  // hold_tilt_deadband (horizontal axes; the yaw stays): joint stiction held ~1 deg of tilt against
  // the orientation spring and wedged the peg ~9 mm deep. Frozen while the tip goes down faster than
  // hold_tilt_freeze_speed (it is going in); bounded by hold_tilt_limit (a target the hole stops the
  // peg from reaching levers on its walls); unwound at tilt_rate from the release on.
  double hold_tilt_gain = 2.0;  // 1/s
  double hold_tilt_limit = 0.035;  // rad
  double hold_tilt_deadband = 0.0026;  // rad (0.15 deg)
  double hold_tilt_freeze_speed = 0.002;  // m/s down
  // 1/s: deeper than jam_depth with the measured tilt within the deadband the tilt target leaks back to 0
  // (tilt_search.py 2026-11-17: the walls straightened the peg to 0.1-0.3 deg while the target wound to 1-2 deg,
  // ~5 Nm into the walls, and jammed it). 0: holds.
  double hold_tilt_leak = 1.0;
  // The hold's and retry's yaw target on the measured yaw deeper than jam_depth, outside a sweep (the walls set
  // it). The start yaw until 2026-11-18 (simulation: an L-shape peg wedged at the 0.2 mm hole's yaw limit).
  // The z target on the tip and a feed-forward push of hold_force, ramped from the upright's press
  // over hold_ramp and scaled down linearly with the tip's downward speed to 0 at hold_max_speed
  // (a peg breaking free fell onto the hole floor at up to 559 N peak in simulation).
  double hold_force = 12.0;  // N
  double hold_ramp = 0.5;  // s
  double hold_max_speed = 0.025;  // m/s
  double insert_depth = 0.015;
  double release_time = 0.3;
  // Before moving sideways the tip must be within lift_tolerance below the lift height (the peg
  // out of the hole) within lift_timeout of the target getting there (else it throws); before the
  // slide it must never be further than that below the target.
  double lift_tolerance = 0.005;
  double lift_timeout = 5.0;
  // ... and lift_clear above the board top once it is known (each line's contact), whatever lift_tolerance and approach are (robot 2026-11-12: with
  // lift_tolerance 5 mm > approach 3 mm a lagging tip could still be in the hole).
  double lift_clear = 0.0005;
  // N: in the lift and the move, the target's xy lead over the tip x lateral_stiffness above this throws (robot
  // 2026-11-19, ts21_rect6_tight: a peg caught 2.6 mm above the board fell 14 mm behind the move's target, 37 N and
  // rising; the moves at move_speed lag up to 3.5 mm, 10.6 N).
  double max_move_force = 18.0;
  // Lift feed-forward, as tilt_search.py's lift_force (the z spring alone sticks; robot 2026-11-12:
  // at 1000 N/m the tip stalled 7 mm below the lift target on ~7 N of joint stiction): in the lift,
  // up to lift_force N up, ramped in with the tip's lag below the target from lift_ff_start to
  // lift_ff_full, scaled down linearly with the tip's upward speed to 0 at lift_ff_max_speed, slewed
  // at lift_ff_slew N/s (to 0 at that rate outside the lift: no step).
  double lift_force = 8.0;  // N
  double lift_ff_start = 0.0005;  // m
  double lift_ff_full = 0.0015;  // m
  double lift_ff_max_speed = 0.02;  // m/s
  double lift_ff_slew = 40.0;  // N/s
  // Slide start: a tip more than sink_depth below the detected contact within sink_travel of the
  // slide is a stiction stall taken for contact (robot 2026-11-12: "contact" 6.5 mm above the
  // board, then the slide drove the tip down onto it), or the lead started over the hole.
  double sink_depth = 0.0005;  // m
  double sink_travel = 0.002;  // m of target travel from the slide start
  // m of target travel after the preload where the lead is on the board for certain (pipeline insert passes the
  // run-up less the hole's near rim, the hole error and 1 mm): a given plane's height follows the lead down there
  // without the half-dip_depth gate, and a stall there is stiction (the slide goes on), not the hole. Robot
  // 2026-11-23, L-shape 0.2 / 0.03 mm: the lead read 0.04-0.08 mm below the touched plane once the slide started
  // (0.01 at the settle), above trust_depth: the start's stiction stall became an upright 21 mm from the hole, five
  // attempts alike. 0: none (as before).
  double board_ref_travel = 0.0;
  // --start-in-hole only: until the tip has moved start_break along the slide, a stall within this much target travel
  // after the preload is the start's stiction, not a wall: the target goes on and breaks it free (what board_ref_travel
  // does for a start on the board, which --start-in-hole excludes). Robot 2026-12-21, round_c1mm 1 of 8 inserts: the
  // preload's 3 N (1 mm x 3000 N/m) did not move the peg, the slide ended "stalled" 0.2 s later after ~0.1 mm. 0: off.
  double start_grace = 0.0;     // m
  double start_break = 0.0005;  // m
  // Corner in (2026-11-25, pipeline insert's triangle_c0p2mm: five tilt searches a round from 5 mm before the rim
  // grooved the acrylic): the lead starts lead_run_up before the expected hole centre with lead_run_up inside the
  // hole's near rim, so the descent puts the lead into the hole mouth instead of onto the board. Needs a given board
  // plane (has_board_plane) as the reference: the settle does not re-anchor it to the lead (a lead in the hole would
  // become the board), and the slide-start sink check is off (the lead going down there is the point).
  bool start_in_hole = false;
  int lines = 11;  // 1 until 2026-11-19
  double line_spacing = 0.00108;  // 0.00075 until 2026-11-19
  // m: the hole error the search (lead_run_up, slide_length, lines) is sized for, and the located
  // search's disc after a jam (0: none, the next line of the hole_error disc as until 2026-11-19).
  double hole_error = 0.005;
  double located_radius = 0.002;
  // Board plane (board_plane.h): s of contact long; the slope only along directions the samples spread over more
  // than plane_span.
  double plane_memory = 5.0;  // s
  double plane_span = 0.0005;  // m
  // m: slide leads more than this above the reference stay out of the plane (as those half dip_depth
  // below it): a lead riding up on something is not the board.
  double plane_above = 0.0003;
  double dip_depth = 1.0e-4;
  // Funnel (above).
  double lost_depth = 3.0e-5;  // m
  double funnel_time = 12.0;  // s
  double end_upright_depth = 3.0e-4;  // m
  // Jam retry in the hold (tilt_search.py 2026-11-14); hold_stall inf: none.
  double hold_stall = 3.0;  // s without hold_progress
  double hold_shallow_stall = 2.0;  // s, above jam_depth: then jammed
  // Tilt wiggle of a stalled hold (tilt_search.py 2026-11-18: an L-shape peg pressed into the 0.2 mm hole's yaw
  // limit stayed there with no wrench, a 10 N lift, the tilt target at 0 or more yaw; this wiggle with the 12 N
  // press freed 7 of 7). wiggle_amp_deg 0: none.
  double wiggle_amp_deg = 0.5;
  double wiggle_hz = 1.0;
  double wiggle_stall = 1.0;  // s without hold_progress
  double wiggle_ramp = 0.25;  // s: the amplitude ramps up over this
  // Yaw sweep of a deep stall (tilt_search.py 2026-11-16); sweep_range_deg 0: none.
  double sweep_range_deg = 4.0;  // from the yaw at its start, at most, either way
  double sweep_eps_deg = 0.02;  // a wall: the yaw has not gained this for sweep_settle
  double sweep_settle = 0.5;  // s
  double sweep_time = 10.0;  // s
  double yaw_rate_deg = 6.0;  // deg/s of the yaw target (the sweep, back to the start yaw after a lift)
  double yaw_deadband_deg = 0.2;  // the sweep is back at the midpoint within this
  double yaw_lead_deg = 8.6;  // the sweep's target leads the measured yaw by at most this ...
  double yaw_torque = 2.5;  // ... and this / yaw_stiffness (Nm: joint 7 sticks at ~0.8-0.9 Nm)
  double yaw_stiffness = -1.0;  // Nm/rad, the impedance's about z (peg_search: from --stiffness); must be set
  double hold_progress = 3.0e-4;
  int max_retries = 3;
  double retry_lift = 0.002;
  double retry_force = 10.0;  // N up (the z spring alone sticks in the arm's friction)
  double retry_time = 0.7;
  // Upright is the peg axis (TCP z) straight down at the start yaw (the board top horizontal): the
  // start's tilt from it (levelling left 0.5-1 deg on the robot, 2026-11-05) is turned out at
  // tilt_rate before the first tilt; a start tilted more than max_start_tilt throws (level first).
  double max_start_tilt = 0.035;  // rad
  // Bias press: before the first tilt, 1 s still in the air; the force estimate
  // of its last 0.5 s (force_sign x O_F_ext_hat_K z, up positive: the load model's error, robot
  // 2026-11-05 ~4 N up at the board) is cancelled by a feed-forward press, ramped in 0.5 s, kept to the end.
  double force_sign = 0.0;  // of the force estimate, from --force-sign; must be +-1
  double max_bias = 8.0;  // N
};

enum Phase {
  kMove = 10, kTilt, kDescend, kPress, kSettle, kPreload, kSlide, kUpright, kHold, kRelease, kLift, kDone, kTare,
  kSpiral, kRetry, kFunnel, kPlunge
};
enum Outcome { kRunning = 0, kInserted, kMissed, kShallow, kJammed, kTimeout };  // kTimeout: spiral_search.h

inline const char* outcomeName(int outcome) {
  static const char* names[] = {"running", "inserted", "missed", "shallow", "jammed", "timeout"};
  return names[outcome];
}

struct Command {
  Eigen::Vector3d p_d;
  Eigen::Matrix3d rotation_d;
  Vector6d twist_d;
  double force;  // N along base -z
  int phase;
  int line;
  bool finished;
};

class TiltSlide {
 public:
  TiltSlide(const Config& config, const Eigen::Vector3d& start_p, const Eigen::Matrix3d& start_rotation)
      : c_(config),
        plane_(config.plane_memory, config.plane_span),
        start_p_(start_p),
        upright_(Eigen::Quaterniond::FromTwoVectors(start_rotation.col(2), -Eigen::Vector3d::UnitZ())
                     .toRotationMatrix() *
                 start_rotation) {
    const Eigen::AngleAxisd start_tilt(start_rotation * upright_.transpose());
    if (start_tilt.angle() > c_.max_start_tilt) {
      throw std::runtime_error("tilt-slide: the peg axis is " + std::to_string(start_tilt.angle() * 180.0 / M_PI) +
                               " deg from vertical at start, above max_start_tilt: level it first");
    }
    tilt_correction_ = start_tilt.angle() * start_tilt.axis();  // the target starts at the start pose
    if (std::abs(c_.force_sign) != 1.0) {
      throw std::runtime_error("tilt-slide: --force-sign must be +1 or -1 ");
    }
    if (!(c_.approach > c_.peg_radius * std::sin(tilt()) + 0.0005)) {
      throw std::runtime_error(
          "tilt-slide: --approach must be set and exceed the lead point's drop when tilting (peg radius * "
          "sin(tilt)) by 0.5 mm");
    }
    if (c_.lines < 1 || c_.line_spacing <= 0.0 || c_.slide_length <= 0.0 || c_.slide_speed <= 0.0 ||
        c_.tilt_deg <= 0.0 || c_.tilt_deg > 4.0) {
      throw std::runtime_error("tilt-slide: lines >= 1, positive spacing, length and speed, tilt in (0, 4] deg");
    }
    if (c_.located_radius < 0.0 || c_.located_radius > c_.hole_error ||
        (c_.located_radius > 0.0 && !((c_.start_in_hole || c_.lead_run_up > c_.hole_error) &&
                                      c_.slide_length > 2.0 * c_.hole_error))) {
      throw std::runtime_error("tilt-slide: located radius in [0, hole error]; with a located search the run-up above "
                               "the hole error and the slide length above twice it (sized for it), else "
                               "--located-radius 0");
    }
    if (plunges() && (!(c_.plunge_in_depth > 0.0) ||
                      start_p_.z() - c_.plunge_board_z > c_.approach + c_.descent_margin ||
                      start_p_.z() < c_.plunge_board_z)) {
      throw std::runtime_error("tilt-slide: --plunge needs a start above the board within approach + 10 mm of its "
                               "board z, and a positive in-hole depth");
    }
    if (!c_.line_offsets.empty()) {
      for (double offset : c_.line_offsets) {
        if (!std::isfinite(offset) || std::abs(offset) > c_.hole_error + 0.01) {
          throw std::runtime_error("tilt-slide: a --line-offsets offset beyond the hole error + 10 mm");
        }
      }
    }
    if (c_.start_in_hole && (!c_.has_board_plane || c_.board_ref_travel > 0.0)) {
      throw std::runtime_error("tilt-slide: --start-in-hole needs --board-plane and --board-ref-travel 0");
    }
    if (c_.start_grace < 0.0 || c_.start_grace > 0.005 || (c_.start_grace > 0.0 && !c_.start_in_hole)) {
      throw std::runtime_error("tilt-slide: --start-grace in [0, 5] mm, with --start-in-hole");
    }
    if (c_.has_board_plane && std::atan(c_.plane_slope.norm()) * 180.0 / M_PI > c_.max_plane_tilt_deg) {
      throw std::runtime_error("tilt-slide: --board-plane more than max_plane_tilt_deg off level");
    }
    if (c_.wiggle_amp_deg < 0.0 || c_.wiggle_amp_deg > 1.5 || c_.yaw_stiffness <= 0.0) {
      throw std::runtime_error("tilt-slide: --wiggle-amp-deg in [0, 1.5] deg, positive yaw stiffness (--stiffness)");
    }
    const double angle = c_.slide_dir_deg * M_PI / 180.0;
    d_ = Eigen::Vector3d(std::cos(angle), std::sin(angle), 0.0);
    a_ = Eigen::Vector3d::UnitZ().cross(d_);
    p_d_ = start_p_;
    goal_ = start_p_;
    base_ = start_p_;
    if (c_.has_hole_xy) {
      base_ = Eigen::Vector3d(c_.hole_xy.x(), c_.hole_xy.y(), start_p_.z()) - (c_.lead_run_up + c_.peg_radius) * d_;
    }
    if (c_.has_board_plane) {  // three points spanning 10 mm
      board_plane::BoardPlane given(1e9, 1e-6);
      const Eigen::Vector2d xy0 = c_.plane_point.head<2>();
      for (const Eigen::Vector2d& dxy : {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(0.01, 0.0), Eigen::Vector2d(0.0, 0.01)}) {
        given.add(xy0 + dxy, c_.plane_point.z() + c_.plane_slope.dot(dxy), 1.0);
      }
      plane_ = given;
      have_board_ = true;
    }
    centre_ = base_ + (c_.lead_run_up + c_.peg_radius) * d_;  // the expected hole
    base_ += c_.line_centre * a_;  // the tip's lines run through centre_ + line_centre a
    disc_base_ = base_;
    run_up_ = c_.lead_run_up;
    slide_length_ = c_.slide_length;
    lineOrigin();
    phase_ = kTare;
  }

  const std::vector<int>& outcomes() const { return outcomes_; }

  // f_ext_z: libfranka's O_F_ext_hat_K[2] (any sign convention: only its change is used);
  // twist: the TCP twist J dq (base frame).
  Command step(double dt, const Eigen::Vector3d& p, const Eigen::Matrix3d& rotation, const Vector6d& twist,
               double f_ext_z) {
    time_ += dt;
    phase_time_ += dt;
    tip_vz_ += (twist(2) - tip_vz_) * std::min(1.0, dt / c_.contact_speed_filter);
    const Eigen::Vector3d lead = p + rotation * upright_.transpose() * (c_.peg_radius * d_ + c_.lead_across * a_);
    Eigen::Vector3d tilt_now;  // the peg's measured tilt (rotation vector) and yaw (about the upright axis)
    double yaw_now;
    measure(rotation, &tilt_now, &yaw_now);
    if (have_board_) {  // the board plane's height under the lead and the tip, and its normal
      board_z_ = planeHeight(lead.head<2>());
      board_tip_z_ = planeHeight(p.head<2>());
      if (c_.has_board_plane) {
        const Eigen::Vector2d g = plane_.slope();
        level_ = Eigen::Vector3d(g.y(), -g.x(), 0.0);  // vertical axis (down) x (g, -1): the normal's tilt
      }
    }
    const Eigen::Vector3d tilt_level = tilt_now - level_;  // the measured tilt from the board normal
    {
      const bool on = phase_ == kPress || phase_ == kSettle || phase_ == kPreload || phase_ == kSlide ||
                      phase_ == kFunnel || phase_ == kUpright || phase_ == kHold ||
                      phase_ == kRetry;
      const bool following = on && phase_ != kFunnel && phase_ != kUpright && phase_ != kHold && phase_ != kRetry;
      // The tip above its un-offset reference (goal + contact_depth, or hold_best_ in kHold) by more than
      // follow_slack in any pressing phase: the arm does not follow down (robot: 1.7 mm).
      // Does not feed follow_dz_ back into float_up (avoids positive-feedback runaway to -follow_max on the board)
      // and compares against goal_.z() (avoids winding up during the slew from kDescend's lagging p_d_.z()).
      const double float_up =
          (phase_ == kHold) ? (p.z() - hold_best_) : (p.z() - goal_.z() - c_.contact_depth - c_.follow_slack);
      if (have_board_ && following && lead.z() - board_z_ > c_.follow_band) {
        follow_dz_ = std::max(-c_.follow_max, follow_dz_ - c_.follow_rate * (lead.z() - board_z_ - c_.follow_band) * dt);
        if (lead.z() - board_z_ > c_.follow_band + 0.0001) {
          board_floated_ = true;
        }
      } else if (have_board_ && following && board_floated_ && !board_seated_) {
        // Once a floating tip reaches the board, add 0.5 mm preload so a hole dip does not unload contact.
        follow_dz_ = std::max(-c_.follow_max, follow_dz_ - 0.0005);
        board_seated_ = true;
      } else if (on && float_up > 0.0) {
        follow_dz_ = std::max(-c_.follow_max, follow_dz_ - c_.follow_rate * float_up * dt);
      } else if (!on) {
        follow_dz_ = std::min(0.0, follow_dz_ + c_.move_speed * dt);
        board_floated_ = false;
        board_seated_ = false;
      }
    }
    Vector6d twist_d = Vector6d::Zero();
    const bool may_insert = phase_ == kSlide || phase_ == kFunnel || phase_ == kUpright || phase_ == kHold;
    const bool on_board = phase_ == kMove || phase_ == kTilt || phase_ == kDescend || phase_ == kPress ||
                          phase_ == kSettle || phase_ == kPreload;
    const bool pressing = phase_ == kPress || phase_ == kSettle || phase_ == kPreload;
    if (pressing && p.z() < contact_z_ - c_.contact_depth) {
      // The board holds a pressed tip within a fraction of a mm: a stiction stall taken for contact.
      throw std::runtime_error("tilt-slide: the tip sank more than contact_depth below the detected contact while "
                               "pressing (no board under it)");
    }
    // Not in the move and tilt at the lift height: a free-air sag there is no board taken for contact (robot
    // 2026-11-21: 2 mm in a 10 mm move at 3000 N/m, nothing under the tip).
    // Counted from the sag the descent started with (robot 2026-11-23, L-shape after a jam: the next line's start
    // hung 2.2-2.3 mm below its target in free air, joint friction after the move, and the check fired at the
    // descent's first sample, three attempts alike).
    if (on_board && phase_ != kMove && phase_ != kTilt && p.z() < p_d_.z() - c_.lift_tolerance - sag_start_) {
      // e.g. a descent that took stiction for the board: the press would drop the tip.
      throw std::runtime_error("tilt-slide: the tip is more than lift_tolerance below the target before the slide "
                               "(no board under the press, or the z axis sags)");
    }
    if (may_insert && p.z() < board_tip_z_ - c_.insert_depth) {
      finishLine(kInserted);
    }

    if (phase_ == kTare || phase_ == kMove || phase_ == kTilt || phase_ == kLift || phase_ == kRelease ||
        phase_ == kDone || (phase_ == kPlunge && !plunging_)) {
      unwindCorrection(dt);
    }
    const bool clear = !have_board_ || p.z() > board_tip_z_ + c_.lift_clear;  // out of the hole
    if ((phase_ == kLift && clear) || phase_ == kMove || phase_ == kTilt || phase_ == kTare ||
        (phase_ == kPlunge && !plunging_)) {
      const double rate = c_.yaw_rate_deg * M_PI / 180.0 * dt;
      yaw_d_ -= std::clamp(yaw_d_, -rate, rate);
    }
    wiggle_.setZero();
    switch (phase_) {
      case kMove: {
        goal_ = origin_;
        if ((p_d_ - origin_).norm() < 1e-7) {
          enter(returning_ ? kDone : tared_ ? kTilt : kTare);
        }
        break;
      }
      case kTare: {
        if (phase_time_ > 0.5) {
          tare_sum_ += f_ext_z;
          ++tare_count_;
        }
        if (phase_time_ >= 1.0) {
          bias_ = c_.force_sign * tare_sum_ / tare_count_;
          if (std::abs(bias_) > c_.max_bias) {
            throw std::runtime_error("tilt-slide: force estimate in the air " + std::to_string(bias_) +
                                     " N along z, above max_bias (load model?)");
          }
          tared_ = true;
          bias_start_ = time_;
          enter(plunges() ? kPlunge : kMove);  // the plunge; else to the first line
        }
        break;
      }
      case kPlunge: {
        if (!plunging_) {  // the start's tilt turned out and the bias press in first, as before a descent
          goal_ = p_d_;
          if (tilt_correction_.norm() == 0.0 && yaw_d_ == 0.0 && time_ - bias_start_ >= bias_ramp_) {
            plunging_ = true;
            lag_start_ = std::max(0.0, p.z() - p_d_.z());
            f_start_ = f_ext_z;
            stall_z_ = p.z();
            stall_time_ = 0.0;
          }
          break;
        }
        if (p.z() < c_.plunge_board_z - c_.insert_depth) {
          plunge_result_ = "inserted";
          finishLine(kInserted);
          break;
        }
        if (descentContact(p, lead, f_ext_z)) {
          contact_z_ = p.z();
          if (p.z() < c_.plunge_board_z - c_.plunge_in_depth) {  // in the hole mouth: hold it
            plunge_result_ = "in the hole";
            if (!have_board_) {  // the hold's depths from the vision board until something better (a settle)
              plane_.add(start_p_.head<2>(), c_.plunge_board_z, c_.settle);
              have_board_ = true;
            }
            force_ = 0.0;
            startHold(p, yaw_now);
          } else {  // on the board: up to the start height, then the search
            plunge_result_ = "on the board";
            lineOrigin();
            enter(kLift);
          }
          break;
        }
        // A backstop only: the lead cap keeps the target near the tip, the stall test ends a hung tip.
        if (start_p_.z() - goal_.z() > start_p_.z() - c_.plunge_board_z + c_.insert_depth + c_.descent_margin +
                                           lag_start_ + c_.descent_max_lead) {
          throw std::runtime_error("tilt-slide: plunge: no contact and the tip not insert_depth below --plunge's board z "
                                   "(the z axis lags?)");
        }
        descendStep(dt, p, lead, "plunge");
        twist_d(2) = -c_.approach_speed;
        break;
      }
      case kTilt: {
        phi_d_ = std::min(tilt(), phi_d_ + c_.tilt_rate * dt);
        // The descent's references (z lag, force) need the bias press and the start's tilt settled.
        const bool ready = phi_d_ >= tilt() && tilt_correction_.norm() == 0.0 && time_ - bias_start_ >= bias_ramp_;
        if (ready) {
          // Static z offset (a load model error / z stiffness, stiction), only with the tip above the target: a tip
          // sagged below it (joint friction after a sideways move) reads as a growing lag while the target comes
          // down to it, and that is not the board (robot 2026-11-21: 5.9 mm sag, "contact" 1.8 mm above the board).
          lag_start_ = std::max(0.0, p.z() - p_d_.z());
          // ... and the sag the descent starts with: the lift_tolerance check below counts from it.
          sag_start_ = std::max(0.0, p_d_.z() - p.z());
          f_start_ = f_ext_z;
          stall_z_ = p.z();
          stall_time_ = 0.0;
          enter(kDescend);
        }
        break;
      }
      case kDescend: {
        if (descentContact(p, lead, f_ext_z)) {
          contact_z_ = p.z();
          goal_.z() = p.z() - c_.contact_depth;
          enter(kPress);
          break;
        }
        // The tip's travel, not the target's (robot 2026-11-21: the target ran 9 mm ahead of a tip held by friction).
        if (origin_.z() - p.z() > c_.approach + c_.descent_margin) {
          throw std::runtime_error("tilt-slide: no board contact within --approach + descent_margin (10 mm) of the "
                                   "tip's descent");
        }
        descendStep(dt, p, lead, "descent");
        twist_d(2) = -c_.approach_speed;
        break;
      }
      case kPress: {
        force_ = c_.press * std::min(1.0, phase_time_ / c_.press_ramp);
        if (phase_time_ >= c_.press_ramp) {
          enter(kSettle);
        }
        break;
      }
      case kSettle: {
        if (phase_time_ >= c_.settle) {
          if (!c_.has_board_plane) {
            plane_.add(lead.head<2>(), lead.z(), c_.settle);
          } else if (!c_.start_in_hole) {
            // Re-anchor a given plane's height downward to the tilted, pressed lead on the board (keeps its slope):
            // an upright touch plane (peck) sits ~0.1-0.2 mm above a tilted 6 N lead due to compliance / tip geometry.
            // Never shift upward above the touched board (a floating tip must be pulled down by board_follow).
            const double dz = lead.z() - plane_.height(lead.head<2>());
            if (dz >= -0.0008 && dz < 0.0) {
              plane_z_offset_ = dz;
            }
          }
          have_board_ = true;
          board_z_ = planeHeight(lead.head<2>());
          board_tip_z_ = planeHeight(p.head<2>());
          slide_origin_ = p_d_;
          travel_ = 0.0;
          enter(kPreload);
        }
        break;
      }
      case kPreload: {
        travel_ = std::min(c_.preload, travel_ + c_.move_speed * dt);
        goal_ = slide_origin_ + travel_ * d_;
        if (travel_ >= c_.preload) {
          history_.clear();
          start_stuck_ = c_.start_grace > 0.0;
          start_s_ = p.dot(d_);
          enter(kSlide);
        }
        break;
      }
      case kSlide:
      case kFunnel: {
        if (phase_ == kSlide && !c_.start_in_hole && travel_ < c_.preload + c_.sink_travel &&
            p.z() < contact_z_ - c_.sink_depth) {
          throw std::runtime_error("tilt-slide: the tip sank more than sink_depth below the contact at the slide start "
                                   "(a stiction stall taken for contact, or the lead started over the hole: start "
                                   "further back)");
        }
        travel_ += c_.slide_speed * dt;
        goal_ = slide_origin_ + travel_ * d_;
        // A peg that drops in during the slide takes the z target with it (the z spring stays small).
        goal_.z() = std::min(goal_.z(), p.z() - c_.contact_depth);
        twist_d.head<3>() = c_.slide_speed * d_;
        // The slide's first board_ref_travel: the lead is on the board, whatever it reads; a given plane's height
        // follows it down there (not up: a floating tip must not lift the board).
        const bool on_board_for_sure = phase_ == kSlide && travel_ < c_.preload + c_.board_ref_travel;
        if (on_board_for_sure && c_.has_board_plane) {
          const double dz = lead.z() - planeHeight(lead.head<2>());
          if (dz < 0.0 && dz > -0.0008) {
            plane_z_offset_ += dz * std::min(1.0, dt / 0.1);
            board_z_ = planeHeight(lead.head<2>());
          }
        }
        const double dip = board_z_ - lead.z();
        if (!on_board_for_sure && phase_ == kSlide && dip < 0.5 * c_.dip_depth &&
            -dip < c_.plane_above) {  // on the board: the plane follows it
          if (!c_.has_board_plane) {
            plane_.add(lead.head<2>(), lead.z(), dt);
          } else {
            // Keep the given 3-point slope fixed, slowly tracking scalar z-offset (stiction breakaway at slide start).
            plane_z_offset_ = std::min(0.0, plane_z_offset_ + (lead.z() - board_z_) * std::min(1.0, dt / 1.0));
          }
        }
        if (phase_ == kSlide && dip > c_.dip_depth) {
          dipped_ = true;
          dip_lead_ = lead;
        }
        if ((phase_ == kSlide && dip > c_.dip_depth) || (phase_ == kFunnel && dip < c_.lost_depth)) {
          enter(phase_ == kSlide ? kFunnel : kSlide);  // over the hole; back on the board
          history_.clear();
          break;
        }
        history_.push_back({time_, p.dot(d_), travel_});
        while (history_.front().time < time_ - c_.stall_window) {
          history_.pop_front();
        }
        if (start_stuck_ && (p.dot(d_) - start_s_ > c_.start_break || travel_ >= c_.preload + c_.start_grace)) {
          start_stuck_ = false;
        }
        // a stall here is the start's stiction: the target goes on and breaks it free
        if (on_board_for_sure || start_stuck_) {
          history_.clear();
          history_.push_back({time_, p.dot(d_), travel_});
        } else if (phase_time_ > c_.stall_window && time_ - history_.front().time >= 0.9 * c_.stall_window) {
          const double moved = p.dot(d_) - history_.front().tip;
          const double commanded = travel_ - history_.front().travel;
          if (moved < c_.stall_fraction * commanded) {
            stall_depth_ = dip;
            if (stall_depth_ < c_.trust_depth) {
              finishLine(kShallow);
            } else {
              startUpright(rotation);
            }
            break;
          }
        }
        const bool line_end = travel_ >= c_.preload + slide_length_ + (phase_ == kFunnel ? 0.006 : 0.0);
        if (phase_ == kFunnel && (phase_time_ >= c_.funnel_time || (line_end && dip >= c_.end_upright_depth))) {
          stall_depth_ = dip;
          startUpright(rotation);
        } else if (line_end) {
          finishLine(kMissed);
        }
        break;
      }
      case kUpright: {
        phi_d_ = std::max(0.0, upright_start_ - c_.upright_rate * phase_time_);
        // Rotate about the lead point (tip = lead - R(phi) r d), pushed towards the far wall.
        const double push = c_.wall_push * c_.press / c_.lateral_stiffness;
        Eigen::Vector3d tip = lead - c_.peg_radius * (std::cos(phi_d_) * d_ - std::sin(phi_d_) * Eigen::Vector3d::UnitZ());
        tip += push * d_;
        tip += (p - tip).dot(a_) * a_;  // across the slide the target stays on the tip
        tip.z() -= c_.contact_depth;
        goal_ = tip;
        if (phi_d_ <= 0.0) {
          // Levelling: the hold's integrator nulls the measured tilt (joint stiction) before the hold's press.
          level_time_ += dt;
          integrateTilt(dt, tilt_level, twist);
          if (tilt_level.norm() <= c_.upright_tilt_tol || level_time_ >= c_.upright_settle) {
            startHold(p, yaw_now);
          }
        }
        break;
      }
      case kHold: {
        const bool shallow = p.z() > board_tip_z_ - c_.jam_depth;
        const bool deep = p.z() < board_tip_z_ - 0.0025;
        holdTiltAndYaw(dt, tilt_level, yaw_now, twist, shallow, deep);
        hold_time_ += dt;
        goal_ = p;
        const double ramp = std::min(1.0, phase_time_ / c_.hold_ramp);
        const double slow = std::clamp(1.0 - std::max(-twist(2), 0.0) / c_.hold_max_speed, 0.0, 1.0);
        force_ = (hold_start_force_ + ramp * (c_.hold_force - hold_start_force_)) * slow;
        const bool deeper = p.z() < hold_best_ - c_.hold_progress;
        if (deeper) {
          hold_best_ = p.z();
          hold_best_time_ = phase_time_;
          swept_ = false;
        }
        const bool swept_out = sweeping_ && sweepYaw(dt, yaw_now, deeper);
        if (swept_out) {
          hold_best_time_ = phase_time_;
        }
        // Tilt wiggle of a stall; the stall limit then counts from its start.
        if (!wiggling_ && !wiggled_ && !sweeping_ && !swept_out && c_.wiggle_amp_deg > 0.0 &&
            phase_time_ - hold_best_time_ >= c_.wiggle_stall) {
          wiggling_ = wiggled_ = true;
          wiggle_start_ = phase_time_;
          hold_best_time_ = phase_time_;
          ++wiggles_;
        }
        const double stall_limit = shallow ? c_.hold_shallow_stall : c_.hold_stall;
        const bool stuck = !sweeping_ && !swept_out && phase_time_ - hold_best_time_ >= stall_limit;
        if (stuck) {
          wiggling_ = false;
        }
        if (stuck && !shallow && !swept_ && c_.sweep_range_deg > 0.0) {
          sweeping_ = swept_ = true;
          sweep_centre_ = sweep_hi_ = sweep_lo_ = yaw_now;
          sweep_stage_ = 0;
          sweep_start_ = sweep_gain_time_ = phase_time_;
          ++sweeps_;
        } else if (stuck && !shallow && retries_ < c_.max_retries) {
          ++retries_;
          retry_z_ = p.z() + c_.retry_lift;
          enter(kRetry);
        } else if ((phase_time_ >= c_.post_upright && shallow && !sweeping_ && !wiggling_) || stuck ||
                   hold_time_ >= c_.hold_timeout) {
          finishLine(kJammed);
        }
        if (phase_ == kHold && wiggling_) {
          const double t = phase_time_ - wiggle_start_;
          const double amp = c_.wiggle_amp_deg * M_PI / 180.0 * std::min(1.0, t / c_.wiggle_ramp);
          const double angle = 2.0 * M_PI * c_.wiggle_hz * t;
          wiggle_ = amp * (std::sin(angle) * a_ + std::cos(angle) * d_);
        }
        break;
      }
      case kRetry: {
        holdTiltAndYaw(dt, tilt_level, yaw_now, twist, p.z() > board_tip_z_ - c_.jam_depth,
                       p.z() < board_tip_z_ - 0.0025);
        hold_time_ += dt;
        goal_ = Eigen::Vector3d(p.x(), p.y(), retry_z_);
        const double slow = std::clamp(1.0 - std::max(twist(2), 0.0) / c_.hold_max_speed, 0.0, 1.0);
        force_ = p.z() < retry_z_ ? -c_.retry_force * slow : 0.0;
        if (phase_time_ >= c_.retry_time) {
          hold_start_force_ = 0.0;
          hold_best_ = p.z();
          hold_best_time_ = 0.0;
          swept_ = wiggled_ = false;  // a wiggle and a sweep again
          enter(kHold);
        }
        break;
      }
      case kRelease: {
        force_ = release_force_ * std::max(0.0, 1.0 - phase_time_ / c_.release_time);
        if (phase_time_ >= c_.release_time + 0.2) {
          force_ = 0.0;
          const int outcome = outcomes_.back();
          // Only re-centre a located search on a jam near the expected hole (not a false dip far back on the board).
          const bool hold_near_hole =
              held_ && (hold_xy_ - centre_.head<2>()).norm() <= c_.hole_error + std::max(0.005, c_.located_radius);
          // Explicit lines: done once the next line would be a disc line past the list.
          const bool located_next = (outcome == kJammed && c_.located_radius > 0.0 && hold_near_hole) ||
                                    (located_ && ring_ + 1 < locatedLines());
          const bool offsets_done = !c_.line_offsets.empty() && !located_next &&
                                    offset_index_ + (located_ ? 0 : 1) >= c_.line_offsets.size();
          const bool last = outcome == kInserted || line_ + 1 >= c_.lines || offsets_done;
          if (last && outcome != kInserted && c_.lift_at_end && !returning_) {
            origin_ = Eigen::Vector3d(p_d_.x(), p_d_.y(), base_.z());  // up to the start height, done
            returning_ = true;
            enter(kLift);
          } else if (last) {
            enter(kDone);
          } else {
            if (!located_) {
              ++offset_index_;  // a disc line done (explicit lines: the next offset)
            }
            ++line_;
            if (outcome == kJammed && c_.located_radius > 0.0 && hold_near_hole) {
              searchAbout(true);
            } else if (located_ && ring_ + 1 >= locatedLines()) {
              searchAbout(false);
            } else {
              ++ring_;
            }
            lineOrigin();
            enter(kLift);
          }
        }
        break;
      }
      case kLift: {
        goal_ = Eigen::Vector3d(p_d_.x(), p_d_.y(), origin_.z());
        phi_d_ = std::max(0.0, phi_d_ - c_.tilt_rate * dt);
        if (std::abs(p_d_.z() - origin_.z()) < 1e-7 && phi_d_ <= 0.0 && tilt_correction_.norm() == 0.0) {
          if (p.z() > origin_.z() - c_.lift_tolerance && clear) {
            if (yaw_d_ == 0.0) {  // back at the start yaw (it turns once clear)
              enter(kMove);
            }
          } else if ((lifted_ += dt) > c_.lift_timeout) {
            throw std::runtime_error("tilt-slide: the tip did not follow the lift (peg stuck in the hole, or a "
                                     "load model error sags it): not moving sideways");
          }
        }
        break;
      }
      case kDone:
      case kSpiral:  // spiral_search.h
        break;
    }

    // Rate-limited target (phase switches move it at most max_target_speed; lift and move at move_speed).
    const double speed = (phase_ == kLift || phase_ == kMove) ? c_.move_speed : c_.max_target_speed;
    const Eigen::Vector3d step = goal_ - p_d_;
    const double max_step = speed * dt;
    p_d_ = step.norm() <= max_step ? goal_ : Eigen::Vector3d(p_d_ + step / step.norm() * max_step);
    if (phase_ == kDescend || (phase_ == kPlunge && plunging_)) {
      p_d_ = goal_;  // moves at approach_speed itself
    }
    if ((phase_ == kLift || phase_ == kMove) && (p_d_ - p).head<2>().norm() * c_.lateral_stiffness > c_.max_move_force) {
      throw std::runtime_error("tilt-slide: the tip lags the lift / move target sideways by more than max_move_force "
                               "/ lateral_stiffness (the peg caught on the board or in the hole)");
    }

    // Lift feed-forward (N up): only while the tip lags below a lift target, less as it speeds up.
    double lift_want = 0.0;
    if (phase_ == kLift) {
      const double lag = p_d_.z() - p.z();
      const double ramp = std::clamp((lag - c_.lift_ff_start) / (c_.lift_ff_full - c_.lift_ff_start), 0.0, 1.0);
      const double slow = std::clamp(1.0 - std::max(twist(2), 0.0) / c_.lift_ff_max_speed, 0.0, 1.0);
      lift_want = c_.lift_force * ramp * slow;
    }
    lift_ff_ += std::clamp(lift_want - lift_ff_, -c_.lift_ff_slew * dt, c_.lift_ff_slew * dt);
    // Air push (N down): descendStep grows it; outside the descents it slews back to 0.
    if (!(phase_ == kDescend || (phase_ == kPlunge && plunging_))) {
      air_push_ = std::max(0.0, air_push_ - c_.lift_ff_slew * dt);
    }
    const double air_slow = std::clamp(1.0 - std::max(-twist(2), 0.0) / c_.air_push_max_speed, 0.0, 1.0);

    Command command;
    command.p_d = p_d_;
    command.p_d.z() += follow_dz_;
    const Eigen::Vector3d tilt_d = tilt_correction_ + wiggle_;
    const double correction = tilt_d.norm();
    const Eigen::Matrix3d corrected =
        correction > 0.0 ? Eigen::AngleAxisd(correction, tilt_d / correction).toRotationMatrix()
                         : Eigen::Matrix3d::Identity();
    command.rotation_d = corrected * Eigen::AngleAxisd(yaw_d_, upright_.col(2)).toRotationMatrix() *
                         Eigen::AngleAxisd(phi_d_, a_).toRotationMatrix() * upright_;
    command.twist_d = twist_d;
    command.force =
        force_ + (tared_ ? bias_ * std::min(1.0, (time_ - bias_start_) / bias_ramp_) : 0.0) - lift_ff_ +
        air_push_ * air_slow;
    command.phase = phase_;
    command.line = line_;
    command.finished = phase_ == kDone && phase_time_ >= 1.0;
    return command;
  }

  int retries() const { return retries_; }  // of the last hold
  double stallDepth() const { return stall_depth_; }
  double followDz() const { return follow_dz_; }  // m, the board follow's offset of the z target
  double tiltCorrection() const { return tilt_correction_.norm(); }  // rad, the hold's integrated tilt target
  double boardTipZ() const { return board_tip_z_; }  // the board plane under the tip (this step)
  double bias() const { return bias_; }  // N, the bias press (from the tare on)
  double yawTarget() const { return yaw_d_; }  // rad about the upright axis from the start yaw
  int wiggles() const { return wiggles_; }  // of the run
  int locates() const { return locates_; }  // located searches started (after a jam), of the run
  int unlocates() const { return unlocates_; }  // ... that missed: the hole_error disc again
  int sweeps() const { return sweeps_; }
  double airPush() const { return air_push_; }  // N down, this step's descent air push (before speed scaling)
  double airPushPeak() const { return air_push_peak_; }  // N, the run's largest
  // The belief this run leaves (base frame): the tip xy at the last hold's start (on the hole axis, held()), the
  // lead at the last dip over the hole (dipped()), the slide direction, the board plane (planeKnown()).
  bool held() const { return held_; }
  const std::string& plungeResult() const { return plunge_result_; }  // none, inserted, in the hole, on the board
  Eigen::Vector2d holdXy() const { return hold_xy_; }
  bool dipped() const { return dipped_; }
  Eigen::Vector3d dipLead() const { return dip_lead_; }
  Eigen::Vector3d slideDir() const { return d_; }
  bool planeKnown() const { return have_board_ && plane_.known(); }
  double planeHeight(const Eigen::Vector2d& xy) const { return plane_.height(xy) + plane_z_offset_; }
  Eigen::Vector2d planeSlope() const { return plane_.slope(); }
  Eigen::Vector3d expectedHole() const { return centre_; }  // at the start height

 private:
  struct Sample {
    double time, tip, travel;
  };

  double tilt() const { return c_.tilt_deg * M_PI / 180.0; }

  // The peg's tilt from upright (rotation vector of its axis from the upright axis: horizontal) and its yaw about
  // the upright axis: rotation = R(tilt) R(yaw, upright axis) upright_ (the command's order).
  void measure(const Eigen::Matrix3d& rotation, Eigen::Vector3d* tilt, double* yaw) const {
    const Eigen::Vector3d u0 = upright_.col(2), u1 = rotation.col(2);
    const Eigen::Vector3d v = u0.cross(u1);
    const double s = v.norm();
    *tilt = s > 1e-12 ? Eigen::Vector3d(std::atan2(s, u0.dot(u1)) / s * v) : Eigen::Vector3d::Zero();
    const double angle = tilt->norm();
    const Eigen::Matrix3d swing =
        angle > 0.0 ? Eigen::AngleAxisd(angle, *tilt / angle).toRotationMatrix() : Eigen::Matrix3d::Identity();
    const Eigen::Quaterniond twist(swing.transpose() * rotation * upright_.transpose());  // about u0
    *yaw = 2.0 * std::atan2(twist.vec().dot(u0), twist.w());
    *yaw = std::remainder(*yaw, 2.0 * M_PI);
  }

  // Hold and retry: the tilt integrator (not while wiggling), its leak to the measured axis once in the hole,
  // and the yaw target on the measured yaw. tilt: the measured tilt from level.
  void holdTiltAndYaw(double dt, const Eigen::Vector3d& tilt, double yaw, const Vector6d& twist, bool shallow,
                      bool deep) {
    const Eigen::Vector3d tilt_now = level_ + tilt;
    if (deep && !wiggling_ && tilt.norm() <= 0.015) {
      // Deep inside the hole (>= 2.5 mm): the walls define the true axis; let tilt_correction_ relax to the
      // measured peg axis (as the yaw target below) so orientation stiffness does not wedge tight (0.03 mm) pegs.
      tilt_correction_ = tilt_now + std::exp(-2.0 * c_.hold_tilt_leak * dt) * (tilt_correction_ - tilt_now);
    } else {
      if (!wiggling_) {
        integrateTilt(dt, tilt, twist);
      }
      if (!shallow && !wiggling_ && tilt.norm() <= c_.hold_tilt_deadband) {
        tilt_correction_ = tilt_now + std::exp(-c_.hold_tilt_leak * dt) * (tilt_correction_ - tilt_now);
      }
    }
    if (!sweeping_ && !shallow) {
      yaw_d_ = yaw;
    }
  }

  // One step of the yaw sweep (tilt_search.py): out to the + wall, across to the - wall, back to their midpoint.
  // Returns true when it is over (back at the midpoint, or timed out); a tip that went deeper ends it too.
  bool sweepYaw(double dt, double yaw, bool deeper) {
    const double deg = M_PI / 180.0;
    const double lead_cap = std::min(c_.yaw_lead_deg * deg, c_.yaw_torque / c_.yaw_stiffness);
    const double range = c_.sweep_range_deg * deg, eps = c_.sweep_eps_deg * deg;
    if (sweep_stage_ == 0 && yaw > sweep_hi_ + eps) {
      sweep_hi_ = yaw;
      sweep_gain_time_ = phase_time_;
    } else if (sweep_stage_ == 1 && yaw < sweep_lo_ - eps) {
      sweep_lo_ = yaw;
      sweep_gain_time_ = phase_time_;
    }
    const bool walled = phase_time_ - sweep_gain_time_ >= c_.sweep_settle;
    if (sweep_stage_ == 0 && (walled || yaw - sweep_centre_ >= range)) {
      sweep_stage_ = 1;
      sweep_gain_time_ = phase_time_;
      sweep_lo_ = yaw;
      yaw_d_ = yaw;  // the target's lead unwound: no push into the wall
    } else if (sweep_stage_ == 1 && (walled || sweep_centre_ - yaw >= range)) {
      sweep_stage_ = 2;
      yaw_d_ = yaw;
    }
    const double mid = 0.5 * (sweep_hi_ + sweep_lo_);
    const double off = yaw - mid;
    const bool back = sweep_stage_ == 2 && std::abs(off) <= c_.yaw_deadband_deg * deg;
    if (!back) {
      const double direction = sweep_stage_ == 0 ? 1.0 : sweep_stage_ == 1 ? -1.0 : (off > 0.0 ? -1.0 : 1.0);
      yaw_d_ += direction * c_.yaw_rate_deg * deg * dt;
    }
    yaw_d_ = std::clamp(yaw_d_, yaw - lead_cap, yaw + lead_cap);
    const bool swept_out = back || phase_time_ - sweep_start_ >= c_.sweep_time;
    if (deeper || swept_out) {
      sweeping_ = false;
      yaw_d_ = back ? mid : yaw;
    }
    return swept_out;
  }

  // The tilt target integrates against the measured tilt from level (tilt; horizontal axes), within hold_tilt_limit
  // of level.
  void integrateTilt(double dt, const Eigen::Vector3d& tilt, const Vector6d& twist) {
    const double tilt_norm = tilt.norm();
    const bool going_in = -twist(2) > c_.hold_tilt_freeze_speed;
    if (tilt_norm > c_.hold_tilt_deadband && !going_in) {
      tilt_correction_ -= c_.hold_tilt_gain * dt * (tilt_norm - c_.hold_tilt_deadband) / tilt_norm * tilt;
    }
    const Eigen::Vector3d off = tilt_correction_ - level_;
    if (off.norm() > c_.hold_tilt_limit) {
      tilt_correction_ = level_ + c_.hold_tilt_limit / off.norm() * off;
    }
  }

  void lineOrigin() {
    if (!c_.line_offsets.empty() && !located_) {  // explicit lines, in their order
      origin_ = base_ + c_.line_offsets[std::min(offset_index_, c_.line_offsets.size() - 1)] * a_;
      return;
    }
    // 0, +s, -s, +2s, -2s, ...
    const int k = (ring_ + 1) / 2;
    const double offset = (ring_ % 2 == 1 ? 1.0 : -1.0) * k * c_.line_spacing;
    origin_ = base_ + offset * a_;
  }

  int locatedLines() const { return 1 + 2 * static_cast<int>(std::ceil(c_.located_radius / c_.line_spacing - 1e-9)); }

  // The search about the hole located by the last hold (the tip there is on the hole axis), or the hole_error disc
  // about the expected hole again; line offsets from 0.
  void searchAbout(bool located) {
    located_ = located;
    const double shrink = located ? c_.hole_error - c_.located_radius : 0.0;
    run_up_ = c_.lead_run_up - shrink;
    slide_length_ = c_.slide_length - 2.0 * shrink;
    base_ = located ? Eigen::Vector3d(hold_xy_.x(), hold_xy_.y(), disc_base_.z()) - (run_up_ + c_.peg_radius) * d_ +
                          c_.line_centre * a_
                    : disc_base_;
    ring_ = 0;
    ++(located ? locates_ : unlocates_);
  }

  // The tilt correction (the start's tilt, the hold's integral) towards 0 at tilt_rate.
  void unwindCorrection(double dt) {
    const double correction = tilt_correction_.norm();
    if (correction > 0.0) {
      tilt_correction_ *= std::max(0.0, correction - c_.tilt_rate * dt) / correction;
    }
  }

  bool plunges() const { return std::isfinite(c_.plunge_board_z); }

  // A descent's contact: the tip lags the target by contact_detect more than at its start, the force estimate
  // changed by contact_force, the tip has stopped, and the lead is within board_window above the board expected
  // there (or the lag is beyond contact_lag_cap).
  bool descentContact(const Eigen::Vector3d& p, const Eigen::Vector3d& lead, double f_ext_z) const {
    const double lag = p.z() - p_d_.z() - lag_start_;
    if (lag <= c_.contact_detect || std::abs(f_ext_z - f_start_) <= c_.contact_force) {
      return false;
    }
    if (tip_vz_ < -c_.contact_stall_fraction * c_.approach_speed) {
      return false;  // still going down: friction lag in the air
    }
    const double expected = expectedBoard();
    return !std::isfinite(expected) || lead.z() < expected + c_.board_window || lag > c_.contact_lag_cap;
  }

  // The board top a descent expects under the lead: the plane once known, else --board-z, else --plunge's z (NaN:
  // none).
  double expectedBoard() const {
    const double hint = std::isfinite(c_.board_z_hint) ? c_.board_z_hint : c_.plunge_board_z;
    return have_board_ ? board_z_ : hint;
  }

  // One step of a descent's target (the plunge's, the lines'): down at approach_speed, at most
  // descent_max_lead below the tip beyond the start lag; the air push while the tip lags in the air. Throws once the
  // tip has not gone descent_stall_progress deeper for descent_stall_time with the target at that cap.
  void descendStep(double dt, const Eigen::Vector3d& p, const Eigen::Vector3d& lead, const char* what) {
    goal_.z() -= c_.approach_speed * dt;
    const double floor = p.z() - lag_start_ - c_.descent_max_lead;
    const bool capped = goal_.z() <= floor;
    if (capped) {
      goal_.z() = floor;
    }
    if (!capped || p.z() < stall_z_ - c_.descent_stall_progress) {
      stall_z_ = p.z();
      stall_time_ = 0.0;
    } else if ((stall_time_ += dt) >= c_.descent_stall_time) {
      throw std::runtime_error(std::string("tilt-slide: ") + what + ": the tip stalled " +
                               std::to_string(c_.descent_max_lead * 1e3) + " mm above its target for " +
                               std::to_string(c_.descent_stall_time) + " s with " + std::to_string(air_push_) +
                               " N of air push and no contact (friction, or the board far off)");
    }
    const double lag = p.z() - goal_.z() - lag_start_;
    const double expected = expectedBoard();
    const bool in_air = !std::isfinite(expected) || lead.z() > expected + c_.board_window;
    // Held otherwise: a push that let go in the air stopped the tip there, and a stop in the board window with the
    // friction lag reads as contact (the toy plant's sticky air).
    if (in_air && lag > c_.air_push_lag) {
      air_push_ = std::min(c_.air_push_max, air_push_ + c_.air_push_rate * dt);
    } else if (lag < 0.0) {
      air_push_ = std::max(0.0, air_push_ - c_.lift_ff_slew * dt);  // the tip caught up: no push past the target
    }
    air_push_peak_ = std::max(air_push_peak_, air_push_);
  }

  // The hold from here (after the upright, or a plunge that went into the hole mouth).
  void startHold(const Eigen::Vector3d& p, double yaw_now) {
    // If the board follow was active to overcome an upward float, keep command.p_d.z() continuous as goal_.z()
    // steps up by +contact_depth (from p.z() - contact_depth to p.z()) so a floating tip does not lift off.
    if (follow_dz_ < -1e-6) {
      follow_dz_ = std::max(-c_.follow_max, follow_dz_ - c_.contact_depth - c_.follow_slack);
    }
    hold_start_force_ = force_;
    hold_xy_ = p.head<2>();
    held_ = true;
    hold_best_ = p.z();
    hold_best_time_ = 0.0;
    hold_time_ = 0.0;
    retries_ = 0;
    yaw_d_ = yaw_now;  // no yaw torque from the switch
    sweeping_ = swept_ = wiggling_ = wiggled_ = false;
    enter(kHold);
  }

  // Upright from the measured tilt about a (the slide's), at the far wall.
  void startUpright(const Eigen::Matrix3d& rotation) {
    const Eigen::AngleAxisd tilt_now(rotation * upright_.transpose());
    upright_start_ = std::max(0.0, tilt_now.angle() * tilt_now.axis().dot(a_));
    phi_d_ = upright_start_;
    level_time_ = 0.0;
    enter(kUpright);
  }

  void enter(Phase phase) {
    phase_ = phase;
    phase_time_ = 0.0;
    lifted_ = 0.0;
  }

  void finishLine(Outcome outcome) {
    outcomes_.push_back(outcome);
    release_force_ = force_;
    goal_ = p_d_;
    enter(kRelease);
  }

  Config c_;
  board_plane::BoardPlane plane_;
  Eigen::Vector3d start_p_;
  Eigen::Matrix3d upright_;
  Eigen::Vector3d d_, a_;
  Eigen::Vector3d base_, origin_, slide_origin_;
  Eigen::Vector3d disc_base_;  // base_ of the hole_error disc search
  Eigen::Vector3d centre_;  // the expected hole centre (start height)
  bool returning_ = false;  // lifting to the start height at the end (lift_at_end), then done
  Eigen::Vector2d hold_xy_ = Eigen::Vector2d::Zero();  // tip xy at the last hold's start
  bool located_ = false;  // searching about hold_xy_
  bool held_ = false;  // a hold started
  bool plunging_ = false;  // the plunge's descent has started
  std::string plunge_result_ = "none";
  bool dipped_ = false;
  Eigen::Vector3d dip_lead_ = Eigen::Vector3d::Zero();
  int ring_ = 0;  // the line's offset (0, +s, -s, ...) in the current search
  size_t offset_index_ = 0;  // explicit lines: the current disc line's
  int locates_ = 0, unlocates_ = 0;
  double run_up_ = 0.0, slide_length_ = 0.0;  // the current search's
  Eigen::Vector3d p_d_, goal_;
  double phi_d_ = 0.0;
  Eigen::Vector3d tilt_correction_ = Eigen::Vector3d::Zero();  // rotation vector (base frame) on the target
  double hold_start_force_ = 0.0;
  double hold_best_ = 0.0;  // deepest tip z of the hold since its start / the last retry
  double hold_best_time_ = 0.0;  // phase time it got hold_progress deeper
  double hold_time_ = 0.0;  // s in hold and retry since the upright
  int retries_ = 0;
  double retry_z_ = 0.0;
  double yaw_d_ = 0.0;  // yaw target about the upright axis from the start yaw
  double level_time_ = 0.0;  // s in the upright with the tilt target at 0
  Eigen::Vector3d wiggle_ = Eigen::Vector3d::Zero();  // this step's wiggle on the tilt target (rotation vector)
  bool wiggling_ = false, wiggled_ = false;  // wiggling; it has, since the hold began or the last retry
  double wiggle_start_ = 0.0;  // phase time
  bool sweeping_ = false, swept_ = false;  // sweeping the yaw; it has, since the tip last went deeper or a retry
  int sweep_stage_ = 0;  // 0: to the + wall, 1: to the - wall, 2: to the midpoint
  double sweep_centre_ = 0.0, sweep_hi_ = 0.0, sweep_lo_ = 0.0;  // measured yaw at the start, extremes
  double sweep_start_ = 0.0, sweep_gain_time_ = 0.0;  // phase times: the start, the last gain
  int wiggles_ = 0, sweeps_ = 0;
  static constexpr double bias_ramp_ = 0.5;  // s
  bool tared_ = false;
  double tare_sum_ = 0.0;
  int tare_count_ = 0;
  double bias_ = 0.0;  // N down (cancels the force estimate's z in the air, up positive)
  double bias_start_ = 0.0;
  double force_ = 0.0;
  double release_force_ = 0.0;
  double time_ = 0.0;
  double phase_time_ = 0.0;
  double board_z_ = 0.0;  // the board plane's height under the lead (this step)
  double board_tip_z_ = 0.0;  // ... under the tip
  double plane_z_offset_ = 0.0;  // scalar height re-anchor for a given --board-plane (keeps its slope)
  bool have_board_ = false;  // the plane known (given, or a line's contact)
  Eigen::Vector3d level_ = Eigen::Vector3d::Zero();  // the board normal's tilt from the vertical (rotation vector)
  double lift_ff_ = 0.0;  // N up, the lift feed-forward
  double air_push_ = 0.0;  // N down, the descents' air push (before its speed scaling)
  double air_push_peak_ = 0.0;  // N, the run's largest
  double stall_z_ = 0.0;  // tip z the descent's stall test counts from
  double stall_time_ = 0.0;  // s at the lead cap without descent_stall_progress
  double travel_ = 0.0;
  bool start_stuck_ = false;  // the slide's start, the tip not yet broken free (Config::start_grace)
  double start_s_ = 0.0;      // the tip along the slide at its start
  double upright_start_ = 0.0;
  double stall_depth_ = 0.0;
  double lag_start_ = 0.0;
  double sag_start_ = 0.0;  // m: the tip below its target when the descent started (free-air sag)
  double tip_vz_ = 0.0;  // m/s, the tip's z speed filtered over contact_speed_filter
  double follow_dz_ = 0.0;  // m (<= 0): the board follow's offset of the z target
  bool board_floated_ = false;  // saw the lead float above the board in this press/slide
  bool board_seated_ = false;  // added touchdown preload after floating
  double contact_z_ = 0.0;
  double f_start_ = 0.0;  // f_ext_z when the descent started  // tip height when the descent detected the board
  double lifted_ = 0.0;  // time in kLift with the target at the lift height
  int line_ = 0;
  Phase phase_ = kTilt;
  std::deque<Sample> history_;
  std::vector<int> outcomes_;
};

}  // namespace tilt_slide
