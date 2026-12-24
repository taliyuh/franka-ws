"""`pipeline` command line. See pipeline/README.md and pipeline/DETAILS.md."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from board_pipeline import campaign, extract, eye_in_hand, grasp, insert, panda, ros, submission, timeline
from board_pipeline.config import Config, PipelineError, load_yaml
from board_pipeline.session import (BOARD_POSE, CALIBRATION, REUSED, Context, Session,
                                    run_stage, step_status)

STAGES = ("calibrate", "locate")
LIMIT_WARNING_RAD = 0.1    # warn when a planned joint is this close to its limit


def _holes(cfg: Config) -> dict:
    return load_yaml(cfg.path(cfg["holes"]))["holes"]


# ------------------------------------------------------------------ commands
def cmd_new(cfg: Config, args) -> None:
    source = Session.open(cfg, args.calib_from) if args.calib_from else None
    session = Session.create(cfg, args.name, source)
    print(f"created session {session.name} and made it current")
    print(f"  {session.path}")
    if source:
        print(f"  calibration reused from {source.name}; next: `pipeline locate`")
    else:
        print("  next: launch the camera in the container, then `pipeline calibrate`")


def cmd_use(cfg: Config, args) -> None:
    session = Session.open(cfg, args.name)
    session.make_current()
    print(f"current session: {session.name}")


def cmd_sessions(cfg: Config, args) -> None:
    link = Session.current_link(cfg)
    current = link.resolve().name if link.is_symlink() else None
    found = sorted(p for p in cfg.sessions_dir.glob("*") if not p.is_symlink() and (p / "config.yaml").exists()) \
        if cfg.sessions_dir.exists() else []
    if not found:
        print("no sessions yet; `pipeline new`")
    for path in found:
        products = [n for n in (CALIBRATION, BOARD_POSE) if (path / n).exists()]
        mark = "*" if path.name == current else " "
        print(f"{mark} {path.name:32s} {', '.join(products) or '-'}")


def cmd_status(cfg: Config, args) -> None:
    session = Session.open(cfg, args.session)
    print(f"session {session.name}\n  {session.path}")
    reused = session.path / REUSED
    for stage in STAGES:
        print(f"\n{stage}:")
        if stage == "calibrate" and reused.exists() and not (session.path / stage).exists():
            print(f"  calibration reused from {reused.read_text().strip()}")
            continue
        for index, step in enumerate(eye_in_hand.make_steps(stage), 1):
            print(f"  {index}. {step.name:9s} {step_status(session.path / stage, index, step)}")
    print()
    for name in (CALIBRATION, BOARD_POSE):
        path = session.path / name
        print(f"{name:17s} {'present' if path.exists() else 'missing'}")
    calibration = session.path / CALIBRATION
    if calibration.exists():
        quality = json.loads(calibration.read_text()).get("quality", {})
        if "loo_median_mm" in quality:
            print(f"  calibration leave-one-out: median {quality['loo_median_mm']:.3f} mm, "
                  f"p90 {quality['loo_p90_mm']:.3f} mm")


def cmd_stage(cfg: Config, args) -> None:
    session = Session.open(cfg, args.session)
    if args.command == "locate" and not (session.path / CALIBRATION).exists():
        raise PipelineError(f"{session.name} has no {CALIBRATION}; run `pipeline calibrate`, or start "
                            "a session with `pipeline new --calib-from <session>`")
    if args.command == "calibrate":
        stale = ("locate", CALIBRATION, BOARD_POSE, "targets", REUSED)
    else:
        stale = (BOARD_POSE, "targets")
    print(f"session {session.name}")
    _base_calibration_note(session, args)
    context = Context(session, session.cfg, args)
    recording = contextlib.nullcontext()
    if args.command == "locate":
        # Wall-clock timeline + ROS joint states (locate moves through robot.launch), for replaying the run.
        # Outside locate/: --fresh deletes that folder after this starts.
        rec_dir = session.path / "recordings" / f"locate_{datetime.datetime.now():%Y-%m-%d_%H%M%S}"
        recording = _locate_recording(session.cfg, rec_dir)
        print(f"  recording timeline and joint states to {rec_dir}")
    with recording:
        finished = run_stage(context, args.command, eye_in_hand.make_steps(args.command), args.fresh,
                             args.from_step, on_rerun=lambda: session.invalidate(*stale),
                             until=args.until)
    if not finished:
        return
    nxt = "pipeline check --hole <name>"
    if args.command == "calibrate":
        nxt = ("pipeline check --hole <name>` if the board has not moved, else `pipeline locate"
               if (session.path / BOARD_POSE).exists() else "pipeline locate")
    print(f"\n{args.command} finished. Next: `{nxt}`")


@contextlib.contextmanager
def _locate_recording(cfg: Config, rec_dir: Path):
    with timeline.opened(rec_dir / "timeline.jsonl", command="locate"), timeline.joint_recorder(cfg, rec_dir):
        yield


def _base_calibration_note(session: Session, args) -> None:
    """Say where calibrate's camera parameters and joint offsets come from, and when a --fit flag
    would not reach the step it changes."""
    if args.command != "calibrate":
        return
    base = session.cfg["eye_in_hand"].get("base_calibration") or {}
    stage_steps = eye_in_hand.make_steps("calibrate")
    steps = [s.name for s in stage_steps]
    for flag, key, step, what in (("fit_intrinsics", "intrinsics", "fit", "camera parameters"),
                                  ("fit_joint_offsets", "joint_offsets_rad", "solve", "joint offsets")):
        fitting = getattr(args, flag, False)
        if key not in base:
            source = "fitted from the board views (this session's config has no base_calibration)"
        elif fitting:
            source = f"fitted from the board views (--{flag.replace('_', '-')})"
        else:
            source = f"fixed from base_calibration ({base.get(key.replace('_rad', '') + '_source', 'config')})"
        print(f"  {what}: {source}")
        index = steps.index(step) + 1
        done = step_status(session.path / "calibrate", index, stage_steps[index - 1])
        rerun = args.fresh or (args.from_step in steps[:index])
        if fitting and done.startswith("done") and not rerun:
            print(f"  note: `{step}` is already done, so --{flag.replace('_', '-')} changes nothing; "
                  f"add --from {step}")


def cmd_holes(cfg: Config, args) -> None:
    holes = _holes(cfg)
    board = None
    if args.session or Session.current_link(cfg).is_symlink():
        try:
            path = Session.open(cfg, args.session).path / BOARD_POSE
            if path.exists():
                board = np.asarray(json.loads(path.read_text())["T_base_board"])
        except PipelineError:
            pass
    print(f"{'hole':20s} {'board x':>9s} {'board y':>9s} {'yaw':>8s}"
          + ("   base x/y/z (mm, from board_pose.json)" if board is not None else ""))
    for name, hole in holes.items():
        line = f"{name:20s} {hole['x_m'] * 1e3:8.2f}mm {hole['y_m'] * 1e3:8.2f}mm {hole['yaw_deg']:7.2f}°"
        if board is not None:
            point = board @ np.array([hole["x_m"], hole["y_m"], 0.025, 1.0])
            line += "   " + " ".join(f"{v * 1e3:8.2f}" for v in point[:3])
        print(line)


def _print_turns(tool, candidates, start) -> None:
    """One line per symmetric turn of the peg: joint 7 at the hole, the chosen one marked."""
    shape_turns = "any turn" if tool.period == 0 else \
        "no turn" if len(candidates) == 1 else f"turns every {math.degrees(tool.period):g} deg"
    origin = f"joint 7 now {start[6]:+.2f} rad" if start is not None else \
        "no robot state, keeping joint 7 near mid-range"
    elbow = f"; elbow arm angle {math.degrees(tool.arm_angle):+.0f} deg (fallback)" if tool.arm_angle else ""
    print(f"{tool.shape} peg: {shape_turns}; {origin}{elbow}")
    if tool.period == 0:
        candidates = [c for c in candidates if c[0].turn == tool.turn]
    for option, q in candidates:
        mark = "->" if option.turn == tool.turn else "  "
        j7 = "unreachable" if q is None else \
            f"j7 {q[6]:+.2f} rad ({grasp.wrist_margin(q[6]):.2f} rad from its limit)" \
            + ("" if start is None else f", turn {q[6] - start[6]:+.2f} rad")
        print(f"  {mark} turn {math.degrees(option.turn):+7.1f} deg: {j7}")


def _planned_joints(target, tool):
    """The joints the arm is meant to have at the hole, as commanded (nominal) angles.

    eye_in_hand writes them to the target file (the joint-offset correction is
    only valid there); otherwise they are the ones choose_turn predicted.
    """
    planned = json.loads(target.read_text()).get("source", {}).get("q_command_rad")
    return np.asarray(planned, float) if planned is not None else tool.joints


def _probe_target(session: Session, holes: dict, name: str, tip_from: str | None, height_mm: float,
                  turn_deg: float = 0.0, joint_correction: bool = True, mirror: bool = False):
    """Write one hole's target and tool files; returns (tool, tip source, target file, probe_board argv).
    mirror: the peg is the CAD's mirror image (grasp.mirror_seat; extract.mirrored_shapes)."""
    if name not in holes:
        raise PipelineError(f"unknown hole {name!r}; `pipeline holes` lists them")
    hole = holes[name]
    board = np.asarray(json.loads(session.require(BOARD_POSE, "run `pipeline locate` first")
                                  .read_text())["T_base_board"])
    # The wrist turn is measured from where the arm stands now; without a
    # robot state, joint 7 is kept near mid-range.
    start = ros.current_joints(session.cfg)
    tool, candidates = grasp.choose_turn(session.cfg, hole, name, board,
                                         None if start is None else np.asarray(start), mirror=mirror)
    _print_turns(tool, candidates, start)
    if turn_deg:
        tool = grasp.turn_further(session.cfg, hole, name, tool, board, turn_deg)
    tool, tip_source = grasp.resolve_tip(tool, tip_from, session.path, lambda p: ros.host_path(session.cfg, p))
    print(f"held peg: {tool.shape} in the V-block fingers (grasp width {tool.grasp_width_mm:.2f} mm), "
          f"peg yaw {math.degrees(tool.peg_yaw):.2f} deg on the board, "
          f"tip {np.round(tool.tip_offset * 1e3, 2)} mm from the TCP ({tip_source})")
    target = eye_in_hand.hole_target(session, session.cfg, hole, name, tool,
                                                    joint_correction=joint_correction)
    manipulation = grasp.write_manipulation_config(
        session.cfg, tool, session.path / "targets" / f"{name}_tool.yaml")
    argv = ["--board-pose", ros.container_path(session.cfg, target),
            "--offset", float(tool.point[0]), float(tool.point[1]), height_mm / 1000.0,
            "--config", ros.container_path(session.cfg, session.cfg.path(session.cfg["robot"]["config"])),
            "--manipulation-config", ros.container_path(session.cfg, manipulation)]
    # probe_board starts its IK at the planned joints and refuses a solution
    # in another posture: MoveIt, seeded at the current joints, has reached
    # holes with joint 1 on its limit and the shoulder flipped, where neither
    # the wrist margin nor the joint-offset correction computed here holds.
    planned = _planned_joints(target, tool)
    if planned is not None:
        margin = np.minimum(planned - panda.LOWER, panda.UPPER - planned)
        for index in np.flatnonzero(margin < LIMIT_WARNING_RAD):
            print(f"warning: the planned posture has joint {index + 1} only {margin[index]:.2f} rad "
                  "from its limit; start from a pose nearer the look pose if the move stops there")
        argv += ["--ik-seed", *(float(v) for v in planned)]
    return tool, tip_source, target, argv


def cmd_probe(cfg: Config, args) -> None:
    session = Session.open(cfg, args.session)
    _, _, _, argv = _probe_target(session, _holes(session.cfg), args.hole, args.tip_from, args.height,
                                  args.turn, joint_correction=not args.no_joint_correction)
    if args.command == "check":
        argv.append("--dry-run")
    elif args.command == "tip":
        # Only reads the robot state: no controller needed, so no readiness check (robot.launch is).
        argv += ["--where", "--watch"] if args.watch else ["--where"]
        ros.ensure_launch(session.cfg)
    else:
        ros.check_robot_ready(session.cfg)
        print("Enter approves the approach, Enter during the descent stops it, "
              "Enter again retracts. Keep the e-stop at hand.")
    interactive = args.command == "probe" or (args.command == "tip" and args.watch)
    ros.rosrun(session.cfg, "panda_calibration", "probe_board", *argv, interactive=interactive)
    if args.command == "check":
        print(f"\nlooks right? `pipeline probe --hole {args.hole}` moves the arm")


def cmd_insert(cfg: Config, args) -> None:
    insert.run(Session.open(cfg, args.session), args, _probe_target)


def cmd_extract(cfg: Config, args) -> None:
    extract.cmd_extract(Session.open(cfg, args.session), args, _probe_target)


def cmd_fix_grasp(cfg: Config, args) -> None:
    """Re-seat a held peg cleanly by inserting into its 3 mm hole (no centre touches) and extracting it right back."""
    session = Session.open(cfg, args.session)
    holes = _holes(session.cfg)
    hole = f"{args.shape}_c3mm"
    if hole not in holes:
        shapes = sorted({h["shape"] for h in holes.values()})
        raise PipelineError(f"unknown shape {args.shape!r} (no {hole} in holes.yaml; shapes: {', '.join(shapes)})")
    ins_args = SimpleNamespace(hole=hole, attempts=None, height=None, tip_from=None, turn=0.0,
                               no_joint_correction=False, slide_dir=None, method=None,
                               touches=None, no_board_correction=False, no_centre=True, here=False,
                               dry_run=args.dry_run)
    ext_args = SimpleNamespace(hole=hole, no_joint_correction=False, dry_run=args.dry_run)
    if args.dry_run:
        print(f"fix-grasp {args.shape}: insert {hole} (no centre), then extract {hole} in place")
        insert.run(session, ins_args, _probe_target, restart_launch=False)
        extract.run(session, ext_args, _probe_target, restart_launch=False)
        return
    s = insert.settings(session.cfg)
    print(f"fix-grasp {args.shape}: inserting into {hole}, then re-extracting for a clean roof-seated grasp", flush=True)
    try:
        outcome = insert.run(session, ins_args, _probe_target, restart_launch=False, raise_on_fail=True)
        record = (outcome.get("summary") or {}).get("release")
        ext = extract.run(session, ext_args, _probe_target, record=record, here=record is not None,
                          restart_launch=False)
        if not ext["ok"]:
            raise PipelineError(f"fix-grasp {args.shape}: re-extract from {hole} failed ({ext['error']}); "
                                f"results in {ext['out']}")
        campaign.note_extracted(session, hole)
        print(f"\ndone: {args.shape} peg re-seated cleanly via {hole}; results in {ext['out']}")
    finally:
        insert.start_launch(session.cfg, s)


def cmd_campaign(cfg: Config, args) -> None:
    session = Session.open(cfg, args.session)
    if args.action == "start":
        campaign.cmd_start(session, args)
    elif args.action == "run":
        campaign.cmd_run(session, args, _probe_target)
    elif args.action == "peg":
        campaign.cmd_peg(session, args)
    else:
        campaign.cmd_status(session, args)


def cmd_submission(cfg: Config, args) -> None:
    session = Session.open(cfg, args.session)
    if args.action == "start":
        submission.cmd_start(session, args)
    elif args.action == "run":
        submission.cmd_run(session, args, _probe_target)
    elif args.action == "peg":
        submission.cmd_peg(session, args)
    elif args.action == "test-mnet":
        submission.cmd_test_mnet(session, args)
    else:
        submission.cmd_status(session, args)


def cmd_found(cfg: Config, args) -> None:
    insert.cmd_found(Session.open(cfg, args.session), args)


def cmd_grasp(cfg: Config, args) -> None:
    # The session's config snapshot if there is one, else the template: the
    # grasp width only needs grasps.yaml, not a board pose.
    if args.session or Session.current_link(cfg).is_symlink():
        cfg = Session.open(cfg, args.session).cfg
    name = args.shape or args.hole
    if not name:
        raise PipelineError("which peg? e.g. `pipeline grasp round` "
                            "(round, hexagon, triangle, rectangle or l_shape)")
    holes = _holes(cfg)
    shape = holes[name]["shape"] if name in holes else name  # a hole name means its peg
    close_on_peg(cfg, shape, args.force, args.epsilon)


# The hand through robot_session's libfranka `gripper` program, as insert and extract: no robot.launch needed (the
# launch the pipeline starts has load_gripper:=false, so franka_gripper's actions are not there).
CLOSE_TO_MM = 0.5      # close until contact: the target below any peg
WIDTH_MARGIN_MM = 1.0  # pegs sit deeper in the printed V than the CAD width says
EMPTY_HAND_MM = 0.5    # fingers closer than this have nothing between them


def close_on_peg(cfg: Config, shape: str, force: float = 20.0, epsilon_mm: float | None = None) -> float:
    """Close the hand on the peg of this shape; the finger width, mm. epsilon_mm None: close until the fingers clamp
    and accept anything up to the CAD width + 1 mm; else the width must be within CAD +- epsilon_mm."""
    width = grasp.grasp_width_mm(cfg, shape)
    if epsilon_mm is None:
        low, high, target = EMPTY_HAND_MM, width + WIDTH_MARGIN_MM, CLOSE_TO_MM
        print(f"closing the hand on the {shape} peg until it clamps (accepted up to {high:.2f} mm, "
              f"CAD {width:.2f} mm), force {force:g} N")
    else:
        low, high, target = width - epsilon_mm, width + epsilon_mm, width
        print(f"closing the hand on the {shape} peg: width {width:.2f} mm +-{epsilon_mm:g} mm, force {force:g} N")
    code, text = insert.hand(cfg, insert.settings(cfg), "close", f"{force:g}", f"{target / 1000.0:.6f}")
    got = insert.hand_width_mm(text)
    if code != 0 or got is None:
        raise PipelineError(f"grasp failed ({text.splitlines()[-1] if text else 'no output'}); "
                            "is the peg seated in the V-block?")
    if not low < got <= high:
        raise PipelineError(f"the fingers stopped at {got:.2f} mm, outside {low:.2f} to {high:.2f} mm; "
                            "`pipeline release` and seat the peg in the V-block")
    print(f"grasped at {got:.2f} mm; the hand keeps squeezing with {force:g} N")
    return got


def open_hand(cfg: Config, width_mm: float) -> None:
    code, text = insert.hand(cfg, insert.settings(cfg), "open", f"{width_mm / 1000.0:.6f}")
    if code != 0:
        raise PipelineError(f"opening the hand failed ({text.splitlines()[-1] if text else 'no output'})")


def cmd_release(cfg: Config, args) -> None:
    print(f"opening the hand to {args.width:g} mm")
    open_hand(cfg, args.width)


# ---------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Camera calibration, board localisation and hole probing for the Franka Panda.",
        epilog="Run on the host. Typical run: new -> calibrate -> locate -> grasp -> check -> probe "
               "-> release, or grasp -> insert (robot and camera launched by hand in the container)")
    parser.add_argument("--session", help="session to use instead of the current one")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("new", help="create a session and make it current")
    p.add_argument("name", nargs="?", help="default: <date>_eye_in_hand")
    p.add_argument("--calib-from", metavar="SESSION",
                   help="reuse that session's calibration (cameras not moved since)")
    p.set_defaults(func=cmd_new)

    p = sub.add_parser("use", help="make another session current")
    p.add_argument("name")
    p.set_defaults(func=cmd_use)

    sub.add_parser("sessions", help="list sessions (* = current)").set_defaults(func=cmd_sessions)
    sub.add_parser("status", help="show which steps of the session are done").set_defaults(func=cmd_status)
    sub.add_parser("holes", help="list hole names and coordinates").set_defaults(func=cmd_holes)

    for stage, text in (("calibrate", "calibrate the wrist camera against the robot"),
                        ("locate", "measure the board pose in the robot base frame")):
        p = sub.add_parser(stage, help=text,
                           description=f"{text}. Rerunning continues at the first unfinished step.")
        p.add_argument("--fresh", action="store_true", help=f"discard all {stage} results and start over")
        p.add_argument("--from", dest="from_step", metavar="STEP",
                       help="redo this step and everything after it (see `pipeline status`)")
        p.add_argument("--until", metavar="STEP", help="stop after this step (e.g. to inspect it)")
        p.add_argument("--here", action="store_true",
                       help="use the current arm pose instead of the look pose")
        p.add_argument("--yes", action="store_true", help="do not ask before moving the arm")
        if stage == "calibrate":
            p.add_argument("--fit-intrinsics", action="store_true",
                           help="estimate fx fy cx cy from the board views (bundle) instead of "
                                "using eye_in_hand.base_calibration's camera parameters")
            p.add_argument("--fit-joint-offsets", action="store_true",
                           help="estimate joint 2-5 offsets from the board views (model term "
                                "\"off\") instead of using eye_in_hand.base_calibration's offsets")
        p.set_defaults(func=cmd_stage)

    for command, text in (("check", "dry run: validate the target and IK, no motion"),
                          ("probe", "move the held peg's tip onto a hole (guarded descent)"),
                          ("tip", "show where the held peg's tip is relative to a hole, no motion")):
        p = sub.add_parser(command, help=text)
        p.add_argument("--hole", required=True, help="e.g. round_c3mm; `pipeline holes` lists them")
        p.add_argument("--height", type=float, default=0.0, metavar="MM",
                       help="peg tip height above the board surface, mm (default 0)")
        p.add_argument("--tip-from", metavar="FILE",
                       help="use the peg tip measured by `rosrun panda_calibration pivot_calibration` "
                            "(only for the peg shape it was measured on) instead of the CAD tip; cad: the CAD tip "
                            "(default: the session's tips/<shape>.yaml if any, else CAD)")
        p.add_argument("--turn", type=float, default=0.0, metavar="DEG",
                       help="turn the hand this much further about the peg axis than the automatic choice "
                            "(a multiple of the peg's symmetry; any angle for the round peg)")
        p.add_argument("--no-joint-correction", action="store_true",
                       help="drive to the board pose as calibrated, without the per-hole joint-offset shift "
                            "(compare with the corrected landing)")
        if command == "tip":
            p.add_argument("--watch", action="store_true",
                           help="keep printing twice a second until Ctrl-C (also while hand-guiding)")
        p.set_defaults(func=cmd_probe)

    p = sub.add_parser(
        "insert", help="put the held peg into a hole: probe approach, up to 5 tilt searches, release, lift",
        description="The probe's approach to a few mm above the hole (ROS), then up to --attempts runs of the tilt "
                    "search (pipeline/robot_session peg_search tilt-slide, libfranka, the ROS controller stopped), "
                    "each aimed by a probability grid of the hole (every attempt's log updates it); inserted: open the hand and "
                    "lift; not inserted: lift with the peg. Settings: the config's insert section. DETAILS.md.")
    p.add_argument("--hole", required=True, help="e.g. hexagon_c1mm; `pipeline holes` lists them")
    p.add_argument("--height", type=float, default=None, metavar="MM",
                   help="tip height above the vision board where the probe stops (default insert.start_height_mm)")
    p.add_argument("--attempts", type=int, default=None, help="tilt-search runs at most (default insert.attempts)")
    p.add_argument("--slide-dir", type=float, default=None, metavar="DEG",
                   help="preferred slide direction in the base frame (default insert.slide_dir_base_deg)")
    p.add_argument("--tip-from", metavar="FILE", help="the peg tip: a pivot_calibration file, or cad (default: the session's tips/<shape>.yaml if any, else CAD)")
    p.add_argument("--turn", type=float, default=0.0, metavar="DEG",
                   help="turn the hand further about the peg axis (a multiple of the peg's symmetry), as probe")
    p.add_argument("--no-joint-correction", action="store_true",
                   help="aim at the board pose as calibrated, without the per-hole joint-offset shift")
    p.add_argument("--here", action="store_true",
                   help="skip the probe's approach: the tip is already within the approach above the board")
    p.add_argument("--method", choices=insert.METHODS,
                   help="plunge (default, insert.method): one position-controlled plunge, the board touched beside "
                        "the hole, then the tilt search; spiral: the board touched (no plunge), then one upright spiral search run (insert.spiral)")
    p.add_argument("--touches", choices=["auto", "0", "1", "3"], default=None,
                   help="board touches after a plunge that did not insert (insert.board_touches): 3 the local plane; "
                        "1 this grasp's height on the board height model's slope; 0 the model only; auto 1 once the "
                        "model knows the board's slope, else 3")
    p.add_argument("--no-board-correction", action="store_true",
                   help="aim at the hole as vision has it, without the correction fitted to the holes found so far "
                        "(<session>/insert/found_holes.yaml)")
    p.add_argument("--no-centre", action="store_true",
                   help="inserted: do not touch the hole walls before the release (the seated tip is recorded)")
    p.add_argument("--corner-in", choices=insert.CORNER_IN_MODES, default=None,
                   help="tight holes (<= insert.corner_in_max_clearance_mm): start the leading corner (the "
                        "hexagon's edge) inside the hole's near rim, not on the board. auto (default, "
                        "insert.corner_in): the shapes of insert.corner_in_shapes once 2 holes of this board pose are "
                        "found; on: also rectangle, L-shape and hexagon, found holes or not; off: never")
    p.add_argument("--path-policy", metavar="FILE", default=None,
                   help="path-yaw RL policy table relative to pipeline/ (tools/export_path_policy.py; default "
                        "insert.path_policy; off: none): this hole's slide direction and corner-in start")
    p.add_argument("--no-release", action="store_true",
                   help="inserted: keep the peg held in the hole (skip centre/release/lift)")
    p.add_argument("--dry-run", action="store_true",
                   help="validate the probe target and peg_search's options; no motion, no robot connection")
    p.set_defaults(func=cmd_insert)

    p = sub.add_parser(
        "extract", help="pull a peg out of a hole with the empty hand: roof onto the peg top, grasp, compliant pull",
        description="Where the peg is: the campaign's release record of the hole (--from-run: an insert run's), else "
                    "the vision hole. The probe's approach over it (ROS), then peg_search extract (libfranka, "
                    "robot.launch stopped): a Cartesian impedance stiff in z and soft in x, y, tilt and yaw descends "
                    "until the fingers' roof touches the peg top, grasps (the fingers move the soft hand onto the "
                    "peg), pulls it straight out and lifts. Settings: the config's extract section.")
    p.add_argument("--hole", required=True, help="the hole the peg is in")
    p.add_argument("--from-run", metavar="RUN",
                   help="the insert run (sessions/<name>/insert/RUN) that released the peg there: its hand pose")
    p.add_argument("--vision", action="store_true", help="aim at the vision hole even if the campaign has a record")
    p.add_argument("--here", action="store_true",
                   help="the arm is still over the released peg (right after its insert): no ROS approach")
    p.add_argument("--no-joint-correction", action="store_true",
                   help="aim at the board pose as calibrated, without the per-hole joint-offset shift")
    p.add_argument("--dry-run", action="store_true", help="validate the target and peg_search's options; no motion")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser(
        "campaign", help="full-board insertions, unattended: every peg through its holes, extract in between",
        description="start: every peg in its campaign.start_clearance hole, the hand empty. run: each round takes "
                    "every shape through campaign.clearances (extract, insert, ...); a peg that does not go in is "
                    "parked in its campaign.park_clearance hole. Resumable: state.yaml says where every peg is. "
                    "status: where it is and the results so far. peg: tell it where a peg is after you moved it.")
    csub = p.add_subparsers(dest="action", required=True, metavar="ACTION")
    c = csub.add_parser("start", help="a new campaign (the pegs in their start holes)")
    c.add_argument("--rounds", type=int, default=None, help="full-board rounds (default campaign.rounds)")
    c.add_argument("--shapes", nargs="+", default=None, help="pegs in order (default campaign.shapes)")
    c.add_argument("--clearances", nargs="+", default=None,
                   help="clearances per round, e.g. c0p2mm c0p03mm (default campaign.clearances)")
    c.add_argument("--seed-clearances", nargs="+", default=None,
                   help="clearances whose latest found_holes entries seed every round (e.g. c3mm)")
    c.add_argument("--fresh", action="store_true", help="replace an existing campaign")
    c = csub.add_parser("run", help="run (or go on with) the campaign")
    c.add_argument("--max-inserts", type=int, default=None, metavar="N", help="stop after N inserts")
    c.add_argument("--no-board-correction", action="store_true",
                   help="every insert aims at the vision hole (insert --no-board-correction)")
    c.add_argument("--corner-in", choices=insert.CORNER_IN_MODES, default=None,
                   help="every insert's --corner-in (default insert.corner_in)")
    c.add_argument("--path-policy", metavar="FILE", default=None,
                   help="every insert's --path-policy (path-yaw RL table relative to pipeline/)")
    c.add_argument("--method", choices=insert.METHODS, default=None,
                   help="every insert's --method (default insert.method; park always uses plunge)")
    c.add_argument("--attempts", type=int, default=None,
                   help="tilt-search attempts per insert (default insert.attempts)")
    c.add_argument("--touches", choices=["auto", "0", "1", "3"], default=None,
                   help="board touches per insert (default insert.board_touches)")
    c.add_argument("--dry-run", action="store_true", help="list the inserts left; no motion")
    csub.add_parser("status", help="where the pegs are, and the results so far")
    c = csub.add_parser("peg", help="tell the campaign where a peg is (after moving it by hand, or a stop)")
    c.add_argument("shape")
    c.add_argument("--at", required=True, metavar="HOLE", help="its hole, or hand, or unknown")
    c.add_argument("--from-run", metavar="RUN", help="the insert run that released it there (its hand pose)")
    c.add_argument("--step", nargs=3, metavar=("ROUND", "SHAPE", "CLEARANCE"),
                   help="also go on from this insert (e.g. 3 hexagon c1mm)")
    p.set_defaults(func=cmd_campaign)

    p = sub.add_parser(
        "submission", help="ManipulationNet Peg-in-Hole Full Autonomy submission mode (20 holes, feeder -> R1..R4)",
        description="Runs one 20-hole ManipulationNet submission (c3mm -> c1mm -> c0p2mm -> c0p03mm across "
                    "round -> hexagon -> triangle -> rectangle -> l_shape), starting from per-peg feeder "
                    "positions, merging FCI connections, using faster free-air speeds, and calling mnet-client "
                    "finished/skipped services after every subtask.")
    ssub = p.add_subparsers(dest="action", required=True, metavar="ACTION")
    sc = ssub.add_parser("start", help="initialize a new ManipulationNet submission (pegs in feeder sockets)")
    sc.add_argument("--fresh", action="store_true", help="replace an existing submission")
    sc = ssub.add_parser("run", help="run (or resume) the 20-hole submission")
    sc.add_argument("--max-inserts", type=int, default=None, metavar="N", help="stop after N subtasks")
    sc.add_argument("--no-board-correction", action="store_true",
                    help="aim every insert at the vision hole")
    sc.add_argument("--corner-in", choices=insert.CORNER_IN_MODES, default=None,
                    help="override insert.corner_in")
    sc.add_argument("--no-mnet", action="store_true",
                    help="skip mnet-client ROS service calls (offline/local rehearsal)")
    sc.add_argument("--allow-placeholders", action="store_true",
                    help="allow running even while submission.feeder has placeholder=true entries")
    sc.add_argument("--dry-run", action="store_true", help="list remaining subtasks; no motion")
    ssub.add_parser("status", help="show submission progress, score, and peg locations")
    sc = ssub.add_parser("peg", help="update a peg's location (feeder, hole name, hand, or unknown)")
    sc.add_argument("shape")
    sc.add_argument("--at", required=True, metavar="LOC", help="feeder, hole name, hand, or unknown")
    sc = ssub.add_parser("test-mnet", help="test calling the configured mnet-client ROS service")
    sc.add_argument("--status", choices=("finished", "skipped"), default="finished",
                    help="which mnet-client service to test (default finished)")
    p.set_defaults(func=cmd_submission)

    p = sub.add_parser("found", help="the holes insert found, and the board correction they give",
                       description="Lists <session>/insert/found_holes.yaml and the board correction fitted to the "
                                   "holes of the current board pose (what `pipeline insert` applies).")
    p.add_argument("--import-runs", action="store_true",
                   help="add the inserted runs of insert/ not in the record yet (their seated tip; runs after the "
                        "board pose was last written only)")
    p.set_defaults(func=cmd_found)

    p = sub.add_parser("grasp", help="close the hand on a peg (width from config/grasps.yaml)")
    p.add_argument("shape", nargs="?", metavar="SHAPE",
                   help="peg shape: round, hexagon, triangle, rectangle or l_shape")
    p.add_argument("--hole", metavar="NAME",
                   help="instead of SHAPE: a shape, or a hole name (round_c1mm) meaning its peg")
    p.add_argument("--force", type=float, default=20.0, metavar="N",
                   help="grip force, N (default 20; the Franka Hand allows 70 continuously)")
    p.add_argument("--epsilon", type=float, default=None, metavar="MM",
                   help="instead of closing until contact, require the CAD width +- MM (the old check)")
    p.set_defaults(func=cmd_grasp)

    p = sub.add_parser("release", help="open the hand and let go of the peg (it drops if not held)")
    p.add_argument("--width", type=float, default=30.0, metavar="MM",
                   help="open the fingers to this width, mm (default 30, wider than every grasp; max 80)")
    p.set_defaults(func=cmd_release)

    p = sub.add_parser("fix-grasp",
                       help="re-seat a held peg cleanly: insert into its 3 mm hole (no centre) and extract it back")
    p.add_argument("shape", metavar="SHAPE",
                   help="peg shape: round, hexagon, triangle, rectangle, or l_shape")
    p.add_argument("--dry-run", action="store_true", help="check the options without connecting or moving")
    p.set_defaults(func=cmd_fix_grasp)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(Config.template(), args)
    except PipelineError as error:
        print(f"\nerror: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted; rerun the same command to continue", file=sys.stderr)
        return 130
    return 0
