"""`pipeline submission`: ManipulationNet Peg-in-Hole Full Autonomy submission mode.

Leaves `pipeline campaign` completely untouched. Runs a single 20-hole pass in the exact
ManipulationNet sequence:
  Round 1 (c3mm):    round -> hexagon -> triangle -> rectangle -> l_shape
  Round 2 (c1mm):    round -> hexagon -> triangle -> rectangle -> l_shape
  Round 3 (c0p2mm):  round -> hexagon -> triangle -> rectangle -> l_shape
  Round 4 (c0p03mm): round -> hexagon -> triangle -> rectangle -> l_shape

Key differences from `campaign`:
- Round 1 picks each peg from its configured per-peg starting socket (`submission.feeder.<shape>`).
- Rounds 2-4 extract directly from the previous round's hole (no human reset required).
- After every subtask, autonomously calls `/mnet_client/current_task_finished` or
  `/mnet_client/current_task_skipped` (`std_srvs/Trigger`).
- On extract or insert failure, parks safely back in the feeder (if held), reports `skipped` to
  `mnet-client`, and continues to the remaining subtasks rather than aborting the submission.
- Enables speed-focused `submission.insert_overrides` (`merge_fci: true`, faster free-air moves)
  without modifying `campaign` defaults.
- Keeps `found_holes.yaml` across all 4 rounds of the submission so tight holes benefit from loose
  holes found earlier in the same run; no mid-run gripper rehoming.
"""

from __future__ import annotations

import contextlib
import csv
import datetime
import json
import math
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from board_pipeline import campaign, extract, holefit, insert, ros, timeline
from board_pipeline.config import Config, PipelineError, load_yaml
from board_pipeline.session import BOARD_POSE

RESULT_FIELDS = [
    "time", "round", "shape", "hole", "role", "ok", "mnet_status",
    "method_succeeded", "attempts", "retries", "duration_s", "run", "note", "tries", "unix_time",
]


def settings(session_cfg: Config) -> dict:
    tmpl = Config.template().data.get("submission") or {}
    data = session_cfg.data.get("submission")
    if not data:
        return dict(tmpl)
    merged = {**tmpl, **data}
    for sub in ("insert_overrides", "mnet", "feeder"):
        if isinstance(tmpl.get(sub), dict) and isinstance(data.get(sub), dict):
            merged[sub] = {**tmpl[sub], **data[sub]}
    return merged


def _dir(session) -> Path:
    return session.path / "submission"


def load_state(session) -> dict | None:
    path = _dir(session) / "state.yaml"
    return load_yaml(path) if path.exists() else None


def save_state(session, state: dict) -> None:
    path = _dir(session) / "state.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(state, sort_keys=False))
    tmp.replace(path)


def feeder_hole_name(shape: str) -> str:
    return f"feeder_{shape}"


def holes_with_feeder(session_cfg: Config, sub_cfg: dict | None = None, session=None) -> dict:
    """Board holes from holes.yaml plus virtual `feeder_<shape>` entries from submission.feeder.
    Feeder entries with `frame: base` are converted into the session's current board frame automatically."""
    holes = dict(load_yaml(session_cfg.path(session_cfg["holes"]))["holes"])
    sub = sub_cfg if sub_cfg is not None else settings(session_cfg)
    feeder = sub.get("feeder") or {}
    board_inv = None
    if session is not None:
        bp = Path(session.path) / BOARD_POSE
        if bp.exists():
            board_inv = np.linalg.inv(np.asarray(json.loads(bp.read_text())["T_base_board"], float))
    for shape, entry in feeder.items():
        if not isinstance(entry, dict):
            continue
        x_m, y_m = float(entry["x_m"]), float(entry["y_m"])
        z_m = float(entry.get("z_m", 0.025))
        yaw_deg = float(entry.get("yaw_deg", 0.0))
        if str(entry.get("frame", "board")).lower() == "base" and board_inv is not None:
            rad = math.radians(yaw_deg)
            T_base = np.eye(4)
            T_base[0, 0], T_base[0, 1] = math.cos(rad), -math.sin(rad)
            T_base[1, 0], T_base[1, 1] = math.sin(rad), math.cos(rad)
            T_base[:3, 3] = [x_m, y_m, z_m]
            T_board = board_inv @ T_base
            x_m, y_m, z_m = float(T_board[0, 3]), float(T_board[1, 3]), float(T_board[2, 3])
            yaw_deg = math.degrees(math.atan2(T_board[1, 0], T_board[0, 0]))
        holes[feeder_hole_name(shape)] = {
            "shape": shape,
            "clearance_mm": float(entry.get("clearance_mm", 1.0)),
            "x_m": x_m,
            "y_m": y_m,
            "z_m": z_m,
            "yaw_deg": yaw_deg,
            "feeder": True,
            "placeholder": bool(entry.get("placeholder", False)),
        }
    return holes


def placeholder_shapes(sub_cfg: dict, shapes: list[str]) -> list[str]:
    feeder = sub_cfg.get("feeder") or {}
    return [sh for sh in shapes if (feeder.get(sh) or {}).get("placeholder", False)]


def log_result(session, row: dict) -> None:
    """One row of results.csv; unix_time (when the row was written) is filled in. A results.csv started before a
    column existed keeps its own header (the new column is left out of its rows)."""
    path = _dir(session) / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {**row, "unix_time": row.get("unix_time") or f"{timeline.now():.3f}"}
    timeline.event("result", **{k: row.get(k, "") for k in RESULT_FIELDS if k != "unix_time"})
    new = not path.exists() or path.stat().st_size == 0
    fields = RESULT_FIELDS
    if not new:
        with path.open(newline="") as f:
            fields = next(csv.reader(f), None) or RESULT_FIELDS
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


def mnet_trigger(session_cfg: Config, status: str, sub_cfg: dict | None = None,
                 disabled: bool = False) -> tuple[bool, str]:
    """_mnet_trigger, with the call's start and result on the open timeline (mnet-client's own recording marks the
    same moment, so these sync the replay with ManipulationNet's video)."""
    timeline.event("mnet_trigger_start", status=status, disabled=disabled)
    ok, detail = _mnet_trigger(session_cfg, status, sub_cfg, disabled)
    timeline.event("mnet_trigger_end", status=status, ok=ok, detail=detail)
    return ok, detail


def _mnet_trigger(session_cfg: Config, status: str, sub_cfg: dict | None = None,
                  disabled: bool = False) -> tuple[bool, str]:
    """Call ManipulationNet's finished/skipped Trigger ROS service.

    status: "finished" or "skipped".
    Supports mnet.mode in ("ros2", "ros1", "disabled") and optional mnet.ssh_host when
    mnet-client runs on a second PC.
    """
    if status not in ("finished", "skipped"):
        raise ValueError(f"invalid mnet status: {status!r}")
    sub = sub_cfg if sub_cfg is not None else settings(session_cfg)
    mnet = sub.get("mnet") or {}
    mode = "disabled" if disabled else str(mnet.get("mode", "ros2")).lower()
    service = str(mnet.get(f"{status}_service", f"/mnet_client/current_task_{status}"))
    timeout = float(mnet.get("timeout_s", 15.0))
    if mode == "disabled":
        print(f"mnet ({status}): disabled — skipped call to {service}", flush=True)
        return True, "disabled"
    ssh_host = mnet.get("ssh_host")
    docker_container = mnet.get("docker_container")
    if mode == "ros2":
        domain = mnet.get("ros_domain_id")
        env_prefix = f"ROS_DOMAIN_ID={int(domain)} " if domain is not None else ""
        ros2_setup = str(mnet.get("ros2_setup") or "/opt/ros/humble/setup.bash")
        call_cmd = f"{env_prefix}ros2 service call {shlex.quote(service)} std_srvs/srv/Trigger '{{}}'"
        if docker_container:
            inner = f"source {shlex.quote(ros2_setup)} && {call_cmd}"
            remote_cmd = f"docker exec {shlex.quote(str(docker_container))} bash -c {shlex.quote(inner)}"
        else:
            remote_cmd = call_cmd
        if ssh_host:
            cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", str(ssh_host), remote_cmd]
        else:
            cmd = ["bash", "-lc", remote_cmd]
        where = (f" on {ssh_host}" if ssh_host else "") + (f" ({docker_container})" if docker_container else "")
        print(f"mnet ({status}): calling {service} via ros2{where}", flush=True)
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"warning: mnet {status} call to {service} timed out after {timeout:g} s", flush=True)
            return False, "timeout"
        if res.returncode == 0:
            return True, "ok"
        err = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
        print(f"warning: mnet {status} call failed: {err}", flush=True)
        return False, err
    if mode == "ros1":
        if ssh_host:
            remote_cmd = f"rosservice call {shlex.quote(service)} '{{}}'"
            cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", str(ssh_host), remote_cmd]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return False, "timeout"
            return (res.returncode == 0), ("ok" if res.returncode == 0 else (res.stderr or res.stdout).strip())
        # Local ROS 1 inside the configured Docker container
        try:
            res = ros.container_exec(session_cfg, f"rosservice call {shlex.quote(service)} '{{}}'", capture=True)
            return True, (res.stdout or "ok").strip()
        except Exception as exc:
            print(f"warning: mnet {status} ros1 call failed: {exc}", flush=True)
            return False, str(exc)
    raise PipelineError(f"unknown submission.mnet.mode {mode!r}; expected ros2, ros1, or disabled")


def new_state(holes: dict, sub: dict) -> dict:
    shapes = list(sub["shapes"])
    clearances = list(sub["clearances"])
    for shape in shapes:
        if feeder_hole_name(shape) not in holes:
            raise PipelineError(f"submission.feeder is missing starting position for shape {shape!r}")
        for clearance in clearances:
            if f"{shape}_{clearance}" not in holes:
                raise PipelineError(f"no hole {shape}_{clearance} in holes.yaml")
    return {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "shapes": shapes,
        "clearances": clearances,
        "round_index": 0,   # 0..len(clearances)-1
        "shape_index": 0,   # 0..len(shapes)-1
        "done": False,
        "over": None,
        "pending": None,
        "blocked": {},
        "score": 0,
        "started_at": None,
        "pegs": {shape: {"at": feeder_hole_name(shape), "record": None} for shape in shapes},
    }


def _plan(state: dict) -> list[tuple[int, str, str]]:
    """Remaining (round_num 1..4, shape, hole) subtasks in exact ManipulationNet order."""
    if state.get("done"):
        return []
    out = []
    r, i = state["round_index"], state["shape_index"]
    while r < len(state["clearances"]):
        shape = state["shapes"][i]
        out.append((r + 1, shape, f"{shape}_{state['clearances'][r]}"))
        i += 1
        if i == len(state["shapes"]):
            i, r = 0, r + 1
    return out


def _advance(state: dict) -> None:
    state["shape_index"] += 1
    if state["shape_index"] >= len(state["shapes"]):
        state["shape_index"] = 0
        state["round_index"] += 1
        if state["round_index"] >= len(state["clearances"]):
            state["done"] = True


def describe(state: dict) -> str:
    pegs = ", ".join(f"{s} {p['at']}" for s, p in state["pegs"].items())
    if state.get("done"):
        return f"DONE (score {state.get('score', 0)}/{len(state['shapes']) * len(state['clearances'])}); pegs: {pegs}"
    clearance = state["clearances"][state["round_index"]]
    return (f"round {state['round_index'] + 1}/{len(state['clearances'])} ({clearance}), "
            f"shape {state['shape_index'] + 1}/{len(state['shapes'])} ({state['shapes'][state['shape_index']]}), "
            f"score {state.get('score', 0)}/{len(state['shapes']) * len(state['clearances'])}; pegs: {pegs}")


def _insert_args(args, hole: str, park: bool = False, no_board_correction_holes=(),
                 attempts: int | None = None, no_centre: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        hole=hole, attempts=attempts, height=None, tip_from=None, turn=0.0,
        no_joint_correction=False, slide_dir=None, method=None,
        touches=None,
        no_board_correction=bool(getattr(args, "no_board_correction", False)
                                 or hole in (no_board_correction_holes or ())),
        no_centre=park or no_centre, no_record=park, here=False, dry_run=False,
        corner_in=getattr(args, "corner_in", None),
    )


def _extract_args(hole: str) -> SimpleNamespace:
    return SimpleNamespace(hole=hole, no_joint_correction=False, dry_run=False)


def _insert_overrides(sub: dict) -> dict:
    return dict(sub.get("insert_overrides") or {})


def _do_extract(session, sub: dict, holes: dict, probe_target, state: dict, shape: str) -> dict:
    cfg = session.cfg
    ov = _insert_overrides(sub)
    s = {**insert.settings(cfg), **ov}
    peg = state["pegs"][shape]
    hole, record = peg["at"], peg.get("record")
    if record is not None and (
        hole == feeder_hole_name(shape)
        or any(hole.endswith("_" + c) for c in (sub.get("extract_vision_clearances") or ()))
    ):
        record = None
    here = record is not None and state.get("over") == hole and not insert.launch_running(cfg, s)
    libfranka_travel = s.get("travel", "libfranka") == "libfranka"
    if not here and not libfranka_travel:
        insert.start_launch(cfg, s)
    state["pending"] = {"action": "extract", "shape": shape, "hole": hole}
    save_state(session, state)
    started = time.monotonic()
    # Exclude empty feeder sockets from neighbour-clearance checks so already-picked pegs don't cap open_width.
    occupied_feeders = {peg["at"] for peg in state["pegs"].values() if str(peg["at"]).startswith("feeder_")}
    active_holes = {k: v for k, v in holes.items() if not v.get("feeder") or k == hole or k in occupied_feeders}
    # Feeder pegs sit free on the tabletop (no 22 mm bore walls to hold them laterally during pull), so use stiff
    # XY pull stiffness + faster pull speed + full taught open width (no circumcircle cap on taught collision-free poses).
    ext_ov = None
    if hole == feeder_hole_name(shape):
        base_opts = list(extract.settings(cfg).get("options") or [])
        ext_ov = {
            "pull_stiffness": [1200, 1200, 4000, 150, 150, 20],
            "pull_speed_mm_s": 20.0,
            "neighbor_clearance_mm": 0.0,
            "options": [*base_opts, "--extract-max-xy", "0.015"],
        }
    timeline.event("extract_start", shape=shape, hole=hole, here=here)
    outcome = extract.run(
        session, _extract_args(hole), probe_target, record=record, here=here,
        restart_launch=not libfranka_travel, holes_override=active_holes,
        settings_override=ov, extract_override=ext_ov,
    )
    timeline.event("extract_end", shape=shape, hole=hole, ok=bool(outcome["ok"]), peg=outcome.get("peg"),
                   run_dir=outcome.get("out"), error=outcome.get("error"))
    state["over"] = None
    if outcome["ok"] or outcome["peg"] == "hand":
        state["pegs"][shape] = {"at": "hand", "record": None}
    elif outcome["peg"] != "hole":
        state["pegs"][shape] = {"at": "unknown", "record": None}
    state["pending"] = None
    save_state(session, state)
    log_result(session, {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "round": state["round_index"] + 1, "shape": shape, "hole": hole, "role": "extract",
        "ok": int(bool(outcome["ok"])), "mnet_status": "",
        "duration_s": f"{time.monotonic() - started:.1f}",
        "run": outcome["out"].name if outcome.get("out") else "",
        "note": outcome.get("error") or "",
    })
    return outcome


def _do_insert(session, args, sub: dict, holes: dict, probe_target, state: dict,
               shape: str, hole: str, role: str, attempts: int | None = None,
               multi_line_attempts: int | None = None) -> dict:
    """One insert run. role: insert (the subtask's hole), park (back in the feeder socket), regrasp (a loose hole
    of the same shape, extracted right after to re-seat the peg in the fingers; no centring). attempts: the tilt
    search attempts (None: insert.attempts / corner_in_attempts); multi_line_attempts: the cap on attempts that are
    given several lines (insert.multi_line_attempts). A regrasp hole was found earlier in the submission, so the board
    correction (with the same-hole elbow correction) is always used there, no_board_correction_holes or not."""
    cfg = session.cfg
    ov = _insert_overrides(sub)
    if multi_line_attempts is not None:
        ov = {**ov, "multi_line_attempts": int(multi_line_attempts)}
    s = {**insert.settings(cfg), **ov}
    if s.get("travel", "libfranka") != "libfranka":
        insert.start_launch(cfg, s)
    state["pending"] = {"action": role, "shape": shape, "hole": hole}
    save_state(session, state)
    started = time.monotonic()
    skip_corr = () if role == "regrasp" else (sub.get("no_board_correction_holes") or ())
    timeline.event("insert_start", shape=shape, hole=hole, role=role, attempts=attempts)
    outcome = insert.run(
        session, _insert_args(args, hole, park=(role == "park"), no_board_correction_holes=skip_corr,
                              attempts=attempts, no_centre=(role == "regrasp")),
        probe_target, restart_launch=False, raise_on_fail=False,
        holes_override=holes, settings_override=ov,
    )
    timeline.event("insert_end", shape=shape, hole=hole, role=role, inserted=bool(outcome["inserted"]),
                   stopped=outcome["stopped"] or "", run_dir=outcome.get("out"))
    summary = outcome["summary"]
    stopped = outcome["stopped"] or ""
    if outcome["inserted"] and not stopped:
        state["pegs"][shape] = {"at": hole, "record": summary.get("release")}
        state["over"] = hole if summary.get("release") else None
    elif not outcome["inserted"] and "lift" not in stopped and "reset" not in stopped:
        state["pegs"][shape] = {"at": "hand", "record": None}
        state["over"] = None
    else:
        state["pegs"][shape] = {"at": "unknown", "record": None}
        state["over"] = None
    state["pending"] = None
    save_state(session, state)
    return {
        **outcome,
        "duration_s": time.monotonic() - started,
        "run_name": outcome["out"].name,
        "stopped": stopped,
    }


def retry_settings(sub: dict) -> dict:
    """submission.retry with defaults: first_attempts tilt search attempts at the subtask's hole; if the peg is still
    in the hand after them (and regrasp), insert it into the same shape's first free hole of regrasp_clearances (not
    the subtask's own hole), extract it (the fingers close on it again, centred), and give the subtask's hole
    second_attempts more. second_attempts 0 or regrasp false: no second try. The attempt counts are for single-line
    attempts; an attempt given several lines (the grid's lines + room for jam searches: every grid attempt today)
    counts as all of them, so each try (and the regrasp insert) is capped at multi_line_attempts of those (1: one
    attempt, regrasp, one attempt; null: no cap)."""
    r = dict(sub.get("retry") or {})
    return {
        "first_attempts": r.get("first_attempts", 3),
        "regrasp": bool(r.get("regrasp", True)),
        "regrasp_clearances": list(r.get("regrasp_clearances") or ["c3mm", "c1mm"]),
        "second_attempts": int(r.get("second_attempts", 2)),
        "multi_line_attempts": None if r.get("multi_line_attempts", 1) is None else int(r.get("multi_line_attempts", 1)),
    }


def regrasp_hole(retry: dict, shape: str, hole: str, holes: dict, state: dict) -> str | None:
    """The hole the peg is re-seated in: the first of regrasp_clearances that exists, is not the subtask's hole and
    holds no peg; None: none free."""
    occupied = {peg["at"] for peg in state["pegs"].values()}
    for clearance in retry["regrasp_clearances"]:
        name = f"{shape}_{clearance}"
        if name != hole and name in holes and name not in occupied:
            return name
    return None


def _regrasp_and_retry(session, args, sub: dict, holes: dict, probe_target, state: dict, shape: str, hole: str,
                       retry: dict, r_idx: int) -> dict | None:
    """After a missed first try with the peg in the hand: re-seat it through a loose hole, then retry the subtask's
    hole. Returns the retry's _do_insert outcome; None when no retry ran (no free hole, the regrasp insert missed:
    the peg is still in the hand, or the extract failed: state's blocked says why and the peg stays in that hole)."""
    rg_hole = regrasp_hole(retry, shape, hole, holes, state)
    if rg_hole is None:
        print(f"submission: no free {shape} hole of {retry['regrasp_clearances']} to regrasp in", flush=True)
        return None
    print(f"\nsubmission: {hole} not inserted on the first try; regrasping: insert into {rg_hole}, extract, then "
          f"try {hole} again", flush=True)
    timeline.event("regrasp_start", shape=shape, hole=hole, regrasp_hole=rg_hole)
    rg = _do_insert(session, args, sub, holes, probe_target, state, shape, rg_hole, "regrasp",
                    multi_line_attempts=retry["multi_line_attempts"])
    log_result(session, {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "round": r_idx + 1, "shape": shape, "hole": rg_hole, "role": "regrasp",
        "ok": int(state["pegs"][shape]["at"] == rg_hole), "mnet_status": "",
        "method_succeeded": campaign._method_succeeded(rg["summary"], bool(rg["inserted"])),
        "attempts": campaign._attempts(rg["summary"]), "retries": campaign._retries(rg["summary"]),
        "tries": campaign.tries(rg["summary"]),
        "duration_s": f"{rg['duration_s']:.1f}", "run": rg["run_name"], "note": rg["stopped"],
    })
    at = state["pegs"][shape]["at"]
    if at == "unknown":
        raise PipelineError(f"regrasp insert into {rg_hole}: {rg['stopped']}; where the {shape} peg is is unknown")
    if at != rg_hole:
        print(f"submission: regrasp insert into {rg_hole} missed; the peg is still in the hand", flush=True)
        timeline.event("regrasp_end", shape=shape, hole=hole, regrasp_hole=rg_hole, ok=False, why="insert missed")
        return None
    ext = _do_extract(session, sub, holes, probe_target, state, shape)
    if not ext["ok"]:
        if ext["peg"] != "hole":
            raise PipelineError(f"regrasp extract of {shape} from {rg_hole} failed ({ext['error']}); "
                                f"peg is {ext['peg']}")
        state["blocked"][shape] = f"regrasp extract failed from {rg_hole}: {ext['error']}"
        save_state(session, state)
        timeline.event("regrasp_end", shape=shape, hole=hole, regrasp_hole=rg_hole, ok=False, why="extract failed")
        return None
    timeline.event("regrasp_end", shape=shape, hole=hole, regrasp_hole=rg_hole, ok=True)
    print(f"\nsubmission: regrasped; {hole} again", flush=True)
    return _do_insert(session, args, sub, holes, probe_target, state, shape, hole, "insert",
                      attempts=retry["second_attempts"], multi_line_attempts=retry["multi_line_attempts"])


def cmd_start(session, args) -> None:
    if load_state(session) and not args.fresh:
        raise PipelineError("this session already has a submission (`pipeline submission status`); "
                            "--fresh starts over (existing results.csv / found_holes.yaml are archived)")
    sub = settings(session.cfg)
    holes = holes_with_feeder(session.cfg, sub, session=session)
    state = new_state(holes, sub)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    if args.fresh:
        campaign._archive_file(_dir(session) / "results.csv", _dir(session), f"results_{stamp}", ".csv")
    # Reset found_holes.yaml cleanly for this submission (kept across all 4 rounds of the submission)
    src = holefit.found_path(session.path)
    if src.exists():
        _dir(session).mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, _dir(session) / campaign.EXTRACT_FOUND_FILE)
        campaign._archive_file(src, _dir(session), f"found_holes_before_start_{stamp}", ".yaml")
    save_state(session, state)
    phs = placeholder_shapes(sub, state["shapes"])
    print(f"submission ready: {len(state['clearances'])} rounds x {len(state['shapes'])} shapes = "
          f"{len(state['clearances']) * len(state['shapes'])} subtasks")
    print(f"  sequence: {' -> '.join(state['clearances'])} x ({' -> '.join(state['shapes'])})")
    print(f"  mnet mode: {(sub.get('mnet') or {}).get('mode', 'ros2')}"
          + (f" (ssh {(sub.get('mnet') or {}).get('ssh_host')})" if (sub.get("mnet") or {}).get("ssh_host") else ""))
    print(f"  speed overrides: {sub.get('insert_overrides') or {}}")
    if phs:
        print(f"\nWARNING: submission.feeder still has placeholder=true for: {', '.join(phs)}")
        print("  Update submission.feeder.<shape> (x_m, y_m, z_m, yaw_deg) and set placeholder: false before running.")
    print("\nPre-flight checklist:")
    print("  1. Home the gripper before launching mnet-client (`gripper home`)")
    print("  2. Place all 5 pegs in their feeder sockets")
    print("  3. Start mnet-client, write one-time code in camera view, complete validator demo")
    print("  4. Run `pipeline submission run`")


def cmd_run(session, args, probe_target) -> None:
    state = load_state(session)
    if state is None:
        raise PipelineError("no submission in this session: `pipeline submission start` first")
    if state.get("done"):
        print(f"submission already finished: {describe(state)}")
        return
    if state.get("pending"):
        p = state["pending"]
        raise PipelineError(f"last run stopped during {p['action']} of {p['shape']} ({p['hole']}): "
                            f"tell submission with `pipeline submission peg {p['shape']} --at LOC`, then rerun")
    unknown = [sh for sh, peg in state["pegs"].items() if peg["at"] == "unknown"]
    if unknown:
        raise PipelineError(f"peg location unknown for {', '.join(unknown)}: "
                            "use `pipeline submission peg SHAPE --at LOC`")
    sub = settings(session.cfg)
    holes = holes_with_feeder(session.cfg, sub, session=session)
    plan = _plan(state)
    phs = placeholder_shapes(sub, state["shapes"])
    if args.dry_run:
        print(describe(state))
        if phs:
            print(f"WARNING: placeholder feeder positions for: {', '.join(phs)}")
        for r, shape, hole in plan[: args.max_inserts or 25]:
            print(f"  round {r}: {hole} (peg starts at {state['pegs'][shape]['at']})")
        print(f"... {len(plan)} subtasks left")
        return
    if phs and not getattr(args, "allow_placeholders", False):
        raise PipelineError(f"submission.feeder still has placeholder=true for: {', '.join(phs)}. "
                            "Update their coordinates in config.yaml (or pass --allow-placeholders for a test).")

    if not state.get("started_at"):
        state["started_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        save_state(session, state)

    no_mnet = bool(getattr(args, "no_mnet", False))
    ov = _insert_overrides(sub)
    s = {**insert.settings(session.cfg), **ov}
    keep_stopped = (
        insert.launch_kept_stopped(session.cfg, s)
        if s.get("travel", "libfranka") == "libfranka"
        else contextlib.nullcontext()
    )
    run_t0 = time.monotonic()
    with timeline.opened(_dir(session) / "timeline.jsonl", command="submission run", score=state.get("score", 0),
                         round=state["round_index"] + 1, shape_index=state["shape_index"]):
        _run_loop(session, args, probe_target, state, sub, holes, no_mnet, keep_stopped, run_t0)


def _run_loop(session, args, probe_target, state, sub, holes, no_mnet, keep_stopped, run_t0) -> None:
    done = 0
    try:
        with keep_stopped:
            while not state.get("done"):
                if args.max_inserts and done >= args.max_inserts:
                    print(f"\nsubmission: stopping after {done} subtask(s) (--max-inserts)")
                    return
                r_idx = state["round_index"]
                shape = state["shapes"][state["shape_index"]]
                hole = f"{shape}_{state['clearances'][r_idx]}"
                print(f"\n======== submission R{r_idx + 1}/4: {hole} (from {state['pegs'][shape]['at']}) ========",
                      flush=True)
                timeline.event("subtask_start", round=r_idx + 1, shape=shape, hole=hole,
                               peg_at=state["pegs"][shape]["at"])

                if shape in state["blocked"]:
                    reason = state["blocked"][shape]
                    print(f"submission: {hole} skipped (shape blocked: {reason})", flush=True)
                    _, mstat = mnet_trigger(session.cfg, "skipped", sub, disabled=no_mnet)
                    log_result(session, {
                        "time": datetime.datetime.now().isoformat(timespec="seconds"),
                        "round": r_idx + 1, "shape": shape, "hole": hole, "role": "insert",
                        "ok": 0, "mnet_status": f"skipped:{mstat}", "note": reason,
                    })
                    _advance(state)
                    save_state(session, state)
                    done += 1
                    continue

                holding = [sh for sh, peg in state["pegs"].items() if peg["at"] == "hand"]
                if holding and holding != [shape]:
                    raise PipelineError(f"hand holds {holding[0]} peg, next subtask is {hole}")

                if state["pegs"][shape]["at"] != "hand":
                    ext = _do_extract(session, sub, holes, probe_target, state, shape)
                    if not ext["ok"]:
                        if ext["peg"] != "hole":
                            raise PipelineError(f"extracting {shape} failed ({ext['error']}); peg is {ext['peg']}")
                        state["blocked"][shape] = f"extract failed from {state['pegs'][shape]['at']}: {ext['error']}"
                        print(f"submission: extract failed for {shape}; reporting skipped and continuing", flush=True)
                        _, mstat = mnet_trigger(session.cfg, "skipped", sub, disabled=no_mnet)
                        log_result(session, {
                            "time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "round": r_idx + 1, "shape": shape, "hole": hole, "role": "insert",
                            "ok": 0, "mnet_status": f"skipped:{mstat}", "note": state["blocked"][shape],
                        })
                        _advance(state)
                        save_state(session, state)
                        done += 1
                        continue

                retry = retry_settings(sub)
                out = _do_insert(session, args, sub, holes, probe_target, state, shape, hole, "insert",
                                 attempts=retry["first_attempts"],
                                 multi_line_attempts=retry["multi_line_attempts"] if retry["regrasp"] else None)
                if state["pegs"][shape]["at"] == "unknown":
                    raise PipelineError(f"{hole}: {out['stopped']}; where the {shape} peg is is unknown")
                missed = not (out["inserted"] and not out["stopped"])
                if missed and state["pegs"][shape]["at"] == "hand" and retry["regrasp"] \
                        and retry["second_attempts"] > 0:
                    first = out
                    log_result(session, {
                        "time": datetime.datetime.now().isoformat(timespec="seconds"),
                        "round": r_idx + 1, "shape": shape, "hole": hole, "role": "first_try",
                        "ok": 0, "mnet_status": "",
                        "method_succeeded": campaign._method_succeeded(first["summary"], False),
                        "attempts": campaign._attempts(first["summary"]),
                        "retries": campaign._retries(first["summary"]),
                        "tries": campaign.tries(first["summary"]),
                        "duration_s": f"{first['duration_s']:.1f}", "run": first["run_name"],
                        "note": first["stopped"],
                    })
                    second = _regrasp_and_retry(session, args, sub, holes, probe_target, state, shape, hole,
                                                retry, r_idx)
                    if second is None and shape in state["blocked"]:
                        # the regrasp extract failed: the peg stays in the regrasp hole, the shape is blocked
                        _, mstat = mnet_trigger(session.cfg, "skipped", sub, disabled=no_mnet)
                        log_result(session, {
                            "time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "round": r_idx + 1, "shape": shape, "hole": hole, "role": "insert",
                            "ok": 0, "mnet_status": f"skipped:{mstat}", "note": state["blocked"][shape],
                        })
                        _advance(state)
                        save_state(session, state)
                        done += 1
                        continue
                    if second is not None:
                        out = second
                summary = out["summary"]
                at = state["pegs"][shape]["at"]
                if at == "unknown":
                    raise PipelineError(f"{hole}: {out['stopped']}; where the {shape} peg is is unknown")

                if out["inserted"] and not out["stopped"]:
                    state["score"] = int(state.get("score", 0)) + 1
                    _, mstat = mnet_trigger(session.cfg, "finished", sub, disabled=no_mnet)
                    mnet_col = f"finished:{mstat}"
                else:
                    # Failed insert: park safely back in its feeder socket so the hand is free for next shape
                    if at == "hand":
                        park_hole = feeder_hole_name(shape)
                        print(f"\nsubmission: {hole} not inserted; parking {shape} in {park_hole}", flush=True)
                        p_out = _do_insert(session, args, sub, holes, probe_target, state, shape, park_hole, "park")
                        log_result(session, {
                            "time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "round": r_idx + 1, "shape": shape, "hole": park_hole, "role": "park",
                            "ok": int(bool(p_out["inserted"])), "mnet_status": "",
                            "duration_s": f"{p_out['duration_s']:.1f}", "run": p_out["run_name"],
                            "note": p_out["stopped"],
                        })
                        if state["pegs"][shape]["at"] != park_hole:
                            raise PipelineError(f"parking {shape} in {park_hole} failed; peg is {state['pegs'][shape]['at']}")
                    _, mstat = mnet_trigger(session.cfg, "skipped", sub, disabled=no_mnet)
                    mnet_col = f"skipped:{mstat}"

                log_result(session, {
                    "time": datetime.datetime.now().isoformat(timespec="seconds"),
                    "round": r_idx + 1, "shape": shape, "hole": hole, "role": "insert",
                    "ok": int(bool(out["inserted"] and not out["stopped"])),
                    "mnet_status": mnet_col,
                    "method_succeeded": campaign._method_succeeded(summary, bool(out["inserted"])),
                    "attempts": campaign._attempts(summary),
                    "retries": campaign._retries(summary),
                    "tries": campaign.tries(summary),
                    "duration_s": f"{out['duration_s']:.1f}",
                    "run": out["run_name"],
                    "note": out["stopped"],
                })
                _advance(state)
                save_state(session, state)
                done += 1

        elapsed = time.monotonic() - run_t0
        total_tasks = len(state["shapes"]) * len(state["clearances"])
        print(f"\nsubmission complete: score {state.get('score', 0)}/{total_tasks} in {elapsed:.0f} s "
              f"({elapsed / 60.0:.1f} min)")
        print("Next: type 'finish' in the mnet-client terminal and confirm upload.")
    finally:
        insert.start_launch(session.cfg, insert.settings(session.cfg))


def cmd_peg(session, args) -> None:
    state = load_state(session)
    if state is None:
        raise PipelineError("no submission in this session")
    if args.shape not in state["pegs"]:
        raise PipelineError(f"submission has no {args.shape} peg ({', '.join(state['pegs'])})")
    sub = settings(session.cfg)
    holes = holes_with_feeder(session.cfg, sub, session=session)
    at = feeder_hole_name(args.shape) if args.at == "feeder" else args.at
    if at not in ("hand", "unknown") and (at not in holes or holes[at]["shape"] != args.shape):
        raise PipelineError(f"{args.at} is not a {args.shape} hole, feeder, hand, or unknown")
    state["pegs"][args.shape] = {"at": at, "record": None}
    state["blocked"].pop(args.shape, None)
    if state.get("pending") and state["pending"]["shape"] == args.shape:
        state["pending"] = None
    state["over"] = None
    save_state(session, state)
    print(f"submission: {args.shape} peg is at {at}; {describe(state)}")


def cmd_status(session, args) -> None:
    state = load_state(session)
    if state is None:
        raise PipelineError("no submission in this session")
    print(describe(state))
    if state.get("pending"):
        print(f"stopped during: {state['pending']}")
    for shape, reason in (state.get("blocked") or {}).items():
        print(f"blocked: {shape}: {reason}")
    path = _dir(session) / "results.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open()))
    inserts = [r for r in rows if r["role"] == "insert"]
    if inserts:
        ok = sum(int(r["ok"]) for r in inserts)
        dur = sum(float(r["duration_s"]) for r in rows if r.get("duration_s"))
        print(f"\nsubtasks: {ok}/{len(inserts)} inserted; total logged robot time {dur:.0f} s ({dur / 60.0:.1f} min)")
        for r in inserts:
            print(f"  R{r['round']} {r['hole']:18s} {'OK' if int(r['ok']) else 'FAIL':4s} "
                  f"{r.get('duration_s', ''):>5s}s  mnet={r.get('mnet_status', '')}")


def cmd_test_mnet(session, args) -> None:
    sub = settings(session.cfg)
    status = getattr(args, "status", "finished")
    ok, msg = mnet_trigger(session.cfg, status, sub, disabled=False)
    print(f"mnet test ({status}): {'OK' if ok else 'FAILED'} ({msg})")
    if not ok:
        raise PipelineError(f"mnet {status} service call failed: {msg}")
