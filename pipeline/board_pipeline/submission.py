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
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import yaml

from board_pipeline import campaign, extract, holefit, insert, ros
from board_pipeline.config import Config, PipelineError, load_yaml

RESULT_FIELDS = [
    "time", "round", "shape", "hole", "role", "ok", "mnet_status",
    "method_succeeded", "attempts", "retries", "duration_s", "run", "note", "tries",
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


def holes_with_feeder(session_cfg: Config, sub_cfg: dict | None = None) -> dict:
    """Board holes from holes.yaml plus virtual `feeder_<shape>` entries from submission.feeder."""
    holes = dict(load_yaml(session_cfg.path(session_cfg["holes"]))["holes"])
    sub = sub_cfg if sub_cfg is not None else settings(session_cfg)
    feeder = sub.get("feeder") or {}
    for shape, entry in feeder.items():
        if not isinstance(entry, dict):
            continue
        holes[feeder_hole_name(shape)] = {
            "shape": shape,
            "clearance_mm": float(entry.get("clearance_mm", 1.0)),
            "x_m": float(entry["x_m"]),
            "y_m": float(entry["y_m"]),
            "z_m": float(entry.get("z_m", 0.025)),
            "yaw_deg": float(entry.get("yaw_deg", 0.0)),
            "feeder": True,
            "placeholder": bool(entry.get("placeholder", False)),
        }
    return holes


def placeholder_shapes(sub_cfg: dict, shapes: list[str]) -> list[str]:
    feeder = sub_cfg.get("feeder") or {}
    return [sh for sh in shapes if (feeder.get(sh) or {}).get("placeholder", False)]


def log_result(session, row: dict) -> None:
    path = _dir(session) / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in RESULT_FIELDS})


def mnet_trigger(session_cfg: Config, status: str, sub_cfg: dict | None = None,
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
    if mode == "ros2":
        domain = mnet.get("ros_domain_id")
        env_prefix = f"ROS_DOMAIN_ID={int(domain)} " if domain is not None else ""
        remote_cmd = f"{env_prefix}ros2 service call {shlex.quote(service)} std_srvs/srv/Trigger '{{}}'"
        if ssh_host:
            cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", str(ssh_host), remote_cmd]
        else:
            cmd = ["bash", "-lc", remote_cmd]
        print(f"mnet ({status}): calling {service} via ros2" + (f" on {ssh_host}" if ssh_host else ""), flush=True)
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


def _insert_args(args, hole: str, park: bool = False, no_board_correction_holes=()) -> SimpleNamespace:
    return SimpleNamespace(
        hole=hole, attempts=None, height=None, tip_from=None, turn=0.0,
        no_joint_correction=False, slide_dir=None, pattern=None, search=None, method=None,
        touches=None,
        no_board_correction=bool(getattr(args, "no_board_correction", False)
                                 or hole in (no_board_correction_holes or ())),
        no_centre=park, no_record=park, here=False, dry_run=False,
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
    outcome = extract.run(
        session, _extract_args(hole), probe_target, record=record, here=here,
        restart_launch=not libfranka_travel, holes_override=holes, settings_override=ov,
    )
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
               shape: str, hole: str, role: str) -> dict:
    cfg = session.cfg
    ov = _insert_overrides(sub)
    s = {**insert.settings(cfg), **ov}
    if s.get("travel", "libfranka") != "libfranka":
        insert.start_launch(cfg, s)
    state["pending"] = {"action": role, "shape": shape, "hole": hole}
    save_state(session, state)
    started = time.monotonic()
    skip_corr = sub.get("no_board_correction_holes") or ()
    outcome = insert.run(
        session, _insert_args(args, hole, park=(role == "park"), no_board_correction_holes=skip_corr),
        probe_target, restart_launch=False, raise_on_fail=False,
        holes_override=holes, settings_override=ov,
    )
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


def cmd_start(session, args) -> None:
    if load_state(session) and not args.fresh:
        raise PipelineError("this session already has a submission (`pipeline submission status`); "
                            "--fresh starts over (existing results.csv / found_holes.yaml are archived)")
    sub = settings(session.cfg)
    holes = holes_with_feeder(session.cfg, sub)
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
    holes = holes_with_feeder(session.cfg, sub)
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

                out = _do_insert(session, args, sub, holes, probe_target, state, shape, hole, "insert")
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
    holes = holes_with_feeder(session.cfg, sub)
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
