"""`pipeline campaign`: full-board insertions, unattended (2026-11-23: 20 rounds x 15 holes to validate insert).

Each peg starts in its tightest campaign hole (campaign.start_clearance, c0p2mm). A round goes row-wise through
campaign.clearances (3 -> 1 -> 0.2 mm) across all shapes in campaign.shapes: extract the peg from where it is,
insert it into the target hole, and so on; the round ends with every peg back in its 0.2 mm hole, where the next
round starts. With travel=libfranka, robot.launch stays stopped for the whole campaign.

A peg that does not go in (insert lifts it with the peg) is parked in its 3 mm hole (campaign.park_clearance, skipping
wall-touching `centre` and `found_holes.yaml` recording) and the next clearance takes it from there. A peg that cannot
be extracted (the hand let go, the arm clear) blocks its shape until `campaign peg SHAPE --at HOLE` when
campaign.on_extract_failure is skip_shape (default: stop). Anything that leaves a peg somewhere unknown stops the
campaign.

Within each round (episode), insert learns about the holes from inserting only (found holes, board correction) and
shares that knowledge across the 15 insertions of that round; at the end of every round (and on `campaign start`),
<session>/insert/found_holes.yaml is archived into <session>/campaign/ so the next episode starts without XY hole
corrections from previous episodes. A pre-campaign snapshot is kept at <session>/campaign/extract_found_holes.yaml so
`extract` can still use it while insert starts clean. The Z board height model (<session>/insert/board_heights.yaml) is
kept across rounds.

Everything goes to sessions/<name>/campaign/: state.yaml (where the pegs are, how far it got; rewritten after every
step), results.csv (one row per insert, park and extract), attempts.csv (one row per individual attempt).
"""

from __future__ import annotations

import contextlib
import csv
import datetime
import random
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import yaml

from board_pipeline import extract, holefit, insert
from board_pipeline.config import Config, PipelineError, load_yaml

EXTRACT_FOUND_FILE = "extract_found_holes.yaml"
SEED_FOUND_FILE = "seed_found_holes.yaml"
# tries (2026-11-28, user): every physical try at the hole: each plunge and each tilt-search line (a line aborted
# mid-way counts); board touches and probes do not. attempts / retries stay as before (a tilt search = 1).
RESULT_FIELDS = ["time", "round", "shape", "hole", "role", "ok", "method_succeeded",
                 "attempts", "retries", "duration_s", "run", "note", "tries",
                 # the kill test (campaign start --test, 2026-12-13): the insert's arm, block and injected plane tilt
                 "arm", "block", "bias_deg", "bias_dir_deg"]
ATTEMPT_FIELDS = ["time", "round", "shape", "hole", "role", "run", "attempt_index",
                  "method", "ok", "inserted", "stage", "plunge", "outcomes", "error", "arm", "block"]
# campaign start --test FILE: settings a block may override per insert (insert.run settings_override)
# the insert settings a test may override: the test-wide `settings` (every test insert) and a block's (its rounds)
TEST_SETTINGS = ("board_touches", "test_no_touch", "centre_after_insert", "require_corner_in", "contact_abort_force_n")
TEST_MAX_BIAS_DEG = 1.6  # tilt_slide's probe_max_tilt_deg is 2.0 for the whole given plane (board slope ~0.25 deg)


def settings(session_cfg: Config) -> dict:
    data = session_cfg.data.get("campaign")
    return data if data else Config.template()["campaign"]


def _dir(session) -> Path:
    return session.path / "campaign"


def load_state(session) -> dict | None:
    path = _dir(session) / "state.yaml"
    return load_yaml(path) if path.exists() else None


def save_state(session, state: dict) -> None:
    path = _dir(session) / "state.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(state, sort_keys=False))
    tmp.replace(path)


def log_result(session, row: dict) -> None:
    path = _dir(session) / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            old_fields, old_rows = reader.fieldnames or [], list(reader)
        if old_fields != RESULT_FIELDS:  # a file from before a new column: rewrite it with the new header
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows({k: r.get(k) or "" for k in RESULT_FIELDS} for r in old_rows)
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in RESULT_FIELDS})


def _attempt_method(entry: dict) -> str:
    return str(entry.get("method") or "tilt")


def _method_succeeded(summary: dict, inserted: bool) -> str:
    if not inserted:
        return ""
    for entry in (summary or {}).get("attempts") or []:
        if entry.get("inserted"):
            return _attempt_method(entry)
    return "tilt"


def tries(summary: dict) -> int:
    """Physical tries at the hole: each plunge, each tilt-search line (its outcome), plus a line a run aborted
    mid-way (stage "run" without ok: the robot was on it). Board touches (method "touch") are not tries."""
    n = 0
    for a in (summary or {}).get("attempts") or []:
        method = a.get("method")
        if method == "touch":
            continue
        if method in ("plunge", "peck"):
            n += int(a.get("tried") or 1)
            continue
        outcomes = a.get("outcomes") or []
        n += len(outcomes)
        if not a.get("ok") and a.get("stage") == "run" and not (outcomes and outcomes[-1] == "inserted"):
            n += 1
    return n


def _retries(summary: dict) -> int:
    return max(0, _attempts(summary) - 1)


def log_attempts(session, round_num: int, shape: str, hole: str, role: str, run_name: str, summary: dict,
                 test: dict | None = None) -> None:
    entries = (summary or {}).get("attempts") or []
    if not entries:
        return
    path = _dir(session) / "attempts.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:  # a file from before a new column: rewrite it with the new header (as log_result)
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            old_fields, old_rows = reader.fieldnames or [], list(reader)
        if old_fields != ATTEMPT_FIELDS:
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=ATTEMPT_FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows({k: r.get(k) or "" for k in ATTEMPT_FIELDS} for r in old_rows)
    now = datetime.datetime.now().isoformat(timespec="seconds")
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ATTEMPT_FIELDS)
        if new:
            writer.writeheader()
        for idx, entry in enumerate(entries):
            outcomes = entry.get("outcomes")
            if isinstance(outcomes, (list, tuple)):
                outcomes_str = ";".join(map(str, outcomes))
            else:
                outcomes_str = "" if outcomes is None else str(outcomes)
            writer.writerow({
                "time": now,
                "round": round_num,
                "shape": shape,
                "hole": hole,
                "role": role,
                "run": run_name,
                "attempt_index": entry.get("attempt", idx),
                "method": _attempt_method(entry),
                "ok": int(bool(entry.get("ok"))),
                "inserted": int(bool(entry.get("inserted"))),
                "stage": entry.get("stage") or "",
                "plunge": entry.get("plunge") or "",
                "outcomes": outcomes_str,
                "error": entry.get("error") or "",
                "arm": (test or {}).get("arm", ""),
                "block": (test or {}).get("block", ""),
            })


def _archive_path(dst_dir: Path, stem: str, suffix: str) -> Path:
    cand = dst_dir / f"{stem}{suffix}"
    n = 2
    while cand.exists():
        cand = dst_dir / f"{stem}_{n}{suffix}"
        n += 1
    return cand


def _archive_file(src: Path, dst_dir: Path, stem: str, suffix: str) -> Path | None:
    if not src.exists():
        return None
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = _archive_path(dst_dir, stem, suffix)
    src.replace(dst)
    return dst


def _write_seed_found_holes(session, clearances: list[str]) -> int:
    """Keep the latest found_holes.yaml entry per hole matching any suffix in `clearances`."""
    seed_path = _dir(session) / SEED_FOUND_FILE
    if not clearances:
        if seed_path.exists():
            seed_path.unlink()
        return 0
    entries = holefit.load_found(session.path)
    suffixes = tuple("_" + cl for cl in clearances)
    latest_idx: dict[str, int] = {}
    for idx, entry in enumerate(entries):
        hole = str(entry.get("hole") or "")
        if hole.endswith(suffixes):
            latest_idx[hole] = idx
    kept = [entries[idx] for idx in sorted(latest_idx.values())]
    if kept:
        seed_path.parent.mkdir(parents=True, exist_ok=True)
        seed_path.write_text(yaml.safe_dump({"holes": kept}, sort_keys=False))
    elif seed_path.exists():
        seed_path.unlink()
    return len(kept)


def _reset_found_holes(session, label: str, save_for_extract: bool = False, restore_seed: bool = True) -> Path | None:
    src = holefit.found_path(session.path)
    archived = None
    if src.exists():
        if save_for_extract:
            _dir(session).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, _dir(session) / EXTRACT_FOUND_FILE)
        archived = _archive_file(src, _dir(session), f"found_holes_{label}", ".yaml")
    seed = _dir(session) / SEED_FOUND_FILE
    if restore_seed and seed.exists():
        src.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(seed, src)
    return archived


def record_for(session, hole: str) -> dict | None:
    """The release record of the campaign's peg in this hole, if the campaign has one there."""
    state = load_state(session)
    if not state:
        return None
    for peg in state["pegs"].values():
        if peg["at"] == hole:
            return peg.get("record")
    return None


def note_extracted(session, hole: str) -> None:
    """`pipeline extract` by hand: the campaign's peg in that hole is in the hand now."""
    state = load_state(session)
    if not state:
        return
    for shape, peg in state["pegs"].items():
        if peg["at"] == hole:
            state["pegs"][shape] = {"at": "hand", "record": None}
            state["over"] = None
            save_state(session, state)
            print(f"campaign: the {shape} peg is in the hand now")


def shape_at(state: dict, round_num: int, index: int) -> str:
    """The shape at position index of a row in round round_num. campaign.rotate_shapes (stored in the state at start):
    round 1 starts every row with shapes[0], round 2 with shapes[1], and so on (2026-11-27, user)."""
    n = len(state["shapes"])
    offset = (round_num - 1) % n if state.get("rotate_shapes") else 0
    return state["shapes"][(index + offset) % n]


def index_of(state: dict, round_num: int, shape: str) -> int:
    """shape_at's inverse: the row position of shape in round round_num."""
    n = len(state["shapes"])
    offset = (round_num - 1) % n if state.get("rotate_shapes") else 0
    return (state["shapes"].index(shape) - offset) % n


def new_state(holes: dict, c: dict, iterations: int, shapes: list[str]) -> dict:
    clearances = list(c["clearances"])
    for shape in shapes:
        for clearance in clearances + [c["start_clearance"], c["park_clearance"]]:
            if f"{shape}_{clearance}" not in holes:
                raise PipelineError(f"no hole {shape}_{clearance} in holes.yaml")
    return {"created": datetime.datetime.now().isoformat(timespec="seconds"), "rounds": iterations,
            "shapes": shapes, "clearances": clearances, "park_clearance": c["park_clearance"],
            "rotate_shapes": bool(c.get("rotate_shapes", False)),
            "round": 1, "shape_index": 0, "step": 0, "found_reset_round": 1,
            "over": None, "pending": None, "blocked": {},
            "pegs": {shape: {"at": f"{shape}_{c['start_clearance']}", "record": None} for shape in shapes}}


# ------------------------------------------------------------------ the kill test (campaign start --test FILE)
def load_test(path: Path, state: dict) -> dict:
    """The test's YAML (pipeline/config/killtest_*.yaml): name, seed, arms (contact modes, rotated per insert), the
    clearances the arms and the plane tilt apply to (arm_clearances), attempts per test insert, settings (TEST_SETTINGS
    on every test insert, e.g. require_corner_in), and blocks of rounds,
    each with an optional settings override (TEST_SETTINGS, on the clearances in settings_clearances, default every
    insert hole) and plane_bias_deg (the injected plane tilt on the arm clearances). Validated against the state."""
    raw = load_yaml(path)
    t = {"name": str(raw.get("name") or path.stem), "file": str(path), "seed": int(raw.get("seed", 0)),
         "arms": [str(a) for a in raw.get("arms") or []],
         "arm_clearances": [str(c) for c in raw.get("arm_clearances") or []],
         "attempts": int(raw["attempts"]) if raw.get("attempts") is not None else None,
         "contact_policy": raw.get("contact_policy"), "settings": dict(raw.get("settings") or {}), "blocks": []}
    unknown = [k for k in t["settings"] if k not in TEST_SETTINGS]
    if unknown:
        raise PipelineError(f"test {path}: settings {unknown} not allowed (only {', '.join(TEST_SETTINGS)})")
    if not t["arms"] or any(a not in insert.CONTACT_MODES for a in t["arms"]):
        raise PipelineError(f"test {path}: arms must be some of {', '.join(insert.CONTACT_MODES)}, not {t['arms']}")
    bad = [c for c in t["arm_clearances"] if c not in state["clearances"]]
    if not t["arm_clearances"] or bad:
        raise PipelineError(f"test {path}: arm_clearances {t['arm_clearances']} must be campaign clearances "
                            f"({', '.join(state['clearances'])})")
    for b in raw.get("blocks") or []:
        block = {"name": str(b["name"]), "rounds": int(b["rounds"]),
                 "settings": dict(b.get("settings") or {}),
                 "settings_clearances": [str(c) for c in b["settings_clearances"]] if b.get("settings_clearances")
                 else list(state["clearances"]),
                 "plane_bias_deg": float(b.get("plane_bias_deg") or 0.0)}
        unknown = [k for k in block["settings"] if k not in TEST_SETTINGS]
        if unknown:
            raise PipelineError(f"test {path}: block {block['name']}: settings {unknown} not allowed "
                                f"(only {', '.join(TEST_SETTINGS)})")
        if block["rounds"] < 1 or not 0.0 <= block["plane_bias_deg"] <= TEST_MAX_BIAS_DEG:
            raise PipelineError(f"test {path}: block {block['name']}: rounds >= 1 and plane_bias_deg in "
                                f"[0, {TEST_MAX_BIAS_DEG}]")
        if block["rounds"] % len(t["arms"]):
            print(f"note: test block {block['name']}: {block['rounds']} rounds is not a multiple of the "
                  f"{len(t['arms'])} arms: its arm x shape cells are not balanced")
        t["blocks"].append(block)
    if not t["blocks"]:
        raise PipelineError(f"test {path}: no blocks")
    return t


def test_block(state: dict, round_num: int) -> dict | None:
    """The test block round round_num belongs to (None: no test, or past its blocks)."""
    t = state.get("test")
    if not t:
        return None
    first = 1
    for block in t["blocks"]:
        if round_num < first + block["rounds"]:
            return block
        first += block["rounds"]
    return None


def test_insert(state: dict, round_num: int, shape: str, hole: str) -> dict | None:
    """The kill test's arm and condition for one insert of the campaign (role insert; never a park): None without a
    test. On an arm clearance the arm rotates with the round and the shape's place in state["shapes"] (each block of
    a multiple of len(arms) rounds gives every shape every arm equally often); other clearances run the pipeline's
    own script (b0, a plunge first). The plane tilt's direction is drawn per insert (seed, round, shape)."""
    t = state.get("test")
    block = test_block(state, round_num)
    if not t or block is None:
        return None
    clearance = hole[len(shape) + 1:] if hole.startswith(shape + "_") else hole.rsplit("_", 1)[-1]
    on_arm = clearance in t["arm_clearances"]
    arm = t["arms"][(round_num - 1 + state["shapes"].index(shape)) % len(t["arms"])] if on_arm else "b0"
    settings = dict(t.get("settings") or {})  # test-wide, then the block's on its clearances
    if clearance in block["settings_clearances"]:
        settings.update(block["settings"])
    bias = block["plane_bias_deg"] if on_arm else 0.0
    bias_dir = None
    if bias:
        bias_dir = round(random.Random(f"{t['seed']}:{round_num}:{shape}").uniform(0.0, 360.0), 1)
        settings.update(test_plane_bias_deg=bias, test_plane_bias_dir_deg=bias_dir)
    return {"arm": arm, "block": block["name"], "settings": settings, "bias_deg": bias,
            "bias_dir_deg": bias_dir, "attempts": t.get("attempts"), "contact_policy": t.get("contact_policy")}


def _insert_args(args, hole: str, park: bool = False, no_board_correction_holes=(),
                 attempts: int | None = None) -> SimpleNamespace:
    if park:
        return SimpleNamespace(hole=hole, attempts=None, height=None, tip_from=None, turn=0.0,
                               no_joint_correction=False, slide_dir=None, pattern=None, search=None, method="plunge",
                               touches=None,
                               no_board_correction=bool(getattr(args, "no_board_correction", False)
                                                        or hole in (no_board_correction_holes or ())),
                               no_centre=True, no_record=True, here=False, dry_run=False,
                               corner_in=None, contact_mode="b0", contact_policy=None,
                               path_policy="off", abort_torque=None, no_release=False)
    return SimpleNamespace(hole=hole,
                           attempts=attempts if attempts is not None else getattr(args, "attempts", None),
                           height=None, tip_from=None, turn=0.0,
                           no_joint_correction=False, slide_dir=None, pattern=None, search=None,
                           method=getattr(args, "method", None),
                           touches=getattr(args, "touches", None),
                           no_board_correction=bool(getattr(args, "no_board_correction", False)
                                                    or hole in (no_board_correction_holes or ())),
                           no_centre=False, no_record=False, here=False, dry_run=False,
                           corner_in=getattr(args, "corner_in", None),
                           contact_mode=getattr(args, "contact_mode", None),
                           contact_policy=getattr(args, "contact_policy", None),
                           path_policy=getattr(args, "path_policy", None),
                           abort_torque=getattr(args, "abort_torque", None),
                           no_release=False)


def _extract_args(hole: str) -> SimpleNamespace:
    return SimpleNamespace(hole=hole, no_joint_correction=False, dry_run=False)


def describe(state: dict) -> str:
    pegs = ", ".join(f"{s} {p['at']}" for s, p in state["pegs"].items())
    clearance = state["clearances"][state["step"]] if state["step"] < len(state["clearances"]) else "-"
    return (f"round {state['round']}/{state['rounds']}, clearance {state['step'] + 1}/{len(state['clearances'])} "
            f"({clearance}), shape {state['shape_index'] + 1}/{len(state['shapes'])}; pegs: {pegs}")


def _plan(state: dict) -> list[tuple[int, str, str]]:
    """The (round, shape, hole) inserts left, in row-wise order (each clearance across all shapes)."""
    out = []
    r, i, k = state["round"], state["shape_index"], state["step"]
    while r <= state["rounds"]:
        shape = shape_at(state, r, i)
        out.append((r, shape, f"{shape}_{state['clearances'][k]}"))
        i += 1
        if i == len(state["shapes"]):
            i, k = 0, k + 1
            if k == len(state["clearances"]):
                k, r = 0, r + 1
    return out


def _advance(state: dict) -> None:
    state["shape_index"] += 1
    if state["shape_index"] == len(state["shapes"]):
        state["shape_index"], state["step"] = 0, state["step"] + 1
        if state["step"] == len(state["clearances"]):
            state["step"], state["round"] = 0, state["round"] + 1


def _advance_and_save(session, state: dict, rehome: bool = False) -> None:
    prev_round = state["round"]
    _advance(state)
    if state["round"] > prev_round:
        archived = _reset_found_holes(session, f"round_{prev_round}", save_for_extract=False, restore_seed=True)
        state["found_reset_round"] = state["round"]
        seed_note = " (restored seed)" if (_dir(session) / SEED_FOUND_FILE).exists() else ""
        if archived is not None:
            print(f"campaign: archived round {prev_round} found_holes to {archived.name}; "
                  f"reset for round {state['round']}{seed_note}")
        elif seed_note:
            print(f"campaign: reset found_holes for round {state['round']}{seed_note}")
    save_state(session, state)
    if rehome and state["round"] > prev_round:
        rehome_gripper(session, state, prev_round)


def rehome_gripper(session, state: dict, finished_round: int) -> None:
    """After each completed board (campaign.rehome_gripper_each_round): the empty hand up campaign.rehome_lift_m, then
    the gripper's homing (fingers to their limits: width calibration, a stuck finger shows). Not with a peg in the hand
    (homing opens it). Logs in campaign/rehome/. A failed lift or homing stops the campaign (the hand empty; the state
    already in the next round)."""
    c = settings(session.cfg)
    if not c.get("rehome_gripper_each_round", True):
        return
    held = [shape for shape, peg in state["pegs"].items() if peg["at"] == "hand"]
    if held:
        print(f"\ncampaign: no gripper homing after round {finished_round}: the hand holds the {held[0]} peg")
        return
    cfg, s = session.cfg, insert.settings(session.cfg)
    out = _dir(session) / "rehome" / f"round_{finished_round}_{datetime.datetime.now():%Y-%m-%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    lift_m = float(c.get("rehome_lift_m", 0.06))
    print(f"\n== campaign: board {finished_round} done: the empty hand up {lift_m * 1e3:g} mm, gripper homing ==",
          flush=True)
    if lift_m > 0.0 and not insert.lift(cfg, s, out, lift_m, "rehome_lift"):
        raise PipelineError(f"the lift before the gripper homing after round {finished_round} failed (the hand is "
                            f"empty; logs in {out}); `pipeline campaign run` goes on with round {state['round']}")
    if insert.robot_program(cfg, s, out, "gripper", [s["robot_ip"], "home"]) != 0:
        raise PipelineError(f"the gripper homing after round {finished_round} failed (the hand is empty); check the "
                            f"gripper, then `pipeline campaign run` goes on with round {state['round']}")
    after = insert.gripper_state(cfg, s)
    width = f" (width {after['width'] * 1e3:.1f} mm)" if after else ""
    print(f"campaign: gripper homed{width}")


def _attempts(summary: dict) -> int:
    """Insertion attempts: the plunge and each tilt search; board touches alone (method "touch", tight holes without
    a plunge) are not one."""
    return sum(1 for a in (summary or {}).get("attempts") or [] if a.get("method") != "touch")


def _insert(session, args, probe_target, state, shape, hole, role,
            attempts: int | None = None, log_to_results: bool = True, test: dict | None = None) -> dict:
    """One insert of the held peg. Updates the peg's place; returns insert's outcome. test (test_insert): the kill
    test's arm (its contact mode) and the block's settings override for this insert; during a test, parks and
    regrasps run the pipeline's own script (b0)."""
    cfg, s = session.cfg, insert.settings(session.cfg)
    if s.get("travel", "libfranka") != "libfranka":
        insert.start_launch(cfg, s)  # its probe approach is ROS (no-op when running)
    state["pending"] = {"action": role, "shape": shape, "hole": hole}
    save_state(session, state)
    started = time.monotonic()
    skip_corr = settings(cfg).get("no_board_correction_holes") or ()
    park = role in ("park", "regrasp_park")
    ins_args = _insert_args(args, hole, park=park,
                            no_board_correction_holes=skip_corr, attempts=attempts)
    run_kw = {}
    if test is not None:
        ins_args.contact_mode = test["arm"]
        if test.get("contact_policy"):
            ins_args.contact_policy = test["contact_policy"]
        run_kw["settings_override"] = dict(test["settings"])
        bias = f", plane tilt {test['bias_deg']:g} deg toward {test['bias_dir_deg']:g} deg" if test["bias_deg"] else ""
        extra = f", {test['settings']}" if test["settings"] else ""
        print(f"kill test: block {test['block']}, arm {test['arm']}{bias}{extra}", flush=True)
    elif state.get("test"):
        ins_args.contact_mode = "b0"
    outcome = insert.run(session, ins_args, probe_target, restart_launch=False, raise_on_fail=False, **run_kw)
    summary = outcome["summary"]
    stopped = outcome["stopped"] or ""
    if outcome["inserted"] and not stopped:
        state["pegs"][shape] = {"at": hole, "record": summary.get("release")}
        state["over"] = hole if summary.get("release") else None
        if not summary.get("release"):
            print("warning: no release pose recorded (peg_search without lift --result?): the next extract aims at "
                  "the vision hole")
    elif not outcome["inserted"] and "lift" not in stopped and "reset" not in stopped:
        state["pegs"][shape] = {"at": "hand", "record": None}  # insert lifted it with the peg
        state["over"] = None
    else:
        state["pegs"][shape] = {"at": "unknown", "record": None}
        state["over"] = None
    state["pending"] = None
    save_state(session, state)
    duration_s = time.monotonic() - started
    run_name = outcome["out"].name
    log_attempts(session, state["round"], shape, hole, role, run_name, summary, test=test)
    if log_to_results:
        log_result(session, {"time": datetime.datetime.now().isoformat(timespec="seconds"), "round": state["round"],
                             "shape": shape, "hole": hole, "role": role, "ok": int(bool(outcome["inserted"])),
                             "method_succeeded": _method_succeeded(summary, bool(outcome["inserted"])),
                             "attempts": _attempts(summary), "retries": _retries(summary), "tries": tries(summary),
                             "duration_s": f"{duration_s:.0f}",
                             "run": run_name, "note": stopped, **_test_fields(test)})
    return {**outcome, "duration_s": duration_s, "run_name": run_name, "stopped": stopped}


def _test_fields(test: dict | None) -> dict:
    if test is None:
        return {}
    return {"arm": test["arm"], "block": test["block"], "bias_deg": f"{test['bias_deg']:g}" if test["bias_deg"] else "",
            "bias_dir_deg": f"{test['bias_dir_deg']:g}" if test["bias_dir_deg"] is not None else ""}


def _regrasp_via_park(session, args, probe_target, state, shape: str, reason: str) -> None:
    """Re-seat the held peg via its park_clearance (3 mm) hole: plunge-park, then re-extract cleanly."""
    regrasp_hole = f"{shape}_{state['park_clearance']}"
    print(f"\ncampaign: regrasping {shape} via {regrasp_hole} ({reason})", flush=True)
    out = _insert(session, args, probe_target, state, shape, regrasp_hole, "regrasp_park")
    if state["pegs"][shape]["at"] != regrasp_hole:
        raise PipelineError(
            f"regrasp park of {shape} in {regrasp_hole} failed ({out['stopped'] or 'not inserted'}); "
            f"it is {'in the hand' if state['pegs'][shape]['at'] == 'hand' else 'somewhere unknown'}"
        )
    out = _extract(session, args, probe_target, state, shape)
    if not out["ok"]:
        where = {"hand": "it is in the hand", "hole": f"it is in {state['pegs'][shape]['at']}"}.get(
            out["peg"], "where it is is unknown")
        raise PipelineError(
            f"regrasp extract of {shape} from {regrasp_hole} failed ({out['error']}); {where}; "
            f"results in {out['out']}"
        )


def _extract(session, args, probe_target, state, shape) -> dict:
    cfg, s = session.cfg, insert.settings(session.cfg)
    peg = state["pegs"][shape]
    hole, record = peg["at"], peg.get("record")
    if record is not None and any(hole.endswith("_" + c) for c in (settings(cfg).get("extract_vision_clearances") or ())):
        # 2026-11-27: pegs released into loose holes move after the release; the release-pose aim put a finger on the
        # peg top (0 of 2 from c3mm), the vision hole worked (2 of 2).
        print(f"campaign: extracting from {hole} at the vision hole (campaign.extract_vision_clearances)")
        record = None
    here = record is not None and state.get("over") == hole and not insert.launch_running(cfg, s)
    libfranka_travel = s.get("travel", "libfranka") == "libfranka"
    if not here and not libfranka_travel:
        insert.start_launch(cfg, s)  # its approach is ROS
    state["pending"] = {"action": "extract", "shape": shape, "hole": hole}
    save_state(session, state)
    started = time.monotonic()
    outcome = extract.run(session, _extract_args(hole), probe_target, record=record, here=here,
                          restart_launch=not libfranka_travel)
    state["over"] = None
    if outcome["ok"] or outcome["peg"] == "hand":  # not ok and in the hand: held, the grasp not trusted
        state["pegs"][shape] = {"at": "hand", "record": None}
    elif outcome["peg"] != "hole":
        state["pegs"][shape] = {"at": "unknown", "record": None}
    state["pending"] = None
    save_state(session, state)
    res = outcome.get("result") or {}
    note = outcome.get("error") or (f"contact {res['contact_above_board'] * 1e3:+.2f} mm, shift "
                                    f"{sum(v * v for v in res['seated_shift_xy']) ** 0.5 * 1e3:.2f} mm, turn "
                                    f"{res['seated_turn_deg']:+.2f} deg, width off {res['width_off'] * 1e3:+.2f} mm"
                                    if res.get("held") else "")
    log_result(session, {"time": datetime.datetime.now().isoformat(timespec="seconds"), "round": state["round"],
                         "shape": shape, "hole": hole, "role": "extract", "ok": int(bool(outcome["ok"])),
                         "duration_s": f"{time.monotonic() - started:.0f}",
                         "run": outcome["out"].name if outcome["out"] else "", "note": note})
    return outcome


def cmd_run(session, args, probe_target) -> None:
    state = load_state(session)
    if state is None:
        raise PipelineError("no campaign in this session: `pipeline campaign start` first")
    if state.get("pending"):
        p = state["pending"]
        raise PipelineError(f"the last run stopped during the {p['action']} of the {p['shape']} peg ({p['hole']}): "
                            f"where is it? Tell the campaign with `pipeline campaign peg {p['shape']} --at HOLE` "
                            f"(or --at hand), then run again")
    unknown = [shape for shape, peg in state["pegs"].items() if peg["at"] == "unknown"]
    if unknown:
        raise PipelineError(f"where the {', '.join(unknown)} peg(s) are is unknown: `pipeline campaign peg SHAPE --at "
                            "HOLE` after you have looked")
    c = settings(session.cfg)
    plan = _plan(state)
    if args.dry_run:
        print(describe(state))
        if state.get("test"):
            t = state["test"]
            print(f"kill test {t['name']} ({t['file']}): arms {', '.join(t['arms'])} on "
                  f"{', '.join(t['arm_clearances'])}; blocks " +
                  ", ".join(f"{b['name']} x{b['rounds']}" for b in t["blocks"]))
        for r, shape, hole in plan[: args.max_inserts or 25]:
            ti = test_insert(state, r, shape, hole)
            note = ""
            if ti is not None:
                note = f"  [{ti['block']}] {ti['arm']}"
                if ti["bias_deg"]:
                    note += f", tilt {ti['bias_deg']:g} deg @ {ti['bias_dir_deg']:g}"
                if ti["settings"]:
                    note += f", {ti['settings']}"
            print(f"  round {r}: {hole}{note}")
        print(f"... {len(plan)} inserts left")
        return
    if state.get("test") and getattr(args, "contact_mode", None):
        print(f"note: kill test {state['test']['name']}: --contact-mode {args.contact_mode} ignored (the test sets "
              "each insert's arm)")
    print(f"campaign: {describe(state)}; {len(plan)} inserts left")
    if state["round"] > state.get("found_reset_round", 0) and state["step"] == 0 and state["shape_index"] == 0:
        _reset_found_holes(
            session,
            f"before_round_{state['round']}",
            save_for_extract=(state["round"] == 1 and not (_dir(session) / EXTRACT_FOUND_FILE).exists()),
        )
        state["found_reset_round"] = state["round"]
        save_state(session, state)
    done = 0
    s = insert.settings(session.cfg)
    keep_stopped = (
        insert.launch_kept_stopped(session.cfg, s)
        if s.get("travel", "libfranka") == "libfranka"
        else contextlib.nullcontext()
    )
    try:
        with keep_stopped:
            while state["round"] <= state["rounds"]:
                if args.max_inserts and done >= args.max_inserts:
                    print(f"\ncampaign: stopping after {done} insert(s) (--max-inserts); `pipeline campaign run` goes on")
                    return
                shape = shape_at(state, state["round"], state["shape_index"])
                hole = f"{shape}_{state['clearances'][state['step']]}"
                holding = [sh for sh, peg in state["pegs"].items() if peg["at"] == "hand"]
                if hole in (c.get("skip_holes") or ()):
                    print(f"\ncampaign: {hole} skipped (campaign.skip_holes); the {shape} peg stays in "
                          f"{state['pegs'][shape]['at']}")
                    log_result(session, {"time": datetime.datetime.now().isoformat(timespec="seconds"),
                                         "round": state["round"], "shape": shape, "hole": hole, "role": "skipped",
                                         "ok": 0, "note": "campaign.skip_holes"})
                    _advance_and_save(session, state, rehome=True)
                    continue
                if shape in state["blocked"]:
                    print(f"\ncampaign: {hole} skipped: the {shape} peg is blocked ({state['blocked'][shape]})")
                    log_result(session, {"time": datetime.datetime.now().isoformat(timespec="seconds"),
                                         "round": state["round"], "shape": shape, "hole": hole, "role": "skipped",
                                         "ok": 0, "note": state["blocked"][shape]})
                    _advance_and_save(session, state, rehome=True)
                    continue
                if holding and holding != [shape]:
                    raise PipelineError(f"the hand holds the {holding[0]} peg, the next hole is {hole}: put it back "
                                        f"(`pipeline insert`), then `pipeline campaign peg {holding[0]} --at HOLE`")
                print(f"\n======== campaign round {state['round']}/{state['rounds']}: {hole} ========", flush=True)
                extracted_from = None
                if state["pegs"][shape]["at"] != "hand":
                    extracted_from = state["pegs"][shape]["at"]
                    out = _extract(session, args, probe_target, state, shape)
                    if not out["ok"]:
                        if out["peg"] != "hole" or c.get("on_extract_failure", "stop") == "stop":
                            where = {"hand": "it is in the hand", "hole": f"it is in {state['pegs'][shape]['at']}"}.get(
                                out["peg"], "where it is is unknown")
                            raise PipelineError(f"extracting the {shape} peg failed ({out['error']}); {where}; "
                                                f"results in {out['out']}")
                        state["blocked"][shape] = f"not extracted from {state['pegs'][shape]['at']}: {out['error']}"
                        save_state(session, state)
                        print(f"\ncampaign: the {shape} peg stays in {state['pegs'][shape]['at']}; its shape is skipped "
                              f"until `pipeline campaign peg {shape} --at HOLE`")
                        continue
                if (
                    extracted_from
                    and extracted_from in (c.get("regrasp_after_extract_holes") or ())
                    and state["pegs"][shape]["at"] == "hand"
                    and hole != f"{shape}_{state['park_clearance']}"
                ):
                    _regrasp_via_park(session, args, probe_target, state, shape,
                                      reason=f"after extract from {extracted_from}")
                retry_cfg = c.get("retry_regrasp") or {}
                first_att = int(retry_cfg.get("first_attempts") or 0)
                second_att = int(retry_cfg.get("second_attempts") or 0)
                ti = test_insert(state, state["round"], shape, hole)
                if ti is not None:  # kill test: its attempts, no regrasp retry (a miss parks the peg)
                    out = _insert(session, args, probe_target, state, shape, hole, "insert",
                                  attempts=ti["attempts"], test=ti)
                elif first_att > 0 and second_att > 0 and hole != f"{shape}_{state['park_clearance']}":
                    out1 = _insert(session, args, probe_target, state, shape, hole, "insert",
                                   attempts=first_att, log_to_results=False)
                    if state["pegs"][shape]["at"] == "hand":
                        _regrasp_via_park(session, args, probe_target, state, shape,
                                          reason=f"after {first_att} failed attempts at {hole}")
                        out2 = _insert(session, args, probe_target, state, shape, hole, "insert",
                                       attempts=second_att, log_to_results=False)
                        tot_att = _attempts(out1["summary"]) + _attempts(out2["summary"])
                        tot_tries = tries(out1["summary"]) + tries(out2["summary"])
                        note = f"regrasp_retry; {out2['stopped']}" if out2["stopped"] else "regrasp_retry"
                        log_result(session, {
                            "time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "round": state["round"], "shape": shape, "hole": hole, "role": "insert",
                            "ok": int(bool(out2["inserted"])),
                            "method_succeeded": _method_succeeded(out2["summary"], bool(out2["inserted"])),
                            "attempts": tot_att, "retries": max(0, tot_att - 1), "tries": tot_tries,
                            "duration_s": f"{out1['duration_s'] + out2['duration_s']:.0f}",
                            "run": f"{out1['run_name']}+{out2['run_name']}", "note": note,
                        })
                        out = out2
                    else:
                        s1 = out1["summary"]
                        log_result(session, {
                            "time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "round": state["round"], "shape": shape, "hole": hole, "role": "insert",
                            "ok": int(bool(out1["inserted"])),
                            "method_succeeded": _method_succeeded(s1, bool(out1["inserted"])),
                            "attempts": _attempts(s1), "retries": _retries(s1), "tries": tries(s1),
                            "duration_s": f"{out1['duration_s']:.0f}",
                            "run": out1["run_name"], "note": out1["stopped"],
                        })
                        out = out1
                else:
                    out = _insert(session, args, probe_target, state, shape, hole, "insert")
                done += 1
                at = state["pegs"][shape]["at"]
                if at == "unknown":
                    raise PipelineError(f"{hole}: {out['stopped']}; where the {shape} peg is is unknown")
                if at == "hand":
                    park = f"{shape}_{state['park_clearance']}"
                    print(f"\ncampaign: {hole} not inserted: parking the {shape} peg in {park}", flush=True)
                    out = _insert(session, args, probe_target, state, shape, park, "park")
                    if state["pegs"][shape]["at"] != park:
                        raise PipelineError(f"parking the {shape} peg in {park} failed ({out['stopped'] or 'not inserted'}); "
                                            f"it is {'in the hand' if state['pegs'][shape]['at'] == 'hand' else 'somewhere unknown'}")
                _advance_and_save(session, state, rehome=True)
        print(f"\ncampaign: all {state['rounds']} rounds done; `pipeline campaign status` sums them up")
    finally:
        insert.start_launch(session.cfg, insert.settings(session.cfg))


def cmd_start(session, args) -> None:
    if load_state(session) and not args.fresh:
        raise PipelineError("this session has a campaign already (`pipeline campaign status`); --fresh starts over "
                            "(existing results.csv / attempts.csv and found_holes.yaml are archived)")
    c = settings(session.cfg)
    if getattr(args, "clearances", None):
        c = {**c, "clearances": list(args.clearances)}
    seed_clearances = (list(args.seed_clearances) if getattr(args, "seed_clearances", None) is not None
                       else list(c.get("seed_clearances") or []))
    holes = load_yaml(session.cfg.path(session.cfg["holes"]))["holes"]
    shapes = args.shapes or list(c["shapes"])
    state = new_state(holes, c, args.rounds or int(c["rounds"]), shapes)
    state["seed_clearances"] = seed_clearances
    if getattr(args, "test", None):
        test = load_test(Path(args.test).expanduser().resolve(), state)
        rounds = sum(b["rounds"] for b in test["blocks"])
        if args.rounds and args.rounds != rounds:
            raise PipelineError(f"--rounds {args.rounds}, but the test's blocks add up to {rounds} rounds")
        state["rounds"], state["test"] = rounds, test
        print(f"kill test {test['name']}: arms {', '.join(test['arms'])} on {', '.join(test['arm_clearances'])}, "
              f"{test['attempts'] or 'insert.attempts'} attempts per insert, no regrasp retry; blocks " +
              ", ".join(f"{b['name']} x{b['rounds']}"
                        + (f" (tilt {b['plane_bias_deg']:g} deg)" if b["plane_bias_deg"] else "")
                        + (f" ({b['settings']})" if b["settings"] else "") for b in test["blocks"]))
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    if args.fresh:
        _archive_file(_dir(session) / "results.csv", _dir(session), f"results_{stamp}", ".csv")
        _archive_file(_dir(session) / "attempts.csv", _dir(session), f"attempts_{stamp}", ".csv")
    seeded = _write_seed_found_holes(session, seed_clearances)
    if seed_clearances and seeded == 0:
        raise PipelineError(
            f"campaign seed_clearances={seed_clearances} matched 0 entries in {holefit.found_path(session.path)}"
        )
    archived = _reset_found_holes(session, f"before_start_{stamp}", save_for_extract=True, restore_seed=True)
    save_state(session, state)
    arch_note = f" (archived {archived.name}, kept snapshot for extract)" if archived is not None else ""
    seed_note = f", seeded {seeded} {'/'.join(seed_clearances)} hole(s) per round" if seeded else ""
    print(f"campaign: {state['rounds']} rounds, row-wise across clearances {' -> '.join(state['clearances'])} "
          f"and shapes {' -> '.join(shapes)}{arch_note}{seed_note}; the pegs must be in their {c['start_clearance']} holes "
          f"and the hand empty and open. `pipeline campaign run --dry-run` lists the inserts, "
          f"`pipeline campaign run` starts")


def cmd_peg(session, args) -> None:
    state = load_state(session)
    if state is None:
        raise PipelineError("no campaign in this session")
    if args.shape not in state["pegs"]:
        raise PipelineError(f"the campaign has no {args.shape} peg ({', '.join(state['pegs'])})")
    holes = load_yaml(session.cfg.path(session.cfg["holes"]))["holes"]
    if args.at not in ("hand", "unknown") and (args.at not in holes or holes[args.at]["shape"] != args.shape):
        raise PipelineError(f"{args.at} is not a {args.shape} hole (or hand / unknown)")
    record = None
    if args.from_run:
        record = extract.record_from_run(session.path / "insert" / args.from_run)
        if record.get("hole") != args.at:
            raise PipelineError(f"{args.from_run} inserted {record.get('hole')}, not {args.at}")
    state["pegs"][args.shape] = {"at": args.at, "record": record}
    state["blocked"].pop(args.shape, None)
    if state.get("pending") and state["pending"]["shape"] == args.shape:
        state["pending"] = None
    state["over"] = None
    if args.step:
        r, shape, clearance = args.step
        state["round"], state["shape_index"], state["step"] = int(r), index_of(state, int(r), shape), \
            state["clearances"].index(clearance)
    save_state(session, state)
    print(f"campaign: the {args.shape} peg is at {args.at}"
          + (" (pose from the release of " + args.from_run + ")" if record else " (no release pose: vision aims)")
          + f"; {describe(state)}")


def _row_retries(row: dict) -> int:
    raw = row.get("retries")
    if raw not in (None, ""):
        return int(raw)
    att = row.get("attempts")
    return max(0, int(att) - 1) if att not in (None, "") else 0


def _row_method(row: dict) -> str:
    return (row.get("method_succeeded") or "").strip()


def _summarize_inserts(entries: list[dict]) -> dict:
    total = len(entries)
    ok_rows = [r for r in entries if int(r["ok"])]
    ok = len(ok_rows)
    plunge = sum(1 for r in ok_rows if _row_method(r) == "plunge")
    tilt = sum(1 for r in ok_rows if _row_method(r) == "tilt")
    att = [int(r["attempts"]) for r in ok_rows if r.get("attempts") not in (None, "")]
    ret = [_row_retries(r) for r in entries if r.get("retries") not in (None, "") or r.get("attempts") not in (None, "")]
    dur = [float(r["duration_s"]) for r in entries if r.get("duration_s") not in (None, "")]
    return {
        "total": total,
        "ok": ok,
        "pct": (100.0 * ok / total) if total else 0.0,
        "plunge": plunge,
        "tilt": tilt,
        "avg_att": (sum(att) / len(att)) if att else 0.0,
        "avg_retries": (sum(ret) / len(ret)) if ret else 0.0,
        "avg_dur": (sum(dur) / len(dur)) if dur else 0.0,
    }


def _print_insert_table(title: str, groups: list[tuple[str, list[dict]]]) -> None:
    if not groups:
        return
    print(f"\n{title:18s} {'ok':>13s} {'plunge':>6s} {'tilt':>5s} {'att':>5s} {'retries/ins':>11s} {'time s':>7s}")
    for label, entries in groups:
        s = _summarize_inserts(entries)
        ok_str = f"{s['ok']:3d}/{s['total']:<3d} ({s['pct']:3.0f}%)"
        print(f"{label:18s} {ok_str:>13s} {s['plunge']:6d} {s['tilt']:5d} "
              f"{s['avg_att']:5.1f} {s['avg_retries']:11.2f} {s['avg_dur']:7.0f}")


def _print_test_table(state: dict, inserts: list[dict]) -> None:
    """The kill test so far: per block, clearance and arm: inserts, first try (inserted with 1 try), eventual,
    tries per insert, mean insert time. The full report (phases, failure modes, verdicts):
    pipeline/tools/killtest_report.py."""
    t = state["test"]
    rows = [r for r in inserts if r.get("block")]
    block = test_block(state, state["round"])
    print(f"\nkill test {t['name']}: block {block['name'] if block else 'done'}")
    if not rows:
        return
    print(f"{'block':7s} {'clearance':9s} {'arm':5s} {'n':>3s} {'first':>11s} {'eventual':>11s} {'tries':>6s} "
          f"{'time s':>7s}")
    for b in t["blocks"]:
        for cl in state["clearances"]:
            for arm in [*t["arms"], *([] if "b0" in t["arms"] else ["b0"])]:
                cell = [r for r in rows if r["block"] == b["name"] and r["arm"] == arm and r["hole"].endswith("_" + cl)]
                if not cell:
                    continue
                n = len(cell)
                first = sum(1 for r in cell if int(r["ok"]) and str(r.get("tries")) == "1")
                ok = sum(int(r["ok"]) for r in cell)
                tr = [int(r["tries"]) for r in cell if r.get("tries") not in (None, "")]
                dur = [float(r["duration_s"]) for r in cell if r.get("duration_s") not in (None, "")]
                print(f"{b['name']:7s} {cl:9s} {arm:5s} {n:3d} {first:3d} ({100 * first / n:3.0f}%) "
                      f"{ok:3d} ({100 * ok / n:3.0f}%) {(sum(tr) / len(tr)) if tr else 0:6.2f} "
                      f"{(sum(dur) / len(dur)) if dur else 0:7.0f}")


def cmd_status(session, args) -> None:
    state = load_state(session)
    if state is None:
        raise PipelineError("no campaign in this session")
    print(describe(state))
    if state.get("pending"):
        print(f"stopped during: {state['pending']}")
    for shape, reason in state["blocked"].items():
        print(f"blocked: {shape}: {reason}")
    path = _dir(session) / "results.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open()))
    inserts = [r for r in rows if r["role"] == "insert"]
    if inserts:
        by_hole: dict[str, list[dict]] = {}
        for r in inserts:
            by_hole.setdefault(r["hole"], []).append(r)
        ordered_holes = [f"{sh}_{cl}" for cl in state["clearances"] for sh in state["shapes"]
                         if f"{sh}_{cl}" in by_hole]
        extra_holes = sorted(h for h in by_hole if h not in ordered_holes)
        _print_insert_table("insert", [(h, by_hole[h]) for h in ordered_holes + extra_holes])

        by_clearance: dict[str, list[dict]] = {}
        for r in inserts:
            cl = r["hole"].split("_", 1)[1] if "_" in r["hole"] else r["hole"]
            if r.get("shape") and r["hole"].startswith(r["shape"] + "_"):
                cl = r["hole"][len(r["shape"]) + 1:]
            by_clearance.setdefault(cl, []).append(r)
        ordered_cls = [cl for cl in state["clearances"] if cl in by_clearance]
        extra_cls = sorted(cl for cl in by_clearance if cl not in ordered_cls)
        _print_insert_table("by clearance", [(cl, by_clearance[cl]) for cl in ordered_cls + extra_cls])

        overall = _summarize_inserts(inserts)
        print(f"\ninsert overall: {overall['ok']}/{overall['total']} ({overall['pct']:.0f}%), "
              f"plunge {overall['plunge']}, tilt {overall['tilt']}, "
              f"avg attempts {overall['avg_att']:.2f}, avg retries/insertion {overall['avg_retries']:.2f}, "
              f"avg time {overall['avg_dur']:.0f} s")
        if state.get("test"):
            _print_test_table(state, inserts)

    extracts = [r for r in rows if r["role"] == "extract"]
    if extracts:
        by_ext: dict[str, list[dict]] = {}
        for r in extracts:
            by_ext.setdefault(r["hole"], []).append(r)
        print(f"\n{'extract':18s} {'ok':>7s} {'time s':>7s}")
        for hole, entries in sorted(by_ext.items()):
            ok = sum(int(r["ok"]) for r in entries)
            dur = [float(r["duration_s"]) for r in entries if r.get("duration_s")]
            print(f"{hole:18s} {ok:3d}/{len(entries):<3d} {(sum(dur) / len(dur)) if dur else 0:7.0f}")

    parks = [r for r in rows if r["role"] == "park"]
    if parks:
        print(f"\nparks: {sum(int(r['ok']) for r in parks)}/{len(parks)} into the {state['park_clearance']} holes")

    regrasps = [r for r in rows if r["role"] == "regrasp_park"]
    if regrasps:
        print(f"regrasps: {sum(int(r['ok']) for r in regrasps)}/{len(regrasps)} via the {state['park_clearance']} holes")
