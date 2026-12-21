"""Offline tests: insert --method spiral (insert.spiral; peg_search spiral, spiral_search.h)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from board_pipeline import insert  # noqa: E402
from board_pipeline.config import Config, PipelineError  # noqa: E402

S = Config.template()["insert"]


def _tool():  # as tests/test_insert.py's
    return SimpleNamespace(point=np.array([0.0, 0.0]), tip_offset=np.array([0.0, -0.017, 0.039]))


def _value(argv, flag):
    return argv[len(argv) - 1 - argv[::-1].index(flag) + 1]


def test_spiral_plan_pitch_and_radius():
    s = {**S, "spiral": {**S["spiral"], "speed_m_s": 0.01, "pitch_factor": 1.0, "press_scale": 0.5}}
    plan = insert.spiral_plan(s, 0.2, 0.002)
    assert plan["pitch_m"] == pytest.approx(1.0e-4)       # 1.0 x the 0.1 mm radial gap
    assert plan["radius_m"] == pytest.approx(0.003)       # 1.5 x 2 mm
    assert plan["pass_s"] == pytest.approx(np.pi * 0.003 ** 2 / (1e-4 * 0.01))
    args = plan["args"]
    assert _value(args, "--spiral-speed") == "0.01" and _value(args, "--spiral-press-scale") == "0.5"
    assert _value(args, "--spiral-yaw-step-deg") == "0.67" and _value(args, "--spiral-timeout") == "60"
    one_mm = insert.spiral_plan(S, 1.0, 0.002)
    assert one_mm["pitch_m"] == pytest.approx(float(S["spiral"]["pitch_factor"]) * 5e-4)


def _dry_run(tmp_path, monkeypatch, hole, settings=None, touches="1", heights=False):
    session_dir = tmp_path / "session"
    (session_dir / "targets").mkdir(parents=True, exist_ok=True)
    board = np.eye(4)
    board[:3, 3] = [0.45, -0.0166, -0.019]
    target = session_dir / "targets" / f"{hole}.json"
    target.write_text(json.dumps({"T_base_board": board.tolist(), "board_surface_z_m": 0.025,
                                  "source": {"board_pose_sha256": "sha-n"}}))
    if heights:  # one earlier run's 22 mm triangle on this board pose, 1.5 mm above vision's board (z 0.006)
        from board_pipeline import boardheight
        boardheight.record(session_dir, "r1", "triangle", "sha-n",
                           [(0.43, -0.03, 0.0075), (0.452, -0.03, 0.0075), (0.43, -0.052, 0.0075)], [0.006] * 3)

    def probe_target(session, holes, name, tip_from, height_mm, turn, joint_correction=True):
        return _tool(), "CAD", target, ["--board-pose", "/franka_ws/x.json", "--offset", 0, 0, 0.006]

    calls = []
    monkeypatch.setattr(insert, "peg_search", lambda cfg, s, out, argv: calls.append(list(map(str, argv))) or 0)
    monkeypatch.setattr(insert.ros, "controller_states", lambda cfg: {})
    monkeypatch.setattr(insert.ros, "container_path", lambda cfg, p: f"/c/{Path(p).name}")
    data = dict(Config.template().data)
    if settings:
        data["insert"] = {**data["insert"], **settings}
    session = SimpleNamespace(cfg=Config(data), path=session_dir, name="t")
    args = SimpleNamespace(hole=hole, attempts=None, height=None, tip_from=None, turn=0.0, no_joint_correction=True,
                           slide_dir=None, pattern=None, method="spiral", here=False, dry_run=True,
                           no_board_correction=True, no_centre=False, search=None, touches=touches)
    insert.run(session, args, probe_target)
    return calls


def test_dry_run_touches_then_one_spiral(tmp_path, monkeypatch):
    calls = _dry_run(tmp_path, monkeypatch, "hexagon_c0p2mm")
    touch, spiral = calls[-2], calls[-1]
    assert touch[1] == "peck" and _value(touch, "--peck-max-points") == "0" and "--peck-touch" in touch
    assert spiral[1] == "spiral" and "--dry-run" in spiral
    assert _value(spiral, "--spiral-pitch") == f"{float(S['spiral']['pitch_factor']) * 1e-4:.6f}"
    assert _value(spiral, "--spiral-radius") == f"{1.5 * float(S['error_m']):.6f}"
    assert _value(spiral, "--posture") == "start" and "--lift-at-end" in spiral and "--hole-xy" in spiral
    assert _value(spiral, "--insert-depth") == f"{float(S['tight_insert_depth_m']):g}"  # 0.2 mm: the tight depth
    assert float(_value(spiral, "--approach")) >= 0.008  # the touches leave the tip at peck_hover above the board
    assert "--plunge" not in spiral and "--contact-mode" not in spiral


def test_require_corner_in_refuses_spiral(tmp_path, monkeypatch):
    with pytest.raises(PipelineError, match="spiral search slides"):
        _dry_run(tmp_path, monkeypatch, "hexagon_c0p2mm", settings={"require_corner_in": True})


def test_spiral_after_the_touch_uses_its_plane(tmp_path, monkeypatch, capsys):
    touched = {"ok": True, "stage": "done", "inserted": False, "board_measured": None,
               "plane": {"point": [0.452, -0.0166, 0.0065], "slope": [0.001, -0.002]},
               "touch_points": [[0.43, -0.0166, 0.0065]], "first": {"xy": [0.452, -0.0166], "tip_z": None}}
    result = {"ok": True, "stage": "done", "inserted": True, "outcomes": ["inserted"], "method": "spiral",
              "captures": 1, "passes": 0, "insert_s": 12.5, "hold_xy": [0.4521, -0.0165]}
    seen = []

    def fake(cfg, s, out, argv):
        argv = list(map(str, argv))
        seen.append(argv)
        name = "peck.json" if argv[1] == "peck" else Path(argv[argv.index("--result") + 1]).name
        (out / name).write_text(json.dumps(touched if argv[1] == "peck" else result))
        return 0

    monkeypatch.setattr(insert, "peg_search", fake)
    summary = {"attempts": [], "inserted": False}
    drop = ["ip", "peck", "/insert/peck.csv", "--peck-max-points", "0", "--result", "/insert/peck.json"]
    ok = insert._plunge_then_tilt(None, S, tmp_path, drop, ["--unused"], summary, 5, 6.0,
                                  np.array([0.452, -0.0166, 0.0065]), np.array([0.43, -0.0166, 0.0065]),
                                  {}, 0.002, plunge=False, spiral_common=["--spiral-pitch", "0.00015"],
                                  spiral_approach_m=0.012)
    assert ok and len(seen) == 2 and seen[1][1] == "spiral"   # one spiral run, no tilt attempts
    argv = seen[1]
    assert argv[argv.index("--board-plane") + 1: argv.index("--board-plane") + 6] == \
        ["0.452000", "-0.016600", "0.006500", "0.001000", "-0.002000"]
    assert _value(argv, "--approach") == "0.0120"
    assert summary["attempts"][-1]["method"] == "spiral" and summary["attempts"][-1]["captures"] == 1
    assert summary["inserted_by"]["insert_s"] == 12.5
    assert "inserted by the spiral search" in capsys.readouterr().out


@pytest.mark.parametrize("touches", [None, "auto"])
def test_spiral_without_touches_once_the_board_has_a_touched_run(tmp_path, monkeypatch, touches):
    """One touched run on this board pose (its slope not known for the other methods): the spiral goes without
    touches, on the height model's board (vision's + 1.5 mm), another shape's grasp offset unknown."""
    calls = _dry_run(tmp_path, monkeypatch, "hexagon_c0p2mm", touches=touches, heights=True)
    assert [c[1] for c in calls] == ["spiral"]
    spiral = calls[0]
    assert float(_value(spiral, "--board-z")) == pytest.approx(0.0075, abs=1e-4)
    assert "--board-plane" in spiral


def test_spiral_on_a_fresh_board_touches_three_times(tmp_path, monkeypatch):
    calls = _dry_run(tmp_path, monkeypatch, "hexagon_c0p2mm", touches=None)
    touch = calls[-2]
    assert touch[1] == "peck" and touch.count("--peck-touch") == 3 and calls[-1][1] == "spiral"
