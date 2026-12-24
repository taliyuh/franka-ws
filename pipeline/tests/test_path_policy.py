"""Offline tests for insert --path-policy (tools/export_path_policy.py tables, 2026-12-21)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from board_pipeline import insert  # noqa: E402
from board_pipeline.config import Config, PipelineError  # noqa: E402
from tests.test_no_release import _setup_session  # noqa: E402

PIPELINE = Path(__file__).resolve().parents[1]
POLICY_REL = "config/path_policy_rl2_s0_34.yaml"
TABLE = yaml.safe_load((PIPELINE / POLICY_REL).read_text())


def test_table_is_the_study_arm_d():
    """The export reproduces logs/path_yaw_2026-12-14/final_report arm D (rl2_s0 iteration 34, 1.25 mm)."""
    assert TABLE["policy"]["iteration"] == 34 and TABLE["policy"]["stage"] == 2
    expect = {"rectangle_c0p2mm": (48.5, 3.25, 0.94), "rectangle_c1mm": (51.5, 3.22, 0.87),
              "l_shape_c0p2mm": (57.0, 3.06, 0.84), "l_shape_c1mm": (56.0, 2.87, 0.88),
              "triangle_c0p2mm": (59.5, 2.07, 0.90), "triangle_c1mm": (59.5, 2.12, 0.94),
              "hexagon_c0p2mm": (0.5, 3.08, 0.88), "hexagon_c1mm": (359.5, 3.10, 0.92),
              "round_c0p2mm": (180.6, 3.89, 0.71), "round_c1mm": (179.9, 3.39, 0.78)}
    for hole, (yaw, inset_mm, push) in expect.items():
        e = TABLE["holes"][hole]
        got = e.get("yaw_hole_deg", e.get("slide_dir_base_deg"))
        assert abs(math.remainder(got - yaw, 360.0)) < 0.06, hole
        assert abs(e["start_in_hole_m"] * 1e3 - inset_mm) < 0.006, hole
        assert abs(e["push_scale"] - push) < 0.006, hole
        if not hole.startswith("round"):
            assert len(e["leads"]) == 1, "the commanded direction only, no symmetric copies"
            assert abs(math.remainder(e["leads"][0]["d_deg"] - yaw, 360.0)) < 0.01


def test_loader_off_missing_and_unknown():
    cfg = Config.template()
    s = dict(cfg["insert"])
    assert insert.path_policy(cfg, s, SimpleNamespace(path_policy=None), "rectangle_c0p2mm") == (None, None)
    assert insert.path_policy(cfg, dict(s, path_policy=POLICY_REL), SimpleNamespace(path_policy="off"),
                              "rectangle_c0p2mm") == (None, None)
    name, entry = insert.path_policy(cfg, dict(s, path_policy=POLICY_REL), SimpleNamespace(), "rectangle_c0p2mm")
    assert name == POLICY_REL and entry["yaw_hole_deg"] == 48.5
    assert insert.path_policy(cfg, s, SimpleNamespace(path_policy=POLICY_REL), "round_c0p03mm") == (None, None)
    with pytest.raises(PipelineError, match="path policy not found"):
        insert.path_policy(cfg, s, SimpleNamespace(path_policy="config/nope.yaml"), "rectangle_c0p2mm")


def _run(tmp_path, monkeypatch, hole, path_policy, slide_dir=None):
    cfg, session, probe_target = _setup_session(tmp_path, hole)
    slides = []

    def fake_peg_search(c, s, out, argv):
        argv = list(map(str, argv))
        if argv[1] == "peck":
            (out / "peck.json").write_text(json.dumps({"ok": True, "stage": "done", "inserted": False,
                                                       "board_measured": 0.006}))
        elif argv[1] == "tilt-slide":
            slides.append(float(argv[argv.index("--slide-dir-deg") + 1]))
            res_name = Path(argv[argv.index("--result") + 1]).name
            (out / res_name).write_text(json.dumps({"ok": True, "stage": "done", "inserted": True,
                                                    "outcomes": ["inserted"]}))
        return 0

    monkeypatch.setattr(insert, "peg_search", fake_peg_search)
    monkeypatch.setattr(insert, "launch_running", lambda c, s: False)
    monkeypatch.setattr(insert, "open_hand", lambda *a: True)
    monkeypatch.setattr(insert, "lift", lambda *a, **k: True)
    monkeypatch.setattr(insert.ros, "controller_states", lambda c: {})
    monkeypatch.setattr(insert.ros, "container_path", lambda c, p: f"/c/{Path(p).name}")
    monkeypatch.setattr(insert.ros, "check_robot_ready", lambda c: None)
    monkeypatch.setattr(insert.ros, "rosrun", lambda *a, **k: None)
    args = SimpleNamespace(
        hole=hole, attempts=None, height=None, tip_from=None, turn=0.0, no_joint_correction=True,
        slide_dir=slide_dir, method="plunge", here=True, dry_run=False, no_board_correction=True,
        no_centre=True, touches="1", corner_in=None,
        no_release=True, path_policy=path_policy)
    insert.run(session, args, probe_target, restart_launch=False)
    plans = list((session.path).rglob("plan.yaml"))
    return slides, (yaml.safe_load(plans[0].read_text()) if plans else None)


def test_rectangle_slides_along_the_policys_direction(tmp_path, monkeypatch):
    holes = yaml.safe_load((PIPELINE / "config" / "holes.yaml").read_text())["holes"]
    slides, plan = _run(tmp_path, monkeypatch, "rectangle_c0p2mm", POLICY_REL)
    want = holes["rectangle_c0p2mm"]["yaw_deg"] + 48.5  # the test board pose is the identity
    assert slides and abs(math.remainder(slides[0] - want, 360.0)) < 0.01
    if plan is not None:
        assert plan["path_policy"]["file"] == POLICY_REL
        assert plan["lead"]["lead"] == "dir@48.5"


def test_round_takes_the_policys_base_direction_not_a_random_one(tmp_path, monkeypatch):
    slides, _ = _run(tmp_path, monkeypatch, "round_c0p2mm", POLICY_REL)
    assert slides and abs(math.remainder(slides[0] - 180.65, 360.0)) < 0.01


def test_without_policy_today_s_path(tmp_path, monkeypatch):
    slides, plan = _run(tmp_path, monkeypatch, "rectangle_c0p2mm", None)
    assert slides
    if plan is not None:
        assert "path_policy" not in plan
        assert plan["lead"]["lead"].startswith("corner")


def test_corner_in_takes_the_policys_inset():
    lead = next(l for l in TABLE["holes"]["rectangle_c0p2mm"]["leads"])
    s = dict(Config.template()["insert"], start_in_hole_m=TABLE["holes"]["rectangle_c0p2mm"]["start_in_hole_m"])
    depth, _ = insert.corner_in_plan(lead, s, 0.2, 0, shape="rectangle")
    assert depth == pytest.approx(0.00325)


def test_geometric_table_matches_arm_e():
    geo = yaml.safe_load((PIPELINE / "config" / "path_policy_geometric.yaml").read_text())
    assert geo["policy"]["mode"] == "geometric"
    expect = {
        "rectangle_c0p2mm": 8.0, "rectangle_c1mm": 8.0,
        "l_shape_c0p2mm": 102.0, "l_shape_c1mm": 98.0,
        "triangle_c0p2mm": 12.0, "triangle_c1mm": 2.0,
        "hexagon_c0p2mm": 0.0, "hexagon_c1mm": 0.0,
    }
    assert set(geo["holes"]) == set(expect)
    s = dict(Config.template()["insert"])
    for hole, yaw in expect.items():
        e = geo["holes"][hole]
        assert e["dips"] is True
        assert "start_in_hole_m" not in e and "push_scale" not in e
        assert len(e["leads"]) == 1
        assert abs(math.remainder(e["yaw_hole_deg"] - yaw, 360.0)) < 0.01
        shape = hole.rsplit("_", 1)[0]
        clr = float(hole.rsplit("_c", 1)[1][:-2].replace("p", "."))
        depth, _ = insert.corner_in_plan(e["leads"][0], s, clr, 0, shape=shape)
        assert depth is not None and depth > 0.0


def test_zero_touch_and_no_plunge_skip_drop(tmp_path, monkeypatch):
    from board_pipeline import boardheight

    def _run_hole(hole, no_plunge_max_clr):
        cfg, session, probe_target = _setup_session(tmp_path / hole, hole)
        cfg.data["insert"]["no_plunge_max_clearance_mm"] = no_plunge_max_clr
        cfg.data["insert"]["board_touches"] = 0
        cfg.data["insert"]["test_no_touch"] = True
        boardheight.record(session.path, "r1", "rectangle", "sha-n",
                           [[0.40, -0.05, 0.007]], [0.006])
        boardheight.record(session.path, "r2", "rectangle", "sha-n",
                           [[0.50, 0.05, 0.007]], [0.006])
        called = []

        def fake_peg_search(c, s, out, argv):
            argv = list(map(str, argv))
            called.append(argv[1])
            res_name = Path(argv[argv.index("--result") + 1]).name
            (out / res_name).write_text(json.dumps({"ok": True, "stage": "done", "inserted": True,
                                                    "outcomes": ["inserted"]}))
            return 0

        monkeypatch.setattr(insert, "peg_search", fake_peg_search)
        monkeypatch.setattr(insert, "launch_running", lambda c, s: False)
        monkeypatch.setattr(insert, "open_hand", lambda *a: True)
        monkeypatch.setattr(insert, "lift", lambda *a, **k: True)
        monkeypatch.setattr(insert.ros, "controller_states", lambda c: {})
        monkeypatch.setattr(insert.ros, "container_path", lambda c, p: f"/c/{Path(p).name}")
        monkeypatch.setattr(insert.ros, "check_robot_ready", lambda c: None)
        monkeypatch.setattr(insert.ros, "rosrun", lambda *a, **k: None)
        args = SimpleNamespace(
            hole=hole, attempts=None, height=None, tip_from=None, turn=0.0, no_joint_correction=True,
            slide_dir=None, method=None, here=True, dry_run=False, no_board_correction=True,
            no_centre=True, touches=None, corner_in=None,
            no_release=True, path_policy=None)
        insert.run(session, args, probe_target, restart_launch=False)
        return called

    assert _run_hole("rectangle_c1mm", 1.0) == ["tilt-slide"]
    assert _run_hole("rectangle_c0p2mm", 1.0) == ["tilt-slide"]
    assert _run_hole("rectangle_c3mm", 1.0) == ["peck"]


def test_start_launch_skips_when_container_stopped(monkeypatch):
    cfg = Config.template()
    s = dict(cfg["insert"], travel="libfranka")
    monkeypatch.setattr(insert, "launch_running", lambda c, s_: False)
    seen = []

    def fake_run(cmd, *args, **kwargs):
        seen.append(cmd)
        return SimpleNamespace(returncode=0, stdout="false\n", stderr="")

    monkeypatch.setattr(insert.subprocess, "run", fake_run)
    assert insert.start_launch(cfg, s) is None
    assert len(seen) == 1 and seen[0][:3] == ["docker", "inspect", "-f"]
