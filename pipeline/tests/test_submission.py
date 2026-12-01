"""Offline tests for ManipulationNet `pipeline submission` mode and merged-FCI speedups."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from board_pipeline import cli, extract, insert, submission  # noqa: E402
from board_pipeline.config import Config, PipelineError  # noqa: E402


def _make_session(tmp_path: Path, clear_placeholders: bool = True) -> SimpleNamespace:
    cfg = Config.template()
    if clear_placeholders:
        for entry in cfg.data["submission"]["feeder"].values():
            entry["placeholder"] = False
    sdir = tmp_path / "sess"
    sdir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(name="sess", path=sdir, cfg=cfg)


def test_submission_sequence_is_exact_20_holes(tmp_path):
    session = _make_session(tmp_path)
    sub = submission.settings(session.cfg)
    holes = submission.holes_with_feeder(session.cfg, sub)
    state = submission.new_state(holes, sub)
    plan = submission._plan(state)
    assert len(plan) == 20
    expected = [
        (r_i + 1, sh, f"{sh}_{cl}")
        for r_i, cl in enumerate(["c3mm", "c1mm", "c0p2mm", "c0p03mm"])
        for sh in ["round", "hexagon", "triangle", "rectangle", "l_shape"]
    ]
    assert plan == expected
    assert all(state["pegs"][sh]["at"] == f"feeder_{sh}" for sh in sub["shapes"])


def test_submission_blocks_placeholder_feeder_unless_allowed(tmp_path):
    session = _make_session(tmp_path, clear_placeholders=False)
    submission.cmd_start(session, SimpleNamespace(fresh=False))
    run_args = SimpleNamespace(
        max_inserts=None, no_board_correction=False, corner_in=None,
        no_mnet=True, allow_placeholders=False, dry_run=False,
    )
    with pytest.raises(PipelineError, match="placeholder=true"):
        submission.cmd_run(session, run_args, probe_target=None)


def test_submission_full_20_hole_run_and_mnet_triggers(tmp_path, monkeypatch):
    session = _make_session(tmp_path, clear_placeholders=True)
    submission.cmd_start(session, SimpleNamespace(fresh=False))

    extracted_from = []
    inserted_into = []
    mnet_calls = []
    seen_overrides = []

    def fake_extract(sess, args, probe_target, record=None, here=False, restart_launch=True,
                     holes_override=None, settings_override=None):
        extracted_from.append(args.hole)
        seen_overrides.append(settings_override)
        return {"ok": True, "peg": "hand", "out": tmp_path / f"ext_{args.hole}", "result": {"held": True}, "error": None}

    def fake_insert(sess, args, probe_target, restart_launch=True, raise_on_fail=True,
                    holes_override=None, settings_override=None):
        inserted_into.append(args.hole)
        seen_overrides.append(settings_override)
        d = tmp_path / f"ins_{args.hole}"
        d.mkdir(exist_ok=True)
        rel = {"hole": args.hole, "tip_pose": [float(v) for v in np.eye(4).reshape(-1)]}
        return {"inserted": True, "stopped": None, "out": d,
                "summary": {"inserted": True, "attempts": [{"method": "plunge", "ok": True, "inserted": True}],
                            "release": rel}}

    def fake_mnet(cfg, status, sub_cfg=None, disabled=False):
        mnet_calls.append((status, disabled))
        return True, "ok"

    monkeypatch.setattr(extract, "run", fake_extract)
    monkeypatch.setattr(insert, "run", fake_insert)
    monkeypatch.setattr(insert, "launch_running", lambda cfg, s: False)
    monkeypatch.setattr(insert, "start_launch", lambda cfg, s: None)
    monkeypatch.setattr(insert, "stop_launch", lambda cfg, s: None)
    monkeypatch.setattr(submission, "mnet_trigger", fake_mnet)

    run_args = SimpleNamespace(
        max_inserts=None, no_board_correction=False, corner_in=None,
        no_mnet=False, allow_placeholders=False, dry_run=False,
    )
    submission.cmd_run(session, run_args, probe_target=None)

    state = submission.load_state(session)
    assert state["done"] is True
    assert state["score"] == 20
    assert len(inserted_into) == 20
    assert extracted_from[:5] == [f"feeder_{s}" for s in ["round", "hexagon", "triangle", "rectangle", "l_shape"]]
    assert extracted_from[5:10] == [f"{s}_c3mm" for s in ["round", "hexagon", "triangle", "rectangle", "l_shape"]]
    assert extracted_from[10:15] == [f"{s}_c1mm" for s in ["round", "hexagon", "triangle", "rectangle", "l_shape"]]
    assert extracted_from[15:20] == [f"{s}_c0p2mm" for s in ["round", "hexagon", "triangle", "rectangle", "l_shape"]]
    assert mnet_calls == [("finished", False)] * 20
    assert all(ov.get("merge_fci") is True for ov in seen_overrides)
    assert all(ov.get("free_move_speed_m_s") == pytest.approx(0.25) for ov in seen_overrides)
    assert all(ov.get("free_joint_speed_rad_s") == pytest.approx(1.2) for ov in seen_overrides)


def test_submission_skips_and_parks_in_feeder_on_failure(tmp_path, monkeypatch):
    session = _make_session(tmp_path, clear_placeholders=True)
    submission.cmd_start(session, SimpleNamespace(fresh=False))

    mnet_calls = []
    parked = []

    def fake_extract(sess, args, probe_target, **kwargs):
        return {"ok": True, "peg": "hand", "out": tmp_path / "ext", "result": {"held": True}, "error": None}

    def fake_insert(sess, args, probe_target, **kwargs):
        d = tmp_path / f"ins_{args.hole}"
        d.mkdir(exist_ok=True)
        if args.hole == "hexagon_c3mm":
            return {"inserted": False, "stopped": None, "out": d, "summary": {"inserted": False, "attempts": []}}
        if args.hole.startswith("feeder_"):
            parked.append(args.hole)
        rel = {"hole": args.hole, "tip_pose": [float(v) for v in np.eye(4).reshape(-1)]}
        return {"inserted": True, "stopped": None, "out": d,
                "summary": {"inserted": True, "attempts": [{"method": "plunge", "ok": True, "inserted": True}],
                            "release": rel}}

    monkeypatch.setattr(extract, "run", fake_extract)
    monkeypatch.setattr(insert, "run", fake_insert)
    monkeypatch.setattr(insert, "launch_running", lambda cfg, s: False)
    monkeypatch.setattr(insert, "start_launch", lambda cfg, s: None)
    monkeypatch.setattr(insert, "stop_launch", lambda cfg, s: None)
    monkeypatch.setattr(submission, "mnet_trigger", lambda cfg, st, sub_cfg=None, disabled=False: (mnet_calls.append(st), (True, "ok"))[1])

    run_args = SimpleNamespace(
        max_inserts=5, no_board_correction=False, corner_in=None,
        no_mnet=False, allow_placeholders=False, dry_run=False,
    )
    submission.cmd_run(session, run_args, probe_target=None)

    state = submission.load_state(session)
    assert state["score"] == 4
    assert parked == ["feeder_hexagon"]
    assert state["pegs"]["hexagon"]["at"] == "feeder_hexagon"
    assert mnet_calls == ["finished", "skipped", "finished", "finished", "finished"]


def test_cli_parses_submission_subcommands():
    parser = cli.build_parser()
    for argv in (
        ["submission", "start", "--fresh"],
        ["submission", "run", "--dry-run", "--no-mnet"],
        ["submission", "status"],
        ["submission", "peg", "round", "--at", "feeder"],
        ["submission", "test-mnet", "--status", "skipped"],
    ):
        ns = parser.parse_args(argv)
        assert ns.command == "submission"


def test_merged_release_width_flag_in_lift(tmp_path, monkeypatch):
    cfg = Config.template()
    captured = []
    monkeypatch.setattr(insert, "robot_program",
                        lambda c, st, rd, prog, a: (captured.append((prog, a)), 0)[1])
    ok = insert.lift(cfg, cfg["insert"], tmp_path, 0.06, "lift_release", release_width_mm=24.5)
    assert ok is True
    prog, argv = captured[0]
    assert prog == "peg_search"
    assert "--release-width" in argv
    assert argv[argv.index("--release-width") + 1] == "0.02450"


def test_v3_grasp_gate_all_five_shapes_populated():
    cfg = Config.template()
    woff = cfg["extract"]["grasp_gate"]["width_off_mm"]
    for sh in ("round", "hexagon", "triangle", "rectangle", "l_shape"):
        assert sh in woff
        assert -1.0 < float(woff[sh]) < 0.0


def test_locate_soft_l1_resists_outlier_and_matches_config():
    from board_pipeline import eye_in_hand

    cfg = Config.template()
    eih = cfg["eye_in_hand"]
    assert eih["speed_scale"] == pytest.approx(0.5)
    assert eih["locate"]["views"] == 6
    assert eih["locate"]["robot_side_views"] == 2
    assert eih["locate"]["refine_frozen_bundle"] is True

    true_T = np.eye(4)
    true_T[:3, 3] = [0.5, 0.0, 0.05]
    outlier = true_T.copy()
    outlier[:3, 3] += [0.020, 0.0, 0.0]  # 20 mm outlier
    views = [true_T.copy() for _ in range(5)] + [outlier]
    fitted = eye_in_hand.fit_board_pose_soft_l1(views)
    mean = eye_in_hand.mean_transform(views)
    # soft_l1 must be dramatically closer to true_T than unweighted mean
    err_l1 = eye_in_hand.corner_distance_mm(fitted, true_T)
    err_mean = eye_in_hand.corner_distance_mm(mean, true_T)
    assert err_l1 < 0.5
    assert err_l1 < err_mean * 0.25
