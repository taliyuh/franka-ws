"""insert --no-release: the inserted peg stays held in the hole (no centre touches, release or lift)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from board_pipeline import insert  # noqa: E402
from board_pipeline.config import Config  # noqa: E402

def _tool():
    return SimpleNamespace(point=np.array([0.0, 0.0]), tip_offset=np.array([0.0, -0.017, 0.039]),
                           grasp_width_mm=8.0)


def _setup_session(tmp_path: Path, hole: str):
    session_dir = tmp_path / "session"
    (session_dir / "targets").mkdir(parents=True, exist_ok=True)
    board = np.eye(4)
    board[:3, 3] = [0.45, -0.0166, -0.019]
    target = session_dir / "targets" / f"{hole}.json"
    target.write_text(json.dumps({"T_base_board": board.tolist(), "board_surface_z_m": 0.025,
                                  "source": {"board_pose_sha256": "sha-n"}}))

    def probe_target(session, holes, name, tip_from, height_mm, turn, joint_correction=True):
        return _tool(), "CAD", target, ["--board-pose", "/franka_ws/x.json", "--offset", 0, 0, 0.006]

    cfg = Config(dict(Config.template().data))
    session = SimpleNamespace(cfg=cfg, path=session_dir, name="test_session")
    return cfg, session, probe_target


def test_insert_run_no_release(tmp_path, monkeypatch):
    cfg, session, probe_target = _setup_session(tmp_path, "round_c0p2mm")
    calls = []
    hand_opened = []
    lifted = []

    def fake_peg_search(c, s, out, argv):
        argv = list(map(str, argv))
        calls.append(argv)
        if argv[1] == "peck":
            (out / "peck.json").write_text(json.dumps({
                "ok": True, "stage": "done", "inserted": False, "board_measured": 0.006,
                "plane": {"point": [0.45, -0.0166, 0.006], "slope": [0.0, 0.0]},
                "touch_points": [[0.43, -0.0166, 0.006]],
                "first": {"xy": [0.45, -0.0166], "tip_z": 0.006, "result": "board"},
            }))
        elif argv[1] == "tilt-slide":
            res_name = Path(argv[argv.index("--result") + 1]).name
            (out / res_name).write_text(json.dumps({
                "ok": True, "stage": "done", "inserted": True, "outcomes": ["inserted"],
            }))
        return 0

    monkeypatch.setattr(insert, "peg_search", fake_peg_search)
    monkeypatch.setattr(insert, "launch_running", lambda c, s: False)
    monkeypatch.setattr(insert, "open_hand", lambda c, s, out, w: hand_opened.append(w) or True)
    monkeypatch.setattr(insert, "lift", lambda *a, **k: lifted.append(a) or True)
    monkeypatch.setattr(insert.ros, "controller_states", lambda c: {})
    monkeypatch.setattr(insert.ros, "container_path", lambda c, p: f"/c/{Path(p).name}")
    monkeypatch.setattr(insert.ros, "check_robot_ready", lambda c: None)
    monkeypatch.setattr(insert.ros, "rosrun", lambda *a, **k: None)

    args = SimpleNamespace(
        hole="round_c0p2mm", attempts=None, height=None, tip_from=None, turn=0.0,
        no_joint_correction=True, slide_dir=None, method="plunge",
        here=True, dry_run=False, no_board_correction=True, no_centre=False,
        touches="1", corner_in=None,
        no_release=True,
    )
    outcome = insert.run(session, args, probe_target, restart_launch=False)
    assert outcome["inserted"] is True
    assert outcome["summary"]["released"] is False
    assert hand_opened == []
    assert lifted == []

    tilt_calls = [a for a in calls if a[1] == "tilt-slide"]
    assert len(tilt_calls) == 1
    argv = tilt_calls[0]
    assert "--release-width" not in argv
