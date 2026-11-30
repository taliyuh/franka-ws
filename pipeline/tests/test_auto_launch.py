"""Commands start robot.launch themselves, and grasp / release use the libfranka hand (no launch needed)."""
import pytest

from board_pipeline import cli, insert, ros
from board_pipeline.config import Config, PipelineError


def test_ensure_launch_starts_it_when_nothing_answers(monkeypatch):
    cfg = Config.template()
    answers = iter([{}, {ros.MOTION_CONTROLLER: "running"}])
    started = []
    monkeypatch.setattr(ros, "controller_states", lambda c: next(answers))
    monkeypatch.setattr(insert, "launch_running", lambda c, s: False)
    monkeypatch.setattr(insert, "start_launch", lambda c, s: started.append(s["robot_launch"]))
    assert ros.ensure_launch(cfg) == {ros.MOTION_CONTROLLER: "running"}
    assert started and "robot.launch" in started[0]


def test_ensure_launch_leaves_a_running_one(monkeypatch):
    cfg = Config.template()
    monkeypatch.setattr(ros, "controller_states", lambda c: {ros.MOTION_CONTROLLER: "running"})
    monkeypatch.setattr(insert, "start_launch", lambda c, s: pytest.fail("started a second launch"))
    assert ros.ensure_launch(cfg)
    # launched but not answering: no second launch, check_robot_ready reports it
    monkeypatch.setattr(ros, "controller_states", lambda c: {})
    monkeypatch.setattr(insert, "launch_running", lambda c, s: True)
    with pytest.raises(PipelineError, match="no controller_manager answered"):
        ros.check_robot_ready(cfg)


def test_hand_width_parse():
    assert insert.hand_width_mm("width 12.34 mm (max 80 mm), grasped, temperature 30 C") == pytest.approx(12.34)
    assert insert.hand_width_mm("grasp failed") is None


@pytest.mark.parametrize("width, ok", [(0.2, False), (7.6, True), (9.5, False)])
def test_close_on_peg_accepts_up_to_cad_plus_1mm(monkeypatch, width, ok):
    cfg = Config.template()
    calls = []

    def fake_hand(c, s, *argv):
        calls.append(argv)
        return 0, f"width {width} mm (max 80 mm), grasped, temperature 30 C"

    monkeypatch.setattr(insert, "hand", fake_hand)
    if ok:
        assert cli.close_on_peg(cfg, "round") == pytest.approx(width)
    else:
        with pytest.raises(PipelineError):
            cli.close_on_peg(cfg, "round")
    assert calls[0][0] == "close" and float(calls[0][2]) == pytest.approx(0.0005)


def test_robot_session_is_in_the_workspace_and_old_session_configs_follow(tmp_path):
    """robot_session moved from ../rl_manip into pipeline/ (2026-11-30); session snapshots naming the old one use it."""
    cfg = Config.template()
    here = cfg.workspace / "pipeline" / "robot_session"
    assert (here / "docker-compose.yml").exists() and (here / "controller" / "peg_search.cpp").exists()
    s = insert.settings(cfg)
    for value in (s["robot_session"], "../rl_manip/robot_session", "../rl_manip/robot_session/"):
        try:
            path = insert.robot_session_dir(cfg, {**s, "robot_session": value})
        except PipelineError as error:  # build/ missing on a checkout that has not built it
            assert str(here) in str(error)
            continue
        assert path == here.resolve()
