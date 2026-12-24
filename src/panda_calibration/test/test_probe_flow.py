"""probe_board with the arm replaced: the correction loop, the descent, the operator stop, --stay."""

import json
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import yaml

from panda_calibration import board_manipulation
from panda_calibration.board_manipulation import PROBE_ACTION, PROBE_ACTION_TYPE, BoardManipulation
from panda_calibration.kinematics import make_transform, pose_error, rotation_from_axis_angle

POSE = make_transform(rotation_from_axis_angle(np.array([1.0, 0.0, 0.0]), np.pi), [0.45, 0.0, 0.145])
Q = np.zeros(7)


def shifted(pose, millimetres):
    out = pose.copy()
    out[:3, 3] += np.asarray(millimetres, dtype=float) / 1000.0
    return out


class CorrectionLoopTest(unittest.TestCase):
    def test_a_settle_error_is_corrected_from_the_last_command(self):
        node = BoardManipulation.__new__(BoardManipulation)
        node.config = {'motion': {'max_cartesian_position_error_m': 0.0002,
                                  'max_cartesian_rotation_error_rad': 0.0008,
                                  'cartesian_correction_attempts': 3,
                                  'cartesian_correction_window_m': 0.003,
                                  'cartesian_correction_window_rad': 0.008}}
        node.args = SimpleNamespace(dry_run=False)
        node.kinematic_chain = None
        settled = [shifted(POSE, [-1.5, 0, -1]), POSE]
        node.driver = SimpleNamespace(last_measured_tcp_pose=None)

        def move_to(joints, speed_scale, cartesian_target, **_):
            node.driver.last_measured_tcp_pose = settled.pop(0)
            error, _ = pose_error(cartesian_target, node.driver.last_measured_tcp_pose)
            return error <= 0.0002, 0.0, '' if error <= 0.0002 else f'settled Cartesian error is {error}'

        node.driver.move_to = move_to
        node.solve_ik = mock.Mock(return_value=list(Q))
        node.move_cartesian_pose(POSE, 'panda_link0', 0.5)
        commands = [call.args[0][:3, 3] for call in node.solve_ik.call_args_list]
        np.testing.assert_allclose(commands, [POSE[:3, 3], shifted(POSE, [1.5, 0, 1])[:3, 3]])


class FakeNode:
    """A perfect arm: it settles exactly on every command."""

    def __init__(self, during_descent_step=None):
        self.pose = POSE.copy()
        self.heights = []
        self.during_descent_step = during_descent_step

    def wait_for_robot(self):
        return True

    def measured_tcp(self, base_frame):
        return self.pose.copy()

    def shutdown(self):
        pass

    def move_cartesian_pose(self, pose, frame_id, speed_scale, pose_validator=None):
        pose_validator(pose)
        self.pose = pose.copy()
        self.heights.append(round((pose[2, 3] - 0.1 - 0.025) * 1000, 6))   # the tip over the board, mm
        if len(self.heights) == 2 and self.during_descent_step:
            self.during_descent_step()


class ProbeMainTest(unittest.TestCase):
    def run_main(self, node, reply, *extra):
        with tempfile.TemporaryDirectory() as folder:
            board = os.path.join(folder, 'board.json')
            with open(board, 'w', encoding='utf-8') as handle:
                json.dump({'base_frame': 'panda_link0', 'T_base_board': make_transform(np.eye(3), [0.45, 0, 0]).tolist(),
                           'board_surface_z_m': 0.025}, handle)
            tool = os.path.join(folder, 'tool.yaml')
            with open(tool, 'w', encoding='utf-8') as handle:
                yaml.safe_dump({'probe': {'staging_z_m': None, 'approach_height_m': 0.02,
                                          'approach_speed_scale': 0.5, 'descent_speed_scale': 0.6,
                                          'descent_segment_m': 0.003, 'max_descent_m': 0.15,
                                          'tcp_orientation_board_rpy': [np.pi, 0.0, 0.0],
                                          'pen_tip_offset_tcp_m': [0.0, 0.0, 0.1]}}, handle)
            config = {'motion': {'action_type': PROBE_ACTION_TYPE, 'controller_action': PROBE_ACTION},
                      'robot': {'joint_names': []}}
            with mock.patch.object(board_manipulation, 'BoardManipulation', return_value=node), \
                    mock.patch.object(board_manipulation, 'load_config', return_value=config), \
                    mock.patch.object(board_manipulation, 'default_config_path', return_value='unused'), \
                    mock.patch.object(board_manipulation.rospy, 'init_node'), \
                    mock.patch.object(board_manipulation.rospy, 'signal_shutdown'), \
                    mock.patch('builtins.print'), \
                    mock.patch('builtins.input', side_effect=reply):
                return board_manipulation.main(['--board-pose', board, '--offset', '0', '0', '0',
                                                '--manipulation-config', tool, *extra])

    @staticmethod
    def nobody_stops(prompt=''):
        if prompt.startswith('Descending'):
            raise EOFError
        return ''

    def test_reaching_the_target_without_a_stop_retracts(self):
        node = FakeNode()
        self.assertEqual(self.run_main(node, self.nobody_stops), 1)
        self.assertEqual(node.heights, [20, 17, 14, 11, 8, 5, 2, 0, 20])

    def test_stay_holds_at_the_target(self):
        node = FakeNode()
        self.assertEqual(self.run_main(node, self.nobody_stops, '--stay', '--yes'), 0)
        self.assertEqual(node.heights, [20, 17, 14, 11, 8, 5, 2, 0])

    def test_an_operator_stop_holds_then_retracts(self):
        stepping, answered = threading.Event(), threading.Event()

        def reply(prompt=''):
            if prompt.startswith('Descending'):
                stepping.wait(10)   # Enter while the first step moves: stop after it
                answered.set()
            return ''

        def during_descent_step():
            stepping.set()
            answered.wait(10)
            time.sleep(0.05)   # let the reader thread set the stop

        node = FakeNode(during_descent_step)
        self.assertEqual(self.run_main(node, reply), 0)
        self.assertEqual(node.heights, [20, 17, 20])


if __name__ == '__main__':
    unittest.main()
