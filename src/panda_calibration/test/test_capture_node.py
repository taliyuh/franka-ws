"""run_calibration_capture with the arm and the camera replaced: the dataset `pipeline calibrate` / `locate` read."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import yaml

from panda_calibration import capture_node
from panda_calibration.context import default_config_path, load_camera_specs, load_config

POSES = [[0.1 * i] * 7 for i in range(3)]


class FakeDriver:
    def __init__(self, *_):
        self.positions = None
        self.visited = []

    def wait_for_controller(self):
        return True

    wait_for_state = wait_for_controller

    def check_measured_tcp_frame(self, chain):
        return None

    def robot_mode_problem(self):
        return None

    def move_to(self, target, speed_scale):
        self.positions = np.asarray(target, float)
        self.visited.append(self.positions[0])
        return True, 0.0, ''

    @property
    def last_settled_state(self):
        return {'header_stamp_s': 1.0, 'received_monotonic_s': 1.0, 'q_rad': self.positions}

    def wait_for_joint_after(self, received, timeout):
        return self.last_settled_state, self.last_settled_state


class FakeStream:
    info = SimpleNamespace(header=SimpleNamespace(frame_id='rgb'), width=4, height=3, K=[1.0] * 9, D=[0.0] * 8,
                           P=[1.0] * 12, distortion_model='rational_polynomial')

    def grab_fresh_frame_record(self, *_):
        return {'header_stamp_s': 2.0, 'received_unix_s': 2.0, 'received_monotonic_s': 2.0, 'frame_id': 'rgb',
                'frames_discarded_after_gates': 3, 'image': np.zeros((3, 4, 3), np.uint8)}


class CaptureTest(unittest.TestCase):
    def test_every_pose_is_recorded_with_its_image(self):
        driver = FakeDriver()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(capture_node, 'ArmDriver', return_value=driver):
            listed = os.path.join(folder, 'poses_in.yaml')
            with open(listed, 'w', encoding='utf-8') as handle:
                yaml.safe_dump({'poses': [{'joints': q} for q in POSES]}, handle)
            args = SimpleNamespace(out=os.path.join(folder, 'out'), speed_scale=1.0, timeout_scale=1.0, no_ready=True)
            session = capture_node.CaptureSession(load_config(), args)
            session.streams['azure'] = FakeStream()
            chain = SimpleNamespace(fk=lambda q: np.eye(4))
            status = capture_node.run(session, chain, capture_node.load_joint_poses(listed), args)
            self.assertEqual(status, 0)
            self.assertEqual(driver.visited, [0.0, 0.1, 0.2])
            read = {}
            for name in ('poses', 'images', 'meta'):
                with open(os.path.join(args.out, name + '.yaml'), encoding='utf-8') as handle:
                    read[name] = yaml.safe_load(handle)
            self.assertEqual([p['measured_joints'] for p in read['poses']['poses']], POSES)
            self.assertEqual(read['meta']['cameras']['azure']['width'], 4)
            for entry in read['images']['poses']:
                self.assertTrue(os.path.exists(os.path.join(args.out, entry['cameras']['azure']['image'])))

    def test_the_azure_config_names_its_topics(self):
        self.assertEqual(set(load_camera_specs(default_config_path('cameras_azure.yaml'))['azure']),
                         {'image_topic', 'camera_info_topic'})


if __name__ == '__main__':
    unittest.main()
