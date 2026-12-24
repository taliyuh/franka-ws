"""Shared setup: locating config files, resolving package:// URIs, building the chain."""

from __future__ import annotations

import os

import yaml

from .kinematics import Chain

PACKAGE = 'panda_calibration'


def share_directory() -> str:
    """Installed share directory, falling back to the source tree."""
    try:
        import rospkg
        return rospkg.RosPack().get_path(PACKAGE)
    except Exception:  # not built / not sourced -- run straight from source
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve(path: str) -> str:
    """Resolve a ``package://pkg/rest`` URI (or return *path* unchanged)."""
    if not path.startswith('package://'):
        return path
    package, _, rest = path[len('package://'):].partition('/')
    if package == PACKAGE:
        return os.path.join(share_directory(), rest)
    import rospkg
    return os.path.join(rospkg.RosPack().get_path(package), rest)


def default_config_path(name: str) -> str:
    return os.path.join(share_directory(), 'config', name)


def load_config(path: str | None = None) -> dict:
    with open(path or default_config_path('calibration_hardware.yaml'), 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_camera_specs(path: str) -> dict:
    """``{name: {image_topic, camera_info_topic}}`` from a cameras yaml."""
    with open(path, 'r', encoding='utf-8') as handle:
        return yaml.safe_load(handle)['cameras']


def build_chain(config: dict, urdf_xml: str | None = None) -> Chain:
    """Chain from the live ``/robot_description`` parameter string, or by running
    xacro on the Panda description (offline solves, or when no robot launch is
    running)."""
    robot = config['robot']
    if urdf_xml:
        return Chain.from_urdf(urdf_xml, robot['base_link'], robot['tip_link'])
    return Chain.from_xacro(resolve(robot['xacro']), robot['base_link'], robot['tip_link'],
                            mappings=robot.get('xacro_mappings'))
