"""Unit tests for nidar_mapping launch lifecycle config, occupancy grid, and map saving."""

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

from launch_ros.actions import LifecycleNode
from nav_msgs.msg import OccupancyGrid
from nidar_interfaces.srv import SaveMap
import numpy as np
from sensor_msgs.msg import LaserScan
import yaml

from nidar_mapping.mapping_manager_node import MappingManagerNode


def _load_mapping_launch():
    launch_path = Path(__file__).resolve().parents[1] / "launch" / "mapping.launch.py"
    spec = importlib.util.spec_from_file_location("mapping_launch", launch_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mapping_launch_configures_slam_toolbox_as_lifecycle_node():
    ld = _load_mapping_launch().generate_launch_description()
    lifecycle_nodes = [e for e in ld.entities if isinstance(e, LifecycleNode)]
    assert len(lifecycle_nodes) == 1
    assert lifecycle_nodes[0]._Node__package == "slam_toolbox"
    assert lifecycle_nodes[0]._Node__node_executable == "async_slam_toolbox_node"


def test_mapping_manager_saves_pgm_and_yaml(tmp_path):
    grid = OccupancyGrid()
    grid.info.resolution = 0.05
    grid.info.width = 4
    grid.info.height = 4
    grid.info.origin.position.x = -0.1
    grid.info.origin.position.y = -0.1
    grid.data = [
        100, 100, 100, 100,
        100, 0, 0, 100,
        100, 0, -1, 100,
        100, 100, 100, 100,
    ]

    harness = SimpleNamespace(
        _latest_map=grid,
        _maps_dir=tmp_path,
        get_logger=lambda: SimpleNamespace(info=lambda _msg: None),
    )
    req = SaveMap.Request()
    req.map_name = "unit_test_map"
    res = SaveMap.Response()
    MappingManagerNode._save_map_srv(harness, req, res)

    assert res.success
    yaml_path = Path(res.file_path)
    pgm_path = yaml_path.with_suffix(".pgm")
    assert yaml_path.is_file()
    assert pgm_path.is_file()

    meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert meta["image"] == "unit_test_map.pgm"
    assert meta["resolution"] == 0.05
    assert meta["origin"] == [-0.1, -0.1, 0.0]


def test_builtin_mapper_preserves_walls_and_ignores_inf_blind_sectors():
    node_harness = SimpleNamespace(
        _has_odom=True,
        _pose=(0.0, 0.0, 0.0),
        _origin_x=-5.0,
        _origin_y=-5.0,
        _res=0.05,
        _width_cells=200,
        _height_cells=200,
        _log_odds=np.zeros((200, 200), dtype=np.float32),
        _observed=np.zeros((200, 200), dtype=bool),
    )
    scan = LaserScan()
    scan.angle_min = -math.pi
    scan.angle_increment = (2.0 * math.pi) / 360.0
    scan.range_min = 0.18
    scan.range_max = 12.0
    # Wall at 2.0m for all beams except a blind sector masked as inf
    ranges = [2.0] * 360
    for idx in range(170, 190):
        ranges[idx] = math.inf
    scan.ranges = ranges

    for _ in range(3):
        MappingManagerNode._scan_cb(node_harness, scan)

    probs = 1.0 / (1.0 + np.exp(-node_harness._log_odds))
    # Wall cell at (+2.0, 0.0) -> gx=(2+5)/0.05=140, gy=100; angle=0 is idx=180 (masked inf!)
    # Check angle near pi/2 (idx=270, x=0.0, y=2.0 -> gx=100, gy=140) is occupied
    assert node_harness._observed[140, 100]
    assert probs[140, 100] >= 0.60
    # Interior free cell (x=0.0, y=1.0 -> gx=100, gy=120) is free
    assert node_harness._observed[120, 100]
    assert probs[120, 100] <= 0.40
    # Masked inf sector beyond 2.0m along +X (x=4.0, y=0.0 -> gx=180, gy=100) must stay unobserved
    assert not node_harness._observed[100, 180]
