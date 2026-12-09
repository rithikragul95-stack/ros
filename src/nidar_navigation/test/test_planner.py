"""Unit tests for Phase 4.1-4.3 occupancy grid, obstacle avoidance, and A* planning."""

import math
from types import SimpleNamespace

from nav_msgs.msg import OccupancyGrid
import numpy as np
import pytest
from sensor_msgs.msg import LaserScan

from nidar_navigation.navigator_node import (
    NavigatorNode,
    _a_star,
    _line_is_clear,
    _prune_path_los,
    analyze_laser_scan,
    apply_obstacle_safety,
    build_planning_grid,
    classify_occupancy_grid,
    grid_to_world,
    should_append_trajectory_point,
    validate_occupancy_grid,
    world_to_grid,
)


def _make_grid(width=20, height=20, res=0.1, ox=-1.0, oy=-1.0, fill=0):
    msg = OccupancyGrid()
    msg.header.frame_id = "map"
    msg.info.resolution = res
    msg.info.width = width
    msg.info.height = height
    msg.info.origin.position.x = ox
    msg.info.origin.position.y = oy
    msg.data = [fill] * (width * height)
    return msg


def test_occupancy_grid_validation_and_world_grid_conversion():
    assert not validate_occupancy_grid(None)[0]

    bad_frame = _make_grid()
    bad_frame.header.frame_id = "odom"
    assert not validate_occupancy_grid(bad_frame, expected_frame="map")[0]

    bad_len = _make_grid()
    bad_len.data = [0, 0, 0]
    assert not validate_occupancy_grid(bad_len)[0]

    bad_res = _make_grid(res=0.0)
    assert not validate_occupancy_grid(bad_res)[0]

    valid = _make_grid()
    assert validate_occupancy_grid(valid, last_rx_monotonic=10.0, now_monotonic=12.0, max_age_sec=5.0)[0]
    assert not validate_occupancy_grid(valid, last_rx_monotonic=10.0, now_monotonic=16.0, max_age_sec=5.0)[0]

    assert world_to_grid(-0.95, -0.95, -1.0, -1.0, 0.1, 20, 20) == (0, 0)
    assert world_to_grid(-1.05, -0.95, -1.0, -1.0, 0.1, 20, 20) is None
    assert world_to_grid(1.05, 0.0, -1.0, -1.0, 0.1, 20, 20) is None
    wx, wy = grid_to_world(5, 7, -1.0, -1.0, 0.1)
    assert wx == pytest.approx(-0.45)
    assert wy == pytest.approx(-0.25)


def test_classify_and_build_planning_grid_blocks_unknown_and_inflates_occupied():
    grid = _make_grid(width=10, height=10, res=0.1, ox=0.0, oy=0.0, fill=0)
    arr = np.asarray(grid.data, dtype=np.int8).reshape((10, 10))
    arr[5, 5] = 100
    arr[0, 0] = -1
    grid.data = arr.flatten().tolist()

    free, occupied, unknown = classify_occupancy_grid(grid)
    assert occupied[5, 5]
    assert unknown[0, 0]
    assert free[2, 2]

    blocked, inflated_occ = build_planning_grid(grid, inflation_radius_m=0.1, allow_unknown=False)
    assert inflated_occ[5, 6]
    assert blocked[0, 0]
    assert not blocked[2, 2]


def test_a_star_avoids_obstacle_and_prevents_diagonal_corner_cutting():
    grid = np.zeros((20, 20), dtype=bool)
    grid[5:15, 10] = True
    path = _a_star(grid, (4, 10), (16, 10))
    assert path is not None
    assert path[0] == (4, 10)
    assert path[-1] == (16, 10)
    assert all(not grid[y, x] for x, y in path)

    # Diagonal wall touching at (5,5) and (6,4) must block (5,4)->(6,5) diagonal step
    diag_wall = np.zeros((12, 12), dtype=bool)
    for k in range(12):
        diag_wall[k, 11 - k] = True
    assert _a_star(diag_wall, (2, 2), (9, 9)) is None

    pruned = _prune_path_los(grid, path)
    assert pruned[0] == (4, 10)
    assert pruned[-1] == (16, 10)
    assert all(_line_is_clear(grid, pruned[i], pruned[i + 1]) for i in range(len(pruned) - 1))


def test_laser_scan_obstacle_avoidance_emergency_stop_and_limits():
    scan = LaserScan()
    scan.angle_min = -math.pi
    scan.angle_increment = (2.0 * math.pi) / 360.0
    scan.range_min = 0.18
    scan.range_max = 12.0
    ranges = [5.0] * 360
    ranges[180] = 0.25  # directly ahead (+X) inside emergency stop (< 0.32m)
    ranges[90] = math.nan
    scan.ranges = ranges

    rx, _ry, min_obs, angle = analyze_laser_scan(scan, 0.45, 0.60, 0.35)
    assert min_obs == pytest.approx(0.25, abs=1e-4)
    assert angle == pytest.approx(0.0, abs=1e-2)
    assert rx < 0.0

    estop_cmd, e_stop, obs_near = apply_obstacle_safety(
        0.5, 0.1, 0.4, min_obs, angle, 0.45, 0.32, 0.60, 0.35, 0.80
    )
    assert e_stop and obs_near
    assert estop_cmd.linear.x == 0.0
    assert estop_cmd.linear.y == 0.0
    assert estop_cmd.angular.z == 0.0

    # At 0.40m (< 0.45m clearance, > 0.32m e-stop), forward component into obstacle is stripped,
    # lateral motion away/tangential is preserved and clamped.
    cautious_cmd, e_stop2, obs_near2 = apply_obstacle_safety(
        0.5, 0.8, 1.5, 0.40, 0.0, 0.45, 0.32, 0.60, 0.35, 0.80
    )
    assert not e_stop2 and obs_near2
    assert cautious_cmd.linear.x <= 1e-6
    assert cautious_cmd.linear.y == pytest.approx(0.35)
    assert cautious_cmd.angular.z == pytest.approx(0.80)


def test_navigator_detects_blocked_remaining_path_for_replanning():
    grid = _make_grid(width=20, height=20, res=0.1, ox=0.0, oy=0.0, fill=0)
    blocked = np.zeros((20, 20), dtype=bool)
    blocked[5, 10] = True
    harness = SimpleNamespace(_latest_map=grid)
    waypoints = [(0.25, 0.55), (1.05, 0.55), (1.55, 0.55)]
    assert NavigatorNode._remaining_path_is_blocked(harness, blocked, waypoints, 0)
    assert not NavigatorNode._remaining_path_is_blocked(harness, blocked, waypoints, 2)


def test_trajectory_recording_appends_on_takeoff_and_step_threshold():
    assert should_append_trajectory_point(None, 0.0, 0.0, 0.10)
    assert not should_append_trajectory_point((0.0, 0.0), 0.05, 0.05, 0.10)
    assert should_append_trajectory_point((0.0, 0.0), 0.12, 0.0, 0.10)
    assert not should_append_trajectory_point((0.0, 0.0), math.nan, 0.5, 0.10)
