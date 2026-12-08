"""Unit tests for Phase 4.4 reachable frontier detection and selection."""

import time
from types import SimpleNamespace

from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
import numpy as np
import pytest

from nidar_exploration.frontier_explorer_node import (
    FrontierExplorerNode,
    compute_reachable_distances,
    validate_exploration_map,
)


def _make_two_room_map():
    # 40 x 40 grid at 0.1m resolution (4m x 4m):
    # Left room x in [2..18], right room x in [22..37] separated by wall at x=20
    # Top half y >= 20 is unknown (-1) in left room, plus an unreachable unknown pocket in right room.
    grid = np.full((40, 40), -1, dtype=np.int8)
    # Outer walls
    grid[0, :] = 100
    grid[-1, :] = 100
    grid[:, 0] = 100
    grid[:, -1] = 100
    # Dividing wall at x=20
    grid[:, 20] = 100
    # Explored free space in left room (y in 2..20, x in 2..19)
    grid[2:20, 2:20] = 0
    # Disconnected explored pocket in right room (y in 2..15, x in 22..37)
    grid[2:15, 22:37] = 0

    msg = OccupancyGrid()
    msg.header.frame_id = "map"
    msg.info.resolution = 0.1
    msg.info.width = 40
    msg.info.height = 40
    msg.info.origin.position.x = 0.0
    msg.info.origin.position.y = 0.0
    msg.data = grid.flatten().tolist()
    return msg


def test_frontier_explorer_ignores_unreachable_frontiers_and_snaps_to_free_cell():
    msg = _make_two_room_map()
    assert validate_exploration_map(msg)[0]

    harness = SimpleNamespace(
        _map_frame="map",
        _min_cells=4,
        _max_cluster_cells=30,
        _w_dist=1.0,
        _w_gain=0.15,
        _bl_radius=0.8,
        _clearance=0.25,
        _map_timeout=10.0,
        _latest_map=msg,
        _last_map_monotonic=time.monotonic(),
        _extract_frontiers=lambda px, py: FrontierExplorerNode._extract_frontiers(harness, px, py),
        _publish_markers=lambda _clusters: None,
        get_clock=lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(to_msg=lambda: SimpleNamespace(sec=0, nanosec=0))
        ),
    )

    # Drone is at (1.0, 1.0) in the left room; right room frontier (x > 2.2) is unreachable
    clusters, map_valid = FrontierExplorerNode._extract_frontiers(harness, 1.0, 1.0)
    assert map_valid
    assert len(clusters) == 1
    wx, wy, size, path_dist = clusters[0]
    assert wx < 2.0  # strictly in reachable left room
    assert wy == pytest.approx(1.95, abs=0.15)
    assert size >= 10
    assert path_dist > 0.5

    goal, _gsize, _rem, exhausted = FrontierExplorerNode._select_best_frontier(
        harness, 1.0, 1.0, []
    )
    assert goal is not None
    assert not exhausted
    assert goal.pose.position.x < 2.0

    # Blacklisting that frontier exhausts reachable exploration even though right room has unknown space
    bl = [Point(x=goal.pose.position.x, y=goal.pose.position.y, z=0.0)]
    goal2, _gsize2, _rem2, exhausted2 = FrontierExplorerNode._select_best_frontier(
        harness, 1.0, 1.0, bl
    )
    assert goal2 is None
    assert exhausted2


def test_compute_reachable_distances_respects_walls():
    free = np.ones((20, 20), dtype=bool)
    occupied = np.zeros((20, 20), dtype=bool)
    occupied[:, 10] = True
    dist = compute_reachable_distances(free, occupied, (0.5, 0.5), 0.0, 0.0, 0.1, 0.15)
    assert dist[5, 5] >= 0.0
    assert dist[5, 15] < 0.0
