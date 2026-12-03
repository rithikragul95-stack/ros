"""Unit tests for nidar_navigation A* global planner."""

import numpy as np

from nidar_navigation.navigator_node import _a_star


def test_a_star_avoids_obstacle():
    grid = np.zeros((20, 20), dtype=bool)
    grid[5:15, 10] = True
    path = _a_star(grid, (4, 10), (16, 10))
    assert path is not None
    assert path[0] == (4, 10)
    assert path[-1] == (16, 10)
    assert all(not grid[y, x] for x, y in path)

