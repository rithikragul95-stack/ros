"""Deterministic 2D indoor disaster arena geometry for end-to-end mock simulation."""

import math
from typing import List, Tuple

# Line segments (x1, y1, x2, y2) defining outer walls, interior partitions, and obstacles.
# Arena covers x in [-6.0, 6.0], y in [-5.0, 5.0] with drone origin at (0.0, 0.0).
ARENA_SEGMENTS: List[Tuple[float, float, float, float]] = [
    # Outer boundary (12m x 10m)
    (-6.0, -5.0, 6.0, -5.0),
    (6.0, -5.0, 6.0, 5.0),
    (6.0, 5.0, -6.0, 5.0),
    (-6.0, 5.0, -6.0, -5.0),
    # North-West room partition with doorway
    (-1.5, 5.0, -1.5, 2.2),
    (-1.5, 1.0, -6.0, 1.0),
    # North-East room partition with doorway
    (1.8, 5.0, 1.8, 2.4),
    (1.8, 1.2, 6.0, 1.2),
    # South-West room partition with doorway
    (-1.8, -5.0, -1.8, -2.2),
    (-1.8, -1.0, -6.0, -1.0),
    # South-East room partition with doorway
    (1.8, -5.0, 1.8, -2.2),
    (3.2, -1.2, 6.0, -1.2),
    # Interior pillar / rubble obstacles (small squares)
    (-0.6, 2.4, -0.2, 2.4),
    (-0.2, 2.4, -0.2, 2.8),
    (-0.2, 2.8, -0.6, 2.8),
    (-0.6, 2.8, -0.6, 2.4),
    (3.2, 2.4, 3.7, 2.4),
    (3.7, 2.4, 3.7, 2.9),
    (3.7, 2.9, 3.2, 2.9),
    (3.2, 2.9, 3.2, 2.4),
]

# Six mock survivors placed across rooms/corridors
MOCK_SURVIVORS: List[Tuple[float, float]] = [
    (0.8, 3.8),    # North corridor
    (-4.2, 3.2),   # North-West room
    (4.6, 3.4),    # North-East room
    (-4.0, -3.2),  # South-West room
    (4.2, -3.4),   # South-East room
    (0.0, -3.8),   # South corridor
]


def ray_segment_intersection(
    ox: float, oy: float, dx: float, dy: float, seg: Tuple[float, float, float, float]
) -> float:
    """Return distance along unit ray (ox, oy) + t*(dx, dy) to segment, or inf if no hit."""
    x1, y1, x2, y2 = seg
    vx = x2 - x1
    vy = y2 - y1
    denom = dx * vy - dy * vx
    if abs(denom) < 1e-9:
        return math.inf
    wx = x1 - ox
    wy = y1 - oy
    t = (wx * vy - wy * vx) / denom
    u = (wx * dy - wy * dx) / denom
    if t >= 0.0 and 0.0 <= u <= 1.0:
        return t
    return math.inf


def raycast_2d(ox: float, oy: float, angle: float, max_range: float) -> float:
    """Cast a single 2D ray against ARENA_SEGMENTS."""
    dx = math.cos(angle)
    dy = math.sin(angle)
    best = max_range
    for seg in ARENA_SEGMENTS:
        dist = ray_segment_intersection(ox, oy, dx, dy, seg)
        if dist < best:
            best = dist
    return best


def has_line_of_sight(x1: float, y1: float, x2: float, y2: float) -> bool:
    """Check whether segment (x1,y1)->(x2,y2) is clear of ARENA_SEGMENTS."""
    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return True
    hit = raycast_2d(x1, y1, math.atan2(dy, dx), dist)
    return hit >= (dist - 0.05)

