"""Structural, collision, clearance, and survivor tests for G1 nidar_rescue_arena.sdf."""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET


PKG_ROOT = Path(__file__).resolve().parents[1]
WORLD_SDF = PKG_ROOT / "worlds" / "nidar_rescue_arena.sdf"
MODELS_DIR = PKG_ROOT / "models"


def _parse_pose(text: str) -> tuple[float, float, float, float, float, float]:
    vals = [float(v) for v in text.split()]
    while len(vals) < 6:
        vals.append(0.0)
    return tuple(vals[:6])  # type: ignore[return-value]


def _box_aabb_xy(cx: float, cy: float, sx: float, sy: float, yaw: float):
    hx, hy = sx * 0.5, sy * 0.5
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    rx = hx * c + hy * s
    ry = hx * s + hy * c
    return (cx - rx, cx + rx, cy - ry, cy + ry)


def _point_to_box_dist_xy(px: float, py: float, aabb: tuple[float, float, float, float]) -> float:
    xmin, xmax, ymin, ymax = aabb
    dx = max(xmin - px, 0.0, px - xmax)
    dy = max(ymin - py, 0.0, py - ymax)
    return math.hypot(dx, dy)


def test_g1_modular_models_have_collision_and_visuals():
    for model_name in ("wall", "doorway", "survivor"):
        cfg = MODELS_DIR / model_name / "model.config"
        sdf = MODELS_DIR / model_name / "model.sdf"
        assert cfg.is_file()
        assert sdf.is_file()
        model = ET.parse(sdf).getroot().find("model")
        assert model is not None
        assert model.attrib["name"] == model_name
        links = model.findall("link")
        assert len(links) >= 1
        cols = [c for link in links for c in link.findall("collision")]
        vis = [v for link in links for v in link.findall("visual")]
        assert len(cols) >= 1
        assert len(vis) >= 1


def test_doorway_clearances_exceed_drone_envelope():
    door_sdf = MODELS_DIR / "doorway" / "model.sdf"
    link = ET.parse(door_sdf).getroot().find("model/link")
    assert link is not None
    cols = {c.attrib["name"]: c for c in link.findall("collision")}

    jamb_l_pose = _parse_pose(cols["jamb_left_collision"].find("pose").text)
    jamb_l_size = [float(v) for v in cols["jamb_left_collision"].find("geometry/box/size").text.split()]
    jamb_r_pose = _parse_pose(cols["jamb_right_collision"].find("pose").text)
    jamb_r_size = [float(v) for v in cols["jamb_right_collision"].find("geometry/box/size").text.split()]
    lintel_pose = _parse_pose(cols["lintel_collision"].find("pose").text)
    lintel_size = [float(v) for v in cols["lintel_collision"].find("geometry/box/size").text.split()]

    clear_width = (jamb_l_pose[1] - jamb_l_size[1] * 0.5) - (jamb_r_pose[1] + jamb_r_size[1] * 0.5)
    clear_height = lintel_pose[2] - lintel_size[2] * 0.5

    # Drone diameter ~0.70 m (robot_radius 0.38 m); doorway must provide comfortable clearance
    assert clear_width >= 1.15
    assert clear_height >= 2.19


def test_arena_world_layout_spawn_clearance_and_survivors():
    root = ET.parse(WORLD_SDF).getroot()
    world = root.find("world")
    assert world is not None
    assert world.attrib["name"] == "nidar_rescue_arena"

    # Floor collision exists
    floor = next(m for m in world.findall("model") if m.attrib["name"] == "arena_floor")
    assert floor.find("link/collision") is not None

    # Walls & rubble collision boxes
    walls_model = next(m for m in world.findall("model") if m.attrib["name"] == "arena_walls")
    wall_cols = walls_model.findall("link/collision")
    assert len(wall_cols) >= 14

    aabbs = []
    for col in wall_cols:
        pose = _parse_pose(col.find("pose").text)
        size = [float(v) for v in col.find("geometry/box/size").text.split()]
        aabbs.append(_box_aabb_xy(pose[0], pose[1], size[0], size[1], pose[5]))

    includes = {inc.find("name").text: inc for inc in world.findall("include") if inc.find("name") is not None}
    assert "nidar_drone" in includes
    drone_pose = _parse_pose(includes["nidar_drone"].find("pose").text)
    assert drone_pose[:2] == (0.0, 0.0)
    assert drone_pose[2] >= 0.14

    # Verify drone spawn has > 0.80 m clearance from every wall/rubble block
    min_drone_wall_clear = min(_point_to_box_dist_xy(drone_pose[0], drone_pose[1], box) for box in aabbs)
    assert min_drone_wall_clear >= 0.80

    # Verify all 4 doorways & 6 survivors are present and survivors are clear of walls
    for dname in ("doorway_nw", "doorway_ne", "doorway_sw", "doorway_se"):
        assert dname in includes

    expected_survivors = {
        "survivor_01": (0.8, 3.8),
        "survivor_02": (-4.2, 3.2),
        "survivor_03": (4.6, 3.4),
        "survivor_04": (-4.0, -3.2),
        "survivor_05": (4.2, -3.4),
        "survivor_06": (0.0, -3.8),
    }
    for sname, (ex, ey) in expected_survivors.items():
        assert sname in includes
        spose = _parse_pose(includes[sname].find("pose").text)
        assert math.hypot(spose[0] - ex, spose[1] - ey) < 1e-4
        assert -6.0 < spose[0] < 6.0 and -5.0 < spose[1] < 5.0
        min_wall_dist = min(_point_to_box_dist_xy(spose[0], spose[1], box) for box in aabbs)
        assert min_wall_dist >= 0.35
