"""Structural and physics parameter tests for the nidar_drone SDF model."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import pytest


PKG_ROOT = Path(__file__).resolve().parents[1]
MODEL_SDF = PKG_ROOT / "models" / "nidar_drone" / "model.sdf"
SITL_PARM = PKG_ROOT / "config" / "nidar_sitl_quad.parm"


def test_nidar_drone_sdf_mass_co_m_and_inertia():
    tree = ET.parse(MODEL_SDF)
    root = tree.getroot()
    model = root.find("model")
    assert model is not None
    assert model.attrib["name"] == "nidar_drone"

    links = {link.attrib["name"]: link for link in model.findall("link")}
    assert "base_link" in links
    assert "imu_link" in links
    for i in range(4):
        assert f"rotor_{i}" in links

    total_mass = 0.0
    for link in links.values():
        m_el = link.find("inertial/mass")
        assert m_el is not None
        mass = float(m_el.text)
        assert mass > 0.0
        total_mass += mass
    assert total_mass == pytest.approx(2.60, abs=0.05)

    base_com = links["base_link"].find("inertial/pose").text.split()
    assert float(base_com[2]) < 0.0  # Underslung 6S LiPo shifts CoM slightly downward

    inertia = links["base_link"].find("inertial/inertia")
    for tag in ("ixx", "iyy", "izz"):
        assert float(inertia.find(tag).text) > 0.01


def test_nidar_drone_rotors_and_ardupilot_plugin():
    tree = ET.parse(MODEL_SDF)
    model = tree.getroot().find("model")
    assert model is not None

    joints = {j.attrib["name"]: j for j in model.findall("joint")}
    for i in range(4):
        jname = f"rotor_{i}_joint"
        assert jname in joints
        assert joints[jname].attrib["type"] == "revolute"

    plugins = model.findall("plugin")
    names = [p.attrib.get("name", "") for p in plugins]
    assert "gz::sim::systems::JointStatePublisher" in names
    assert names.count("gz::sim::systems::LiftDrag") == 8  # 2 blades x 4 rotors
    assert names.count("gz::sim::systems::ApplyJointForce") == 4
    assert "ArduPilotPlugin" in names

    ap = next(p for p in plugins if p.attrib.get("name") == "ArduPilotPlugin")
    assert ap.find("imuName").text == "imu_link::imu_sensor"
    controls = ap.findall("control")
    assert len(controls) == 4
    multipliers = [float(c.find("multiplier").text) for c in controls]
    # Channels 0,1 CCW (+); channels 2,3 CW (-)
    assert multipliers[0] > 0.0 and multipliers[1] > 0.0
    assert multipliers[2] < 0.0 and multipliers[3] < 0.0
    assert abs(multipliers[0]) == pytest.approx(abs(multipliers[2]))


def test_sitl_quad_parm_matches_model():
    txt = SITL_PARM.read_text(encoding="utf-8")
    kv = {}
    for line in txt.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        kv[parts[0]] = float(parts[1])

    assert kv["FRAME_CLASS"] == 1.0
    assert kv["FRAME_TYPE"] == 1.0
    assert kv["MOT_PWM_MIN"] == 1100.0
    assert kv["MOT_PWM_MAX"] == 1900.0
    assert 0.25 <= kv["MOT_THST_HOVER"] <= 0.55
    assert kv["BATT_CAPACITY"] == 10000.0
