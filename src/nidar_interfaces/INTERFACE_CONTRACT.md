# `nidar_interfaces` Canonical Contract

This document defines the coordinate frames, units, timestamps, confidence fields, and command semantics shared across all `nidar_ros` packages.

## 1. Coordinate Frames (REP-103 / REP-105)

| Frame ID | Convention | Usage |
| :--- | :--- | :--- |
| `map` | Right-handed ENU (`+X` East, `+Y` North, `+Z` Up) | SLAM map, `Survivor.map_position`, `NavigateTo.action`, `Explore.action` |
| `odom` | Right-handed ENU, continuous local drift frame | `Odometry` (`odom -> base_footprint`) |
| `base_footprint` | Ground projection (`z = 0`, `roll = pitch = 0`) | Planar robot base for 2D SLAM & navigation |
| `base_link` | Drone body frame (`+X` forward, `+Y` left, `+Z` up) | Velocity commands (`Twist`), `FlightState`, `SystemHealth` |
| `lidar_link` | 2D YDLIDAR G2 frame (`+X` forward, CCW scan) | `/scan` (`LaserScan`) |
| `camera_optical_frame` | Optical frame (`+Z` forward, `+X` right, `+Y` down) | `/nidar/camera/image_raw`, `Detection.msg` |
| `thermal_optical_frame` | Optical frame (`+Z` forward, `+X` right, `+Y` down) | `/nidar/thermal/temp_grid` (`ThermalFrame`) |
| `flow_rangefinder_link` | Downward-pointing Matek 3901-L0X frame | Rangefinder & optical flow measurements |

## 2. Units & Ranges

- **Positions / Distances / Altitudes**: meters (`m`)
- **Linear / Angular Velocities**: `m/s` and `rad/s`
- **Temperatures**: degrees Celsius (`°C`)
- **Battery**: Volts (`V`) and percentage `[0.0, 100.0]` (`%`). 6S 10000mAh 25C LiPo thresholds: `21.6 V` warning/RTL, `20.7 V` critical land.
- **Confidence Fields** (`Detection.*_confidence`, `Survivor.confidence`): normalized `[0.0, 1.0]`
- **Bounding Boxes** (`Detection.bbox_*`): integer pixels with `(0, 0)` at top-left of `camera_optical_frame` image.

## 3. Timestamp Rules

- All `header.stamp` and `builtin_interfaces/Time` values use the ROS node clock (`node.get_clock().now().to_msg()`).
- Perception outputs (`DetectionArray`, `Detection`) MUST copy the exact `header.stamp` of the input RGB `Image` so `nidar_survivor_localization` can resolve `tf2_ros` transforms accurately.

## 4. Command Semantics (`MissionCommand.srv`)

- `START = 0`: Start mission from `READY` (`READY -> TAKEOFF`).
- `PAUSE = 1`: Cancel active navigation and hover in place.
- `RESUME = 2`: Resume autonomous exploration from pause.
- `ABORT = 3`: Immediately abort search and land safely in place.
- `RETURN_HOME = 4`: Cancel search, navigate back to `map` origin `(0, 0)`, and land.
- `EMERGENCY_LAND = 5`: Immediate vertical descent and disarm.

