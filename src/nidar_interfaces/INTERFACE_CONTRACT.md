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
- `FlightState.rangefinder_stamp` is copied from the latest rangefinder measurement. `rangefinder_sequence` identifies each accepted measurement; `rangefinder_age_sec` and `battery_age_sec` are monotonic receipt ages, with `-1` meaning unknown.

## 4. Flight telemetry validity

- `FlightState.altitude_m` is safety evidence only when `altitude_valid` is true. The bridge only marks rangefinder-derived altitude valid when the configured physical mounting has been checked and the vehicle is within the configured tilt limit; it projects slant range by the measured attitude. The default hardware configuration leaves this disabled.
- `rangefinder_ok` indicates a fresh, valid measurement, not that the sensor's mounting geometry makes it a vertical AGL measurement. Landing/takeoff evidence also requires `altitude_valid`, a fresh age, and a new `rangefinder_sequence`.
- `battery_valid` is false when battery telemetry is absent, invalid, or stale. Consumers must not treat retained voltage/percentage fields as current when it is false.
- The MAVROS state heartbeat does not establish radio or EKF health. Until genuine health sources are connected, `radio_health_known` and `ekf_health_known` are false and `radio_ok` / `ekf_ok` must not be interpreted as healthy.

## 5. Command Semantics (`MissionCommand.srv`)

- `START = 0`: Accepted only with fresh connected/disarmed FCU telemetry, fresh battery data above the configured takeoff reserve, and validated near-ground altitude data.
- `PAUSE = 1`: Accepted only while exploring; cancel active navigation and hold position.
- `RESUME = 2`: Accepted only when exploration is paused.
- `ABORT = 3`: Accepted during takeoff, exploration, inspection, or return-home; end search and land in place.
- `RETURN_HOME = 4`: Accepted during exploration, inspection, or return-home; navigate to `map` origin `(0, 0)` and land.
- `EMERGENCY_LAND = 5`: Accepted only with fresh connected/armed FCU telemetry in a flight or recovery state; request FCU LAND mode. Do not disarm from ROS.

`ArmAndTakeoff.srv` success means GUIDED and armed state were verified and the FCU
accepted the takeoff command; the mission manager must verify altitude completion
from several distinct, fresh rangefinder measurements and fresh odometry.
`LandOrRtl.srv` success means the requested mode was confirmed by FCU state; it
does not mean landing is complete. `MissionStatus.mission_outcome` reports the
mission result independently from `flight_safety_state`, which remains
`UNCONFIRMED` when flight telemetry is lost. After telemetry returns, recovery
first inspects FCU mode and armed state; it does not blindly repeat LAND requests.
`MissionStatus.landing_stage` reports request, mode, descent, ground, disarm,
completion, or failure progress. Landing completion requires distinct fresh
rangefinder samples near ground while the FCU is disarmed. ROS does not issue a
disarm command.

