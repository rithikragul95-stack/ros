# Gazebo Jetty G0 & G2 Verification Baseline

This document preserves the verified **G0 (Simulation Environment Validation)** and **G2 (NIDAR Quadrotor Model & Flight Physics)** baselines prior to **G1** and **G3–G7** integration.

## 1. Environment Versions & Host Setup (G0)

| Component | Verified Version / Location | Notes |
| :--- | :--- | :--- |
| OS | Ubuntu 26.04.1 (WSL2) | GLX/OpenGL 4.6 Mesa `llvmpipe` via `DISPLAY=:0`; run `gz sim -s -r` without `--headless-rendering` |
| ROS 2 | Lyrical (`/opt/ros/lyrical`) | `ros-lyrical-ros-gz` (`3.0.12`), `mavros`, `mavros_extras` |
| Gazebo | Jetty `10.7.0` | System `gz-sim10`, `gz-sensors10`, `sdformat 16.1.0` |
| ArduPilot SITL | `/home/yogesh/ardupilot/build/sitl/bin/arducopter` | ArduCopter `V4.8.0-dev` (`d221dac6ad`), built using `/home/yogesh/venv-ardupilot` (`empy==3.3.4`, `pexpect==4.9.0`, `pymavlink==2.4.50`) |
| `ardupilot_gazebo` | `/home/yogesh/ardupilot_gazebo/build` | Built for `GZ_VERSION=jetty` (`libArduPilotPlugin.so`, `libParachutePlugin.so`, `libCameraZoomPlugin.so`; `GstCameraPlugin` skipped as `gstreamer` dev headers are absent) |

## 2. G2 Drone Model Specification (`nidar_gazebo`)

- Model SDF: `src/nidar_gazebo/models/nidar_drone/model.sdf`
- Physical properties:
  - Total mass: `2.60 kg` (`base_link` `2.40 kg`, `imu_link` `0.02 kg`, `rotor_0..3` `4 × 0.045 kg`)
  - CoM offset: `(0, 0, -0.022) m` (underslung 6S 10000mAh LiPo battery)
  - `base_link` inertias: `ixx=0.030`, `iyy=0.034`, `izz=0.052 kg·m²`
  - Airframe & rotor geometry: `±0.16 m` X-frame arm offsets, `0.127 m` rotor radius, landing legs at `(±0.14, ±0.14)` down to `z = -0.145 m`
  - Propulsion & control: `gz-sim-lift-drag-system` (`2 × 4` blades, `area=0.0022 m²`, `cp=±0.095 m`, `cla=4.25`), `gz-sim-apply-joint-force-system`, `gz-sim-joint-state-publisher-system`, `ArduPilotPlugin` (`lock_step=1`, `no_time_sync=1`, `±800 rad/s`, `servo_min=1100`, `servo_max=1900`, `imuName=imu_link::imu_sensor`)
- SITL parameters: `src/nidar_gazebo/config/nidar_sitl_quad.parm` (`FRAME_CLASS=1`, `FRAME_TYPE=1`, `MOT_THST_HOVER=0.40`, `BATT_CAPACITY=10000`, `SIM_BATT_VOLTAGE=25.2`, `SR0_*` stream rates)

## 3. Preserved Test Results

### Unit Tests
- `pytest -v src/*/test/test_*.py`: **88 passed in 4.22s** across all 13 workspace test suites (`nidar_gazebo/test/test_nidar_drone_model.py`: 3 passed).

### Live G2 Flight Physics Test (`g2_flight_test.sdf` + `nidar_sitl_quad.parm` + `drone_physics_test.launch.py`)
- **Spawn & Connection**: `connected=true`, resting pose `[0.0, 0.0, 0.14] m`, actuator feedback on `rotor_0_joint`..`rotor_3_joint`
- **Arming**: `GUIDED`, `armed=true`
- **Takeoff & Steady Hover (`3.0 s`)**:
  - `mean_hover_z_m = 1.637 m` (`1.50 m` AGL climb above `0.14 m` gear height)
  - `hover_z_span_m = 0.02 m`
  - `max_tilt_deg = 0.06°`
  - Rotor speeds: `rotor_0 = +456.8`, `rotor_1 = +456.8`, `rotor_2 = -456.8`, `rotor_3 = -457.8 rad/s`
- **Translation**: `+0.6 m/s` command moved `0.0 -> 1.879 m` (`moved_dist_m = 1.879 m`)
- **Yaw**: `+0.6 rad/s` command rotated `0.0° -> 96.0°` (`delta_yaw_deg = 96.0°`)
- **Landing & Disarm**: `LAND` returned to `final_z_m = 0.14 m`, `disarmed = true`, rotors stopped (`0.0 rad/s`).
