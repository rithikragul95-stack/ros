# NIDAR ROS 2 (`nidar_ros`)

Autonomous indoor search-and-rescue drone stack built for **ROS 2 Lyrical (Ubuntu 26.04)**, **ArduPilot + MAVROS2**, **YDLIDAR G2**, **Caddx Ratel 2 (CVBS-to-USB)**, **Matek 3901-L0X**, **Thermal (MLX90640 / FLIR Lepton)**, and **Hailo-8 / 8L**.

## Hardware Profile

- **Flight Controller**: Pixhawk running ArduPilot Copter (`GUIDED` indoor non-GPS via [ardupilot_indoor_params.param](config/ardupilot_indoor_params.param))
- **2D LiDAR**: YDLIDAR G2 (`/scan`)
- **Optical Flow + Rangefinder**: Matek 3901-L0X on `SERIAL2` (`SERIAL2_PROTOCOL=32`, `SERIAL2_BAUD=115`, `FLOW_TYPE=7`, `FLOW_FXSCALER=-800`, `FLOW_FYSCALER=-800`, `RNGFND1_TYPE=32`)
- **RGB Camera**: Caddx Ratel 2 analog camera via CVBS-to-USB V4L2 capture (`/dev/video0`, PAL/NTSC deinterlacing)
- **Thermal Camera**: MLX90640 (I2C `0x33`) or FLIR Lepton
- **AI Accelerator**: Hailo-8 / Hailo-8L NPU (`yolov8n_survivor.hef`)
- **Battery**: 6S 10000mAh 25C LiPo (`21.6 V` warning/RTL, `20.7 V` critical land)

## Build (ROS 2 Lyrical / Ubuntu 26.04)

```bash
source /opt/ros/lyrical/setup.bash
cd nidar_ros
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

## Phase 11 Validation Stages

1. **Unit & Mock End-to-End Simulation**:
   ```bash
   colcon test
   colcon test-result --verbose
   ros2 launch nidar_bringup sim_mock.launch.py
   ```
   Monitor status and survivor records:
   ```bash
   ros2 topic echo /nidar/mission/status
   ros2 topic echo /nidar/survivors/confirmed
   ```
2. **ArduPilot SITL**:
   ```bash
   sim_vehicle.py -v ArduCopter --console --map
   ros2 launch nidar_bringup sitl_ardupilot.launch.py fcu_url:=udp://:14550@127.0.0.1:14555
   ros2 service call /nidar/mission/command nidar_interfaces/srv/MissionCommand "{command: 0}"
   ```
3. **Hardware-in-the-Loop (Props Off) & Controlled Flight**:
   - Load `config/ardupilot_indoor_params.param` onto Pixhawk.
   - Verify `/nidar/system/health` reports `all_ready: true` before arming.
   ```bash
   ros2 launch nidar_bringup full_mission.launch.py
   ```
