# `nidar_interfaces` Topics, Services, Actions & QoS Policies

See [INTERFACE_CONTRACT.md](INTERFACE_CONTRACT.md) for canonical coordinate frames, units, timestamps, confidence bounds, and command semantics.

| Topic / Channel | Type | Publisher | Subscribers | QoS Profile |
| :--- | :--- | :--- | :--- | :--- |
| `/scan` | `sensor_msgs/LaserScan` | `nidar_lidar` | `nidar_state_estimation`, `nidar_mapping`, `nidar_navigation`, `nidar_survivor_localization` | `SensorDataQoS` (`BEST_EFFORT`, `VOLATILE`, depth `5`) |
| `/nidar/camera/image_raw` | `sensor_msgs/Image` | `nidar_camera` | `nidar_perception` | `SensorDataQoS` (`BEST_EFFORT`, `VOLATILE`, depth `3`) |
| `/nidar/camera/camera_info` | `sensor_msgs/CameraInfo` | `nidar_camera` | `nidar_survivor_localization` | `SensorDataQoS` (`BEST_EFFORT`, `VOLATILE`, depth `5`) |
| `/nidar/thermal/temp_grid` | `nidar_interfaces/ThermalFrame` | `nidar_thermal` | `nidar_perception` | `SensorDataQoS` (`BEST_EFFORT`, `VOLATILE`, depth `5`) |
| `/nidar/thermal/image_raw` | `sensor_msgs/Image` | `nidar_thermal` | `nidar_gcs_bridge` | `SensorDataQoS` (`BEST_EFFORT`, `VOLATILE`, depth `3`) |
| `/nidar/health/*` | `nidar_interfaces/ComponentHealth` | Drivers & Bridges | `nidar_bringup` | `RELIABLE`, `VOLATILE`, depth `10` |
| `/nidar/system/health` | `nidar_interfaces/SystemHealth` | `nidar_bringup` | `nidar_mission_manager`, `nidar_gcs_bridge` | `RELIABLE`, `VOLATILE`, depth `10` |
| `/nidar/flight/status` | `nidar_interfaces/FlightState` | `nidar_flight_bridge` | `nidar_mission_manager`, `nidar_bringup`, `nidar_gcs_bridge` | `RELIABLE`, `VOLATILE`, depth `10` |
| `/odom` | `nav_msgs/Odometry` | `nidar_state_estimation` | `nidar_mapping`, `nidar_navigation`, `nidar_exploration`, `nidar_mission_manager` | `RELIABLE`, `VOLATILE`, depth `10` |
| `/map` | `nav_msgs/OccupancyGrid` | `nidar_mapping` | `nidar_navigation`, `nidar_exploration`, `nidar_survivor_localization`, `nidar_gcs_bridge` | `RELIABLE`, `TRANSIENT_LOCAL`, depth `1` |
| `/nidar/perception/detections` | `nidar_interfaces/DetectionArray` | `nidar_perception` | `nidar_survivor_localization` | `RELIABLE`, `VOLATILE`, depth `10` |
| `/nidar/survivors/confirmed` | `nidar_interfaces/SurvivorArray` | `nidar_survivor_localization` | `nidar_mission_manager`, `nidar_exploration`, `nidar_gcs_bridge` | `RELIABLE`, `TRANSIENT_LOCAL`, depth `1` |
| `/nidar/survivors/markers` | `visualization_msgs/MarkerArray` | `nidar_survivor_localization` | `nidar_gcs_bridge`, RViz | `RELIABLE`, `TRANSIENT_LOCAL`, depth `1` |
| `/nidar/nav/cmd_vel` | `geometry_msgs/Twist` | `nidar_navigation` | `nidar_flight_bridge` | `RELIABLE`, `VOLATILE`, depth `5` |
| `/nidar/mission/status` | `nidar_interfaces/MissionStatus` | `nidar_mission_manager` | `nidar_gcs_bridge` | `RELIABLE`, `TRANSIENT_LOCAL`, depth `1` |

## Services & Actions

- `/nidar/mission/command` (`nidar_interfaces/srv/MissionCommand`)
- `/nidar/flight/takeoff` (`nidar_interfaces/srv/ArmAndTakeoff`)
- `/nidar/flight/land_rtl` (`nidar_interfaces/srv/LandOrRtl`)
- `/nidar/exploration/get_next_frontier` (`nidar_interfaces/srv/GetNextFrontier`)
- `/nidar/mapping/save_map` (`nidar_interfaces/srv/SaveMap`)
- `/nidar/exploration/explore` (`nidar_interfaces/action/Explore`)
- `/nidar/nav/navigate_to_goal` (`nidar_interfaces/action/NavigateTo`)
