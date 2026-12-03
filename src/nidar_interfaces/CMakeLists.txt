cmake_minimum_required(VERSION 3.16)
project(nidar_interfaces)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ComponentHealth.msg"
  "msg/SystemHealth.msg"
  "msg/FlightState.msg"
  "msg/ThermalFrame.msg"
  "msg/Detection.msg"
  "msg/DetectionArray.msg"
  "msg/Survivor.msg"
  "msg/SurvivorArray.msg"
  "msg/MissionStatus.msg"
  "srv/ArmAndTakeoff.srv"
  "srv/LandOrRtl.srv"
  "srv/GetNextFrontier.srv"
  "srv/MissionCommand.srv"
  "srv/SaveMap.srv"
  "action/Explore.action"
  "action/NavigateTo.action"
  DEPENDENCIES builtin_interfaces geometry_msgs std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
