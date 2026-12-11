cmake_minimum_required(VERSION 3.16)
project(nidar_gazebo)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS
  nidar_gazebo/gz_sensor_bridge_node.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config launch models worlds
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest QUIET)
  if(ament_cmake_pytest_FOUND)
    ament_add_pytest_test(test_nidar_drone_model test/test_nidar_drone_model.py)
    ament_add_pytest_test(test_nidar_rescue_arena test/test_nidar_rescue_arena.py)
    ament_add_pytest_test(test_gz_sensor_bridge test/test_gz_sensor_bridge.py)
    ament_add_pytest_test(test_g4_integration test/test_g4_integration.py)
    ament_add_pytest_test(test_g5_exploration test/test_g5_exploration.py)
    ament_add_pytest_test(test_g6_survivor_exploration test/test_g6_survivor_exploration.py)
    ament_add_pytest_test(test_g7_full_mission test/test_g7_full_mission.py)
  endif()
endif()

ament_package()
