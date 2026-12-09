cmake_minimum_required(VERSION 3.16)
project(nidar_gazebo)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch models worlds
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest QUIET)
  if(ament_cmake_pytest_FOUND)
    ament_add_pytest_test(test_nidar_drone_model test/test_nidar_drone_model.py)
  endif()
endif()

ament_package()
