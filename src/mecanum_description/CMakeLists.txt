cmake_minimum_required(VERSION 3.8)
project(mecanum_description)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  urdf
  config
  launch
  rviz
  worlds
  maps
  models
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/esp32_bridge.py
  scripts/lidar_scan_filter.py
  scripts/astra_object_detector.py
  scripts/astra_object_follower.py
  scripts/astra_person_tracker.py
  scripts/astra_dataset_collector.py
  scripts/local_yolo_labeler.py
  scripts/train_custom_yolo.py
  scripts/astra_yolo_object_tracker.py
  scripts/astra_box_arm_picker.py
  scripts/arm_control.py
  scripts/frontier_explorer.py
  scripts/find_pi5.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
