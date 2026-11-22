cmake_minimum_required(VERSION 3.16)
project(directional_tracking LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(GTSAM 4.2 REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs video calib3d features2d flann)
find_package(yaml-cpp REQUIRED)

add_library(tracking_core src/geometry.cpp src/data.cpp src/frontend.cpp
  src/two_stage.cpp src/pnp_motion.cpp)
target_include_directories(tracking_core PUBLIC include)
target_link_libraries(tracking_core PUBLIC Eigen3::Eigen gtsam yaml-cpp::yaml-cpp ${OpenCV_LIBS})
# 与原工程一致：将 gtsam 所在目录加入 rpath-link
target_link_options(tracking_core PUBLIC "-Wl,-rpath-link,$<TARGET_FILE_DIR:gtsam>")
set(TRACKING_MOTION_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/bin/python" CACHE FILEPATH "Python with NumPy, SciPy and OpenCV for motion correction")
target_compile_definitions(tracking_core PRIVATE
  TRACKING_PYTHON="${TRACKING_MOTION_PYTHON}"
  TRACKING_PNP_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/tools/pnp_motion.py")
target_compile_options(tracking_core PRIVATE -Wall -Wextra -Wpedantic)
add_executable(tracking_cli apps/track.cpp)
target_link_libraries(tracking_cli PRIVATE tracking_core)
enable_testing()
foreach(name core frontend two_stage)
  add_executable(test_${name} tests/test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE tracking_core)
  add_test(NAME ${name} COMMAND test_${name})
endforeach()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME evaluate COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_evaluate.py)
add_test(NAME evaluate_window COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_evaluate_window.py)
add_test(NAME cli_help COMMAND tracking_cli --help)
