cmake_minimum_required(VERSION 3.12)
project(object_detection_integration LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV 4.2 REQUIRED COMPONENTS core imgproc imgcodecs dnn)

add_executable(odi
  src/main.cpp
  src/detector.cpp
  src/similarity.cpp)

target_include_directories(odi PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(odi PRIVATE ${OpenCV_LIBS})

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(odi PRIVATE -Wall -Wextra -O2)
endif()
