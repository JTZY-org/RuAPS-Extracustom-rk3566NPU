cmake_minimum_required(VERSION 3.15)

project(ExtracustomUserApp LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build" FORCE)

add_library(UserApp SHARED
    UserApp.cpp
    src/image/RgaProcessor.cpp
    src/npu/YoloEngine.cpp
    src/python/PythonEngine.cpp
    src/uwb/UwbMini5Parser.cpp
    src/uwb/UwbTrilaterator.cpp
    src/uwb/UwbManager.cpp
)

target_compile_features(UserApp PRIVATE cxx_std_17)
target_compile_options(UserApp PRIVATE -O3)

target_include_directories(UserApp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/librga/im2d_api
    ${CMAKE_CURRENT_SOURCE_DIR}/librga/include
)

# Cross-build against sysroot Python so we do not link host x86 libs.
# Prefer a sourced Poky environment; otherwise fall back to $HOME/build/pokysdk.
if(DEFINED ENV{OECORE_TARGET_SYSROOT} AND NOT "$ENV{OECORE_TARGET_SYSROOT}" STREQUAL "")
    set(_USERAPP_SYSROOT "$ENV{OECORE_TARGET_SYSROOT}")
else()
    set(_USERAPP_SYSROOT "$ENV{HOME}/build/pokysdk/sysroots/cortexa55-poky-linux")
endif()
set(Python3_INCLUDE_DIRS "${_USERAPP_SYSROOT}/usr/include/python3.13")
set(Python3_LIBRARIES "${_USERAPP_SYSROOT}/usr/lib/libpython3.13.so")
if(NOT EXISTS "${Python3_LIBRARIES}")
    message(FATAL_ERROR "Missing cross Python: ${Python3_LIBRARIES}. Source the Poky environment-setup first.")
endif()
target_include_directories(UserApp PRIVATE ${Python3_INCLUDE_DIRS})

set(RKNN_MODEL_ZOO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/Thirdparty/rknn_model_zoo")

set(TARGET_SOC "rk356x" CACHE STRING "Rockchip SoC" FORCE)

set(CMAKE_BUILD_TARGET buildroot CACHE STRING "RGA build target" FORCE)
set(RGA_SAMPLES_ENABLE OFF CACHE BOOL "RGA samples enable" FORCE)
add_subdirectory(librga)

add_subdirectory("${RKNN_MODEL_ZOO_ROOT}/3rdparty" userapp_rknn_3rdparty.out)
add_subdirectory("${RKNN_MODEL_ZOO_ROOT}/utils" userapp_rknn_utils.out)

add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/Thirdparty/yolo_npu" userapp_yolo_npu.out)
target_link_libraries(UserApp PRIVATE userapp_yolo_npu rga ${Python3_LIBRARIES})

target_compile_definitions(UserApp PRIVATE
    USERAPP_DEFAULT_YOLO_MODEL="/etc/rknn/yolov8n.rknn"
    USERAPP_DEFAULT_YOLO_LABELS="/etc/rknn/coco_80_labels_list.txt"
)

set_target_properties(UserApp PROPERTIES
    OUTPUT_NAME "UserApp"
    INSTALL_RPATH "$ORIGIN:$ORIGIN/Thirdparty/lib"
)

# Installation Rules
install(TARGETS UserApp DESTINATION lib)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/Thirdparty/lib/librknnrt.so" DESTINATION lib)
install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/Thirdparty/model/yolov8n.rknn"
    "${CMAKE_CURRENT_SOURCE_DIR}/Thirdparty/model/coco_80_labels_list.txt"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/user_app.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/protocol.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/action_supervisor.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/target_perception.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/flight_control.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/visual_tracker.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/telemetry_monitor.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/servo_controller.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/color_detector.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/box_mode.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/apm.pyi"
    "${CMAKE_CURRENT_SOURCE_DIR}/config/uwb_anchors.json"
    DESTINATION etc/rknn
)
install(PROGRAMS
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/ruapm_watchdog.sh"
    DESTINATION usr/bin
)

# CPack configuration
set(CPACK_GENERATOR "DEB")
set(CPACK_PACKAGE_NAME "extracustom-userapp")
set(CPACK_PACKAGE_VERSION "1.0.0")
set(CPACK_PACKAGE_CONTACT "support@extracustom.com")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Extracustom UserApp and NPU dependencies")
set(CPACK_DEBIAN_PACKAGE_MAINTAINER "Developer")
set(CPACK_DEBIAN_PACKAGE_ARCHITECTURE "${CMAKE_SYSTEM_PROCESSOR}")
set(CPACK_DEBIAN_FILE_NAME "DEB-DEFAULT")

# Ensure installation goes to /lib and /etc instead of /usr/lib and /usr/etc
set(CPACK_SET_DESTDIR ON)
set(CPACK_INSTALL_PREFIX "/")

include(CPack)

