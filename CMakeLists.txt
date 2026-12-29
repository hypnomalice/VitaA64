# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.16)

option(VITAA64_HOST_ONLY "Build host-only VitaA64 library and tests without VitaSDK" OFF)
option(VITAA64_BUILD_TESTS "Build VitaA64 host unit tests" ON)

if(NOT VITAA64_HOST_ONLY AND DEFINED ENV{VITASDK} AND NOT DEFINED CMAKE_TOOLCHAIN_FILE)
    set(CMAKE_TOOLCHAIN_FILE "$ENV{VITASDK}/share/vita.toolchain.cmake" CACHE PATH "VitaSDK toolchain file")
endif()

project(VitaA64 VERSION 1.1.0 LANGUAGES C)

if(NOT VITAA64_HOST_ONLY AND NOT VITA)
    message(STATUS "VitaSDK toolchain not active; enabling VITAA64_HOST_ONLY=ON")
    set(VITAA64_HOST_ONLY ON CACHE BOOL "" FORCE)
endif()

set(VITAA64_SOURCES
    src/va64_arena.c
    src/va64_mem.c
    src/va64_prx.c
    src/va64_dispatch.c
    src/va64_thunks.c
)

add_library(VitaA64 STATIC ${VITAA64_SOURCES})
add_library(VitaA64::VitaA64 ALIAS VitaA64)

set_target_properties(VitaA64 PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
)

target_include_directories(VitaA64
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(VITAA64_HOST_ONLY)
    target_compile_definitions(VitaA64 PUBLIC VITAA64_HOST_ONLY=1)
    target_compile_options(VitaA64 PRIVATE -Wall -Wextra -Wpedantic -Wno-unused-parameter)
    target_link_libraries(VitaA64 PUBLIC m)
    set(VITAA64_PC_LIBS "-lm")
else()
    target_compile_options(VitaA64 PRIVATE
        -Wall -Wextra -Wno-unused-parameter
        -ffunction-sections -fdata-sections
        -mcpu=cortex-a9 -mtune=cortex-a9 -mfpu=neon -mfloat-abi=hard
        -fomit-frame-pointer -fno-math-errno -fno-trapping-math
    )
    target_link_libraries(VitaA64 PUBLIC
        m
        SceKernelThreadMgr_stub
        SceKernelModulemgr_stub
    )
    set(VITAA64_PC_LIBS "-lm -lSceKernelThreadMgr_stub -lSceKernelModulemgr_stub")
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS VitaA64
    EXPORT VitaA64Targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY include/vitaa64 DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT VitaA64Targets
    FILE VitaA64Targets.cmake
    NAMESPACE VitaA64::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VitaA64
)
configure_package_config_file(
    cmake/VitaA64Config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/VitaA64Config.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VitaA64
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/VitaA64ConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/VitaA64Config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/VitaA64ConfigVersion.cmake"
    cmake/VitaA64_Shards.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VitaA64
)
configure_file(
    cmake/vitaa64.pc.in
    "${CMAKE_CURRENT_BINARY_DIR}/vitaa64.pc"
    @ONLY
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/vitaa64.pc"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)
install(PROGRAMS
    tools/va64_shard_plan.py
    tools/va64_lift.py
    DESTINATION ${CMAKE_INSTALL_DATADIR}/vitaa64/tools
)

if(VITAA64_HOST_ONLY AND VITAA64_BUILD_TESTS)
    enable_testing()
    foreach(t test_va64_cpu test_va64_simd test_va64_arena test_va64_prx test_va64_thunks)
        add_executable(${t} tests/${t}.c)
        target_link_libraries(${t} PRIVATE VitaA64)
        target_compile_options(${t} PRIVATE -Wall -Wextra -Wno-unused-parameter)
        add_test(NAME ${t} COMMAND ${t})
    endforeach()
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(NAME test_va64_lift
                 COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_va64_lift.py")
    endif()
endif()
