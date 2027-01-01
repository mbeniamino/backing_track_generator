cmake_minimum_required(VERSION 3.21)

project(backing_track_generator VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_AUTOMOC ON)

# Application id (reverse DNS): names the .desktop, icon and AppStream files.
set(BTG_APP_ID eu.beniamino.benjisbtg)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Target CPU (-march). Default "x86-64-v3" (AVX2/FMA: ~20 % faster separation;
# runs on x86 CPUs since ~2013-2015, not on CPUs without AVX2). "native": this
# machine only. Empty: the compiler's default (baseline x86-64, runs everywhere). Applied to the
# whole project: Eigen code compiled with different flags must not be mixed.
set(BTG_ARCH "x86-64-v3" CACHE STRING "Target CPU for -march (empty: compiler default)")
option(BTG_BUILD_TESTS "Build the tests" ON)
option(BTG_INSTALL_TOOLS "Install the command-line tools (btg-separate, btg-beats, btg-play)" OFF)
if(UNIX AND NOT APPLE)
  set(btg_desktop_default ON)
else()
  set(btg_desktop_default OFF)
endif()
option(BTG_DESKTOP_INTEGRATION "Install a .desktop entry and icons" ${btg_desktop_default})

find_package(Qt6 6.5 REQUIRED COMPONENTS Core Network Widgets)
include(GNUInstallDirs)
find_package(PkgConfig REQUIRED)
pkg_check_modules(SNDFILE REQUIRED IMPORTED_TARGET sndfile)
pkg_check_modules(PORTAUDIO REQUIRED IMPORTED_TARGET portaudio-2.0)
find_package(Threads REQUIRED)

# The live app: needs PipeWire, LV2 (lilv) and X11 (plugin windows); Linux only.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  pkg_check_modules(PIPEWIRE IMPORTED_TARGET libpipewire-0.3>=1.0)
  pkg_check_modules(LILV IMPORTED_TARGET lilv-0>=0.24 lv2>=1.18)
  pkg_check_modules(X11 IMPORTED_TARGET x11)
endif()
if(PIPEWIRE_FOUND AND LILV_FOUND AND X11_FOUND)
  set(btg_live_default ON)
else()
  set(btg_live_default OFF)
endif()
option(BTG_BUILD_LIVE "Build the live app (Linux: needs PipeWire, lilv and X11)" ${btg_live_default})
if(BTG_BUILD_LIVE AND NOT btg_live_default)
  message(FATAL_ERROR "BTG_BUILD_LIVE needs Linux and the development files of libpipewire-0.3, lilv, lv2 and x11.")
endif()

if(BTG_ARCH)
  add_compile_options(-march=${BTG_ARCH})
endif()

add_subdirectory(third_party)
add_subdirectory(src/core)
add_subdirectory(src/ui)
if(BTG_BUILD_LIVE)
  add_subdirectory(src/live)
endif()
add_subdirectory(src/app)
add_subdirectory(tools)

if(BTG_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
