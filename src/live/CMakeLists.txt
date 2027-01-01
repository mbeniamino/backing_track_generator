# The live app (Linux only): everything but its main().
add_library(btg_live STATIC
  effect.h ring.h
  live_window.cpp live_window.h
  lv2_host.cpp lv2_host.h
  plugin_window.cpp plugin_window.h
  pw_audio.cpp pw_audio.h
  song_pipeline.cpp song_pipeline.h
)
target_include_directories(btg_live PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(btg_live PUBLIC btg_ui
  PRIVATE PkgConfig::PIPEWIRE PkgConfig::LILV PkgConfig::X11 Threads::Threads ${CMAKE_DL_LIBS})
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(btg_live PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
endif()
