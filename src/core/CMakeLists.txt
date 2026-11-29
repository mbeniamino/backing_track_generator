add_library(btg_core STATIC
  audio.h
  audio_io.cpp audio_io.h
  beat_this.cpp beat_this.h
  beats.cpp beats.h
  cache.cpp cache.h
  engine.cpp engine.h
  errors.h
  model_files.cpp model_files.h
  fsutil.cpp fsutil.h
  paths.cpp paths.h
  peaks.cpp peaks.h
  project.cpp project.h
  realtime.cpp realtime.h
  render.cpp render.h
  resample.cpp resample.h
  safetensors.cpp safetensors.h
  separation.cpp separation.h
  settings.cpp settings.h
  stem_cache.cpp stem_cache.h
  stretch.cpp stretch.h
  threadpool.h
  timefmt.cpp timefmt.h
  torch_checkpoint.cpp torch_checkpoint.h
  track.h
  transpose.cpp transpose.h
)
target_include_directories(btg_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(btg_core
  PUBLIC Qt6::Core Qt6::Network
  PRIVATE btg_demucs PkgConfig::SNDFILE PkgConfig::PORTAUDIO Threads::Threads)
target_compile_definitions(btg_core PUBLIC QT_NO_KEYWORDS QT_NO_CAST_FROM_ASCII)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(btg_core PRIVATE -Wall -Wextra)
endif()
# The beat detection network is the hot path even in debug builds (as demucs.cpp).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(beat_this.cpp PROPERTIES COMPILE_OPTIONS
    "-O3;-fno-math-errno;-fno-trapping-math;$<$<NOT:$<CONFIG:Debug>>:-DNDEBUG>")
endif()
