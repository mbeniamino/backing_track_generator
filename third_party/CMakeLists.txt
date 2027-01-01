# Eigen (MPL-2.0): header-only, the subset demucs.cpp needs. EIGEN_MPL2_ONLY
# makes any use of non-MPL2 parts of Eigen a compile error.
add_library(btg_eigen INTERFACE)
target_include_directories(btg_eigen SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/eigen)
target_compile_definitions(btg_eigen INTERFACE EIGEN_MPL2_ONLY)

# demucs.cpp (MIT), modified: see demucs_cpp/README.md.
add_library(btg_demucs STATIC
  demucs_cpp/src/conv.cpp
  demucs_cpp/src/crosstransformer.cpp
  demucs_cpp/src/dsp.cpp
  demucs_cpp/src/encdec.cpp
  demucs_cpp/src/layers.cpp
  demucs_cpp/src/model_apply.cpp
  demucs_cpp/src/model_inference.cpp
  demucs_cpp/src/model_load.cpp
  demucs_cpp/src/team.cpp
)
target_include_directories(btg_demucs PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/demucs_cpp/src)
target_link_libraries(btg_demucs PUBLIC btg_eigen PRIVATE Threads::Threads)
set_target_properties(btg_demucs PROPERTIES POSITION_INDEPENDENT_CODE ON)
# Upstream's release flags minus -march=native (see BTG_NATIVE) and -Ofast's
# unsafe parts: the inference is the hot path, even in debug builds.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(btg_demucs PRIVATE
    -O3 -fno-math-errno -freciprocal-math -fno-signed-zeros -fno-trapping-math)
endif()
# Eigen's bounds checks only in debug builds (they slow the inference down a lot).
target_compile_definitions(btg_demucs PRIVATE $<$<NOT:$<CONFIG:Debug>>:NDEBUG>)
# The segments' weighted outputs are added into the result in whatever order
# the workers finish. That is order-independent only without fused multiply-add
# (fma(b, y, fma(a, x, 0)) != fma(a, x, fma(b, y, 0))), so no contraction here:
# results don't depend on the number of threads.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(demucs_cpp/src/model_apply.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
