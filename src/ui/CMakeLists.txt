add_library(btg_ui STATIC
  about_dialog.cpp about_dialog.h app_info.h
  cache_dialog.cpp cache_dialog.h
  jobs.cpp jobs.h
  main_window.cpp main_window.h
  prompts.cpp prompts.h
  theme.cpp theme.h
  timeline.cpp timeline.h
  track_lane.cpp track_lane.h
)
target_include_directories(btg_ui PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(btg_ui PUBLIC btg_core Qt6::Widgets)
target_compile_definitions(btg_ui PUBLIC BTG_VERSION="${PROJECT_VERSION}" BTG_APP_ID="${BTG_APP_ID}")
# The license and notices go into the binary (shown in Help > About).
qt_add_resources(btg_ui notices PREFIX /btg BASE ${PROJECT_SOURCE_DIR}
  FILES ${PROJECT_SOURCE_DIR}/LICENSE ${PROJECT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(btg_ui PRIVATE -Wall -Wextra)
endif()
