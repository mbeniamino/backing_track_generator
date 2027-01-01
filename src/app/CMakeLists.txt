# WIN32: a windowed program (no console) on Windows.
add_executable(backing-track-generator WIN32 main.cpp)
# A clear message instead of a crash on CPUs below the build's target level.
if(BTG_ARCH MATCHES "^x86-64-v[234]$")
  target_sources(backing-track-generator PRIVATE cpu_check.cpp)
  set_source_files_properties(cpu_check.cpp PROPERTIES
    COMPILE_OPTIONS -march=x86-64
    COMPILE_DEFINITIONS BTG_REQUIRED_ARCH="${BTG_ARCH}")
  if(WIN32)
    target_link_libraries(backing-track-generator PRIVATE user32) # its message box
  endif()
endif()
target_link_libraries(backing-track-generator PRIVATE btg_ui)
install(TARGETS backing-track-generator)

if(BTG_BUILD_LIVE)
  add_executable(backing-track-live live_main.cpp)
  if(BTG_ARCH MATCHES "^x86-64-v[234]$")
    target_sources(backing-track-live PRIVATE cpu_check.cpp) # properties set above
  endif()
  target_link_libraries(backing-track-live PRIVATE btg_live)
  install(TARGETS backing-track-live)
endif()

add_executable(btg-make-icons make_icons.cpp)
target_link_libraries(btg-make-icons PRIVATE btg_ui)

# Windows: the icon of the .exe (Explorer, taskbar, shortcuts) and its version
# information, from a resource script; the .ico is drawn at build time.
if(WIN32)
  set(app_ico ${CMAKE_CURRENT_BINARY_DIR}/app.ico)
  add_custom_command(OUTPUT ${app_ico}
    COMMAND btg-make-icons --ico ${app_ico}
    DEPENDS btg-make-icons
    COMMENT "Drawing the Windows icon")
  configure_file(app.rc.in ${CMAKE_CURRENT_BINARY_DIR}/app.rc @ONLY)
  target_sources(backing-track-generator PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/app.rc)
  set_source_files_properties(${CMAKE_CURRENT_BINARY_DIR}/app.rc PROPERTIES OBJECT_DEPENDS ${app_ico})
  install(FILES ${app_ico} DESTINATION .)
endif()
install(FILES ${PROJECT_SOURCE_DIR}/README.md ${PROJECT_SOURCE_DIR}/LICENSE ${PROJECT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md
        DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/backing-track-generator)

# Desktop integration (Linux and other freedesktop systems): menu entry, icons,
# AppStream metadata.
if(BTG_DESKTOP_INTEGRATION)
  set(icons_dir ${CMAKE_CURRENT_BINARY_DIR}/icons)
  add_custom_command(OUTPUT ${icons_dir}/256x256/apps/${BTG_APP_ID}.png
    COMMAND btg-make-icons ${icons_dir}
    DEPENDS btg-make-icons
    COMMENT "Drawing the app icons")
  add_custom_target(btg_icons ALL DEPENDS ${icons_dir}/256x256/apps/${BTG_APP_ID}.png)
  install(DIRECTORY ${icons_dir}/ DESTINATION ${CMAKE_INSTALL_DATADIR}/icons/hicolor)
  install(FILES ${PROJECT_SOURCE_DIR}/packaging/linux/${BTG_APP_ID}.desktop
          DESTINATION ${CMAKE_INSTALL_DATADIR}/applications)
  if(BTG_BUILD_LIVE)
    install(FILES ${PROJECT_SOURCE_DIR}/packaging/linux/${BTG_APP_ID}.live.desktop
            DESTINATION ${CMAKE_INSTALL_DATADIR}/applications)
  endif()
  install(FILES ${PROJECT_SOURCE_DIR}/packaging/linux/${BTG_APP_ID}.metainfo.xml
          DESTINATION ${CMAKE_INSTALL_DATADIR}/metainfo)
endif()
