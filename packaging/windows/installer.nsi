; NSIS script for the Windows installer. Built by build.sh, which passes:
;   VERSION  app version
;   STAGE    the program folder (backing-track-generator.exe, its DLLs and
;            plugins, app.ico, LICENSE.txt, THIRD_PARTY_NOTICES.txt)
;   OUTFILE  the setup .exe
;
; Installs per user (no administrator rights) into
; %LOCALAPPDATA%\Programs\Benjis Backing Track Generator, with its own name and
; uninstall entry: it can be installed next to the Python version.

Unicode true
ManifestDPIAware true
SetCompressor /SOLID lzma
SetCompressorDictSize 64

!define APP_NAME "Benji's Backing Track Generator"
!define APP_DIR "Benjis Backing Track Generator"
!define APP_KEY "eu.beniamino.benjisbtg"
!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_KEY}"
!define LAUNCH_EXE "$INSTDIR\app\backing-track-generator.exe"

Name "${APP_NAME}"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\${APP_DIR}"
InstallDirRegKey HKCU "Software\${APP_KEY}" "InstallDir"
RequestExecutionLevel user
BrandingText "${APP_NAME} ${VERSION}"

VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "${APP_NAME}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "FileDescription" "${APP_NAME} installer"
VIAddVersionKey "LegalCopyright" "MIT License"

!include "MUI2.nsh"

!define MUI_ICON "${STAGE}\app.ico"
!define MUI_UNICON "${STAGE}\app.ico"
!define MUI_ABORTWARNING
!define MUI_COMPONENTSPAGE_NODESC
!define MUI_FINISHPAGE_RUN "${LAUNCH_EXE}"
!define MUI_FINISHPAGE_RUN_TEXT "Start ${APP_NAME}"

!insertmacro MUI_PAGE_LICENSE "${STAGE}\LICENSE.txt"
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Section "${APP_NAME}" SecApp
    SectionIn RO
    ; An upgrade replaces the whole program folder, so no files of older versions linger.
    RMDir /r "$INSTDIR\app"
    SetOutPath "$INSTDIR\app"
    File /r "${STAGE}\*"
    SetOutPath "$INSTDIR"
    WriteUninstaller "$INSTDIR\uninstall.exe"

    CreateShortcut "$SMPROGRAMS\${APP_NAME}.lnk" "${LAUNCH_EXE}" "" "$INSTDIR\app\app.ico" 0

    WriteRegStr HKCU "Software\${APP_KEY}" "InstallDir" "$INSTDIR"
    WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "${APP_NAME}"
    WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "Benji"
    WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\app\app.ico"
    WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
    WriteRegStr HKCU "${UNINST_KEY}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
    WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1
SectionEnd

Section "Desktop shortcut" SecDesktop
    SetOutPath "$INSTDIR"
    CreateShortcut "$DESKTOP\${APP_NAME}.lnk" "${LAUNCH_EXE}" "" "$INSTDIR\app\app.ico" 0
SectionEnd

; Separated stems, settings and downloaded models are user data in other folders
; (%LOCALAPPDATA%\backing-track-generator-cpp, %APPDATA%\backing-track-generator-cpp):
; they are kept, so a reinstall doesn't have to separate every song again.
Section "Uninstall"
    Delete "$SMPROGRAMS\${APP_NAME}.lnk"
    Delete "$DESKTOP\${APP_NAME}.lnk"
    ; Only what the installer put there: never a recursive delete of $INSTDIR itself.
    RMDir /r "$INSTDIR\app"
    Delete "$INSTDIR\uninstall.exe"
    RMDir "$INSTDIR"
    DeleteRegKey HKCU "${UNINST_KEY}"
    DeleteRegKey HKCU "Software\${APP_KEY}"
SectionEnd
