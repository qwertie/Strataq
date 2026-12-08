; Strataq's additions to the Windows installer that Tauri makes (tauri.release.json names this file as
; bundle > windows > nsis > installerHooks): the "Strataq in browser" launcher, Strataq-in-browser.cmd, and its
; Start-menu shortcut. Tauri inserts the NSIS_HOOK_* macros into its installer script (installer.nsi of Tauri's
; bundler), where $AppStartMenuFolder, $UpdateMode, PRODUCTNAME and MAINBINARYNAME are defined.

; Defines in a macro are expanded where Tauri's script inserts it, so this file's folder is kept here
!define STRATAQ_INSTALLATION_FOLDER "${__FILEDIR__}"
!define STRATAQ_BROWSER_LAUNCHER "Strataq-in-browser.cmd"
!define STRATAQ_BROWSER_SHORTCUT "Strataq in browser.lnk"

; STRATAQ_OFFER_ENGINE_DOWNLOAD, which offers to download the engines at the end of setup
!if /FileExists "${STRATAQ_INSTALLATION_FOLDER}\download-engines.nsh"
  !include "${STRATAQ_INSTALLATION_FOLDER}\download-engines.nsh"
!endif

!macro NSIS_HOOK_POSTINSTALL
  File "/oname=$INSTDIR\${STRATAQ_BROWSER_LAUNCHER}" "${STRATAQ_INSTALLATION_FOLDER}\${STRATAQ_BROWSER_LAUNCHER}"
  ; Beside the desktop window's shortcut, if the reader let the installer make one
  ${If} ${FileExists} "$SMPROGRAMS\$AppStartMenuFolder\${PRODUCTNAME}.lnk"
    SetOutPath "$INSTDIR"
    CreateShortCut "$SMPROGRAMS\$AppStartMenuFolder\${STRATAQ_BROWSER_SHORTCUT}" \
      "$INSTDIR\${STRATAQ_BROWSER_LAUNCHER}" "" "$INSTDIR\${MAINBINARYNAME}.exe" 0
  ${EndIf}
  !ifmacrodef STRATAQ_OFFER_ENGINE_DOWNLOAD
    !insertmacro STRATAQ_OFFER_ENGINE_DOWNLOAD
  !endif
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  Delete "$INSTDIR\${STRATAQ_BROWSER_LAUNCHER}"
  ; Tauri keeps the shortcuts when it uninstalls the old version during an update
  ${If} $UpdateMode <> 1
    !insertmacro MUI_STARTMENU_GETFOLDER Application $AppStartMenuFolder
    Delete "$SMPROGRAMS\$AppStartMenuFolder\${STRATAQ_BROWSER_SHORTCUT}"
  ${EndIf}
!macroend
