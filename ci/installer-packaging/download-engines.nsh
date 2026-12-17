; Offers to download the engines for the PC's graphics card at the end of Strataq's Windows installation. The
; installer's hooks file includes this file and inserts the macro in NSIS_HOOK_POSTINSTALL. A silent installation
; skips it; the app offers the download again when its page opens.
;
; On yes, app\src\server\get-engines.ts runs in a console window of its own (ExecWait shows a console program's
; window), which shows what it downloads and how far it is, with the Node.js that the installer installs.

!macro STRATAQ_OFFER_ENGINE_DOWNLOAD
  IfSilent +3
  MessageBox MB_YESNO|MB_ICONQUESTION \
    "You need to download the engines for your card (GPU) before you can use any AI model. Download now?" IDNO +2
  ExecWait '"$INSTDIR\app\node\node.exe" --experimental-transform-types --disable-warning=ExperimentalWarning \
    "$INSTDIR\app\src\server\get-engines.ts"'
!macroend
