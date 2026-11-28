@echo off
rem DILIH: starts the title with the recommended settings (scripts\play-3070.ps1, the README's start command).
rem Drop your game_scarlett_master.exe onto this file the first time; it is remembered in dilih-game.txt,
rem so a double-click is enough afterwards. More options (for example -Console series-x, -ProbeRays,
rem -MipDrop 0): add them after the exe, see the README's Options table.
setlocal
cd /d "%~dp0"
set "remember=%~dp0dilih-game.txt"
if not "%~1"=="" (
  > "%remember%" echo %~1
  set "game=%~1"
) else (
  if exist "%remember%" (
    set /p game=<"%remember%"
  ) else (
    echo Drop your game_scarlett_master.exe onto Play-DILIH.cmd the first time. 1>&2
    pause
    exit /b 1
  )
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\play-3070.ps1" -Game "%game%" %2 %3 %4 %5 %6 %7 %8 %9
if errorlevel 1 pause
