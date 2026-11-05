@echo off
rem Double-click to start framegen. In your game: Ctrl+Alt+F = on/off, Ctrl+Alt+Q = quit.
title framegen
set "PATH=C:\TensorRT\bin;%PATH%"
"%~dp0app\build\framegen.exe"
pause
