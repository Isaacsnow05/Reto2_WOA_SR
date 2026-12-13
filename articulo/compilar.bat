@echo off
setlocal
set "PATH=%PATH%;%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64;C:\Program Files\MiKTeX\miktex\bin\x64"
cd /d "%~dp0"
xelatex -interaction=nonstopmode main
bibtex main
xelatex -interaction=nonstopmode main
xelatex -interaction=nonstopmode main
endlocal
