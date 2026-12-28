@echo off
rem ============================================================
rem  osgb2gs Windows build script (run on Windows)
rem  Output: dist\osgb2gs\osgb2gs.exe
rem
rem  Prerequisites:
rem    1. Python 3.10+ (python.org, check "Add to PATH")
rem    2. No osgconv needed: OSGB is read by the pure Python
rem       parser osgb_reader.py, bundled automatically.
rem    3. .sog output needs Node + @playcanvas/splat-transform:
rem       either install Node.js and run "npm install" in the
rem       program folder, or put a standalone
rem       bin\splat-transform.exe next to the program.
rem ============================================================
setlocal
cd /d %~dp0

python --version || (echo [ERROR] Python not found. Install Python 3.10+ and add it to PATH. & pause & exit /b 1)

echo [1/4] Installing dependencies (numpy / Pillow / PyInstaller)...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt || (echo [ERROR] Dependency install failed. & pause & exit /b 1)

echo [2/4] Checking optional bin folder...
if exist bin\splat-transform.exe (
  echo   Found bin\splat-transform.exe - .sog works without Node.
) else (
  echo   No bin\splat-transform.exe: .sog needs Node.js + npm install.
)

echo [3/4] Building with PyInstaller...
python -m PyInstaller --noconfirm --windowed --name osgb2gs ^
  --add-data "viewer.html;." ^
  --add-data "playcanvas.mjs;." ^
  --hidden-import PIL.Image ^
  --hidden-import osgb_reader ^
  app.py || (echo [ERROR] PyInstaller build failed. & pause & exit /b 1)

echo [4/4] Copying bin and docs to dist\osgb2gs\ ...
if exist bin (
  xcopy /E /I /Y bin dist\osgb2gs\bin >nul
)
copy /Y README.md dist\osgb2gs\ >nul
copy /Y viewer.html dist\osgb2gs\ >nul
copy /Y playcanvas.mjs dist\osgb2gs\ >nul
copy /Y playcanvas-LICENSE.txt dist\osgb2gs\ >nul
copy /Y package.json dist\osgb2gs\ >nul
copy /Y package-lock.json dist\osgb2gs\ >nul

echo.
echo Build done: dist\osgb2gs\osgb2gs.exe
echo Note: OSGB parsing needs no osgconv. .sog needs Node
echo       or bin\splat-transform.exe.
pause
