@echo off
rem ============================================================
rem  Assemble a portable, zero-install share package.
rem  Run AFTER build_windows.bat, on a PC that has Node.js.
rem  Result: osgb2gs-portable.zip - unzip and double-click
rem  osgb2gs.exe. No Python, no Node, no internet needed.
rem ============================================================
setlocal
cd /d %~dp0

if not exist dist\osgb2gs\osgb2gs.exe (
  echo [ERROR] dist\osgb2gs\osgb2gs.exe not found.
  echo Run build_windows.bat first, then run this script.
  pause & exit /b 1
)

echo [1/5] Locating node.exe on this PC...
for /f "delims=" %%i in ('where node 2^>nul') do set "NODE_EXE=%%i"
if not defined NODE_EXE (
  echo [ERROR] Node.js not found on PATH. Install Node.js,
  echo then run this script again. It is only needed here,
  echo on the packaging PC - not on the recipient's PC.
  pause & exit /b 1
)
echo   Found: %NODE_EXE%

echo [2/5] Copying node.exe into the package...
if not exist dist\osgb2gs\bin mkdir dist\osgb2gs\bin
copy /Y "%NODE_EXE%" dist\osgb2gs\bin\node.exe >nul || (echo [ERROR] copy node.exe failed & pause & exit /b 1)

echo [3/5] Making sure splat-transform is in the package...
if not exist dist\osgb2gs\node_modules\@playcanvas\splat-transform\bin\cli.mjs (
  copy /Y package.json dist\osgb2gs\ >nul
  copy /Y package-lock.json dist\osgb2gs\ >nul
  pushd dist\osgb2gs
  call npm install --omit=dev || (popd & echo [ERROR] npm install failed & pause & exit /b 1)
  popd
) else (
  echo   Already present.
)

echo [4/5] Copying offline viewer files...
copy /Y viewer.html dist\osgb2gs\ >nul
copy /Y playcanvas.mjs dist\osgb2gs\ >nul
copy /Y playcanvas-LICENSE.txt dist\osgb2gs\ >nul
copy /Y README.md dist\osgb2gs\ >nul

echo [5/5] Zipping to osgb2gs-portable.zip ...
if exist osgb2gs-portable.zip del /Q osgb2gs-portable.zip
powershell -NoProfile -Command "Compress-Archive -Path 'dist\osgb2gs\*' -DestinationPath 'osgb2gs-portable.zip'" || (echo [ERROR] zip failed & pause & exit /b 1)

echo.
echo Done: osgb2gs-portable.zip
echo Share that one file. Recipient unzips it and double-clicks
echo osgb2gs.exe - .ply, .sog and the viewer all work offline.
pause
