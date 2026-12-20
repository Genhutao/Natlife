@echo off
setlocal
set "ROOT=%~dp0.."
if not defined VSBT set "VSBT=F:\AI-All\OLY\.tools\vsbt"
if not exist "%VSBT%\VC\Auxiliary\Build\vcvars64.bat" (
  echo [galaxy] vcvars64.bat not found at %VSBT%
  echo [galaxy] set VSBT to your Visual Studio Build Tools root and retry.
  exit /b 1
)
call "%VSBT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "CMAKE=%VSBT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "NINJA=%VSBT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
if not exist "%CMAKE%" set "CMAKE=cmake"
if not exist "%NINJA%" set "NINJA=ninja"
set "PATH=%VSBT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
"%CMAKE%" -S "%ROOT%" -B "%ROOT%\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM="%NINJA%"
if errorlevel 1 exit /b 1
"%CMAKE%" --build "%ROOT%\build" --parallel 8
if errorlevel 1 exit /b 1
echo [galaxy] built: %ROOT%\build\galaxy_person.exe
endlocal
