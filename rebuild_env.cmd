@echo off
REM rebuild_env.cmd - rebuild med_desktop from conda-forge only
REM Run inside Anaconda Prompt:
REM   F:\MedicalApp\rebuild_env.cmd

setlocal

where conda >nul 2>&1
if errorlevel 1 (
    echo [ERROR] conda not on PATH - run this inside Anaconda Prompt
    pause
    exit /b 1
)

echo.
echo ===== 1. Remove old environment =====
conda env remove -n med_desktop -y
if exist "D:\Anaconda3\envs\med_desktop" (
    echo Force-removing leftover directory...
    rmdir /s /q "D:\Anaconda3\envs\med_desktop"
)

echo.
echo ===== 2. Clear conda cache =====
conda clean --all -y

echo.
echo ===== 3. Create new environment (conda-forge only) =====
set "YML=%~dp0environment.yml"
if not exist "%YML%" (
    echo [ERROR] Missing %YML%
    pause
    exit /b 1
)
conda env create -f "%YML%" -n med_desktop

echo.
echo ===== 4. Key packages =====
conda list -n med_desktop | findstr /i "pyside vtk pyvista simpleitk nibabel pydicom numpy python"

echo.
echo ===== Done =====
echo Next:
echo   conda activate med_desktop
echo   python F:\MedicalApp\verify_env.py
pause
