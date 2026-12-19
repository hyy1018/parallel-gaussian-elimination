@echo off
setlocal
cd /d "%~dp0"
echo ========================================================
echo Starting MPI 100 Dataset benchmark
echo Sequential baseline + MPI only
echo ========================================================
py "..\scripts\run_experiments.py" --model mpi --force
set "EXIT_CODE=%ERRORLEVEL%"
echo.
if not "%EXIT_CODE%"=="0" (
    echo Benchmark failed with exit code %EXIT_CODE%.
    echo Check Python, dataset access, and required Release executables.
)
exit /b %EXIT_CODE%
