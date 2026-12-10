@echo off
REM Build a single-file Windows executable: dist\PhotoAlign.exe
REM Butuh Python 3.10+ dari python.org (centang "Add python.exe to PATH" saat install).
cd /d "%~dp0"
python -m venv .venv || goto :err
.venv\Scripts\pip install -q -r requirements.txt pyinstaller==6.22.3 || goto :err
.venv\Scripts\pyinstaller --noconfirm --clean PhotoAlign.spec || goto :err
echo.
echo Selesai: dist\PhotoAlign.exe
pause
exit /b 0
:err
echo Build gagal.
pause
exit /b 1
