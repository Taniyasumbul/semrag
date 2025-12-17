@echo off
REM Complete fix for all dependency issues

echo ============================================
echo AmbedkarGPT - Complete Dependency Fix
echo ============================================
echo.

echo Installing missing dependencies...
pip install six tf-keras

echo.
echo Upgrading transformers and sentence-transformers...
pip install --upgrade transformers sentence-transformers

echo.
echo Testing imports...
python test_imports.py

echo.
pause

