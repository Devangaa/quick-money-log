@echo off
setlocal
set "ROOT=%~dp0"
if /I "%~1"=="train" (
    "%ROOT%.venv\Scripts\python.exe" "%ROOT%src\train.py"
) else if /I "%~1"=="start" (
    "%ROOT%.venv\Scripts\python.exe" "%ROOT%src\cli.py" start
) else if "%~1"=="" (
    "%ROOT%.venv\Scripts\python.exe" "%ROOT%src\cli.py" start
) else (
    echo Pemakaian: quicklog [start^|train]
)
