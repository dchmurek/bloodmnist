@echo off
rem Uruchamia aplikacje (Windows). Pierwszy start: tworzy .venv i instaluje zaleznosci (kilka minut).
rem Uzycie: run.bat            - start aplikacji
rem         run.bat setup      - tylko instalacja
rem         run.bat update     - ponowna instalacja zaleznosci
setlocal
cd /d "%~dp0"

set "PYEXE="
py -3 -c "import sys; sys.exit(sys.version_info<(3,10))" >nul 2>nul && set "PYEXE=py -3"
if not defined PYEXE python -c "import sys; sys.exit(sys.version_info<(3,10))" >nul 2>nul && set "PYEXE=python"
if not defined PYEXE python3 -c "import sys; sys.exit(sys.version_info<(3,10))" >nul 2>nul && set "PYEXE=python3"
if not defined PYEXE if exist "%LOCALAPPDATA%\Python\bin\python.exe" set "PYEXE=%LOCALAPPDATA%\Python\bin\python.exe"
if not defined PYEXE (
  echo Nie znaleziono Pythona 3.10+. Zainstaluj z https://www.python.org/downloads/ i uruchom ponownie.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Tworze srodowisko wirtualne .venv ...
  %PYEXE% -m venv .venv || goto :err
)
if /i "%~1"=="update" del ".venv\.installed" >nul 2>nul
if not exist ".venv\.installed" (
  echo Instaluje zaleznosci - to moze potrwac kilka minut ...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :err
  echo ok> ".venv\.installed"
)
if /i "%~1"=="setup" exit /b 0

if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  mkdir "%USERPROFILE%\.streamlit" >nul 2>nul
  (echo [general]& echo email = "") > "%USERPROFILE%\.streamlit\credentials.toml"
)
".venv\Scripts\python.exe" -m streamlit run src\app_st.py --server.address localhost
if errorlevel 1 goto :err
exit /b 0

:err
echo.
echo Wystapil blad - przeczytaj komunikat powyzej.
pause
exit /b 1
