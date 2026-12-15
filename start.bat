@echo off
setlocal enabledelayedexpansion
echo ==========================================
echo   Stable Diffusion WebUI Launcher
echo ==========================================
echo.

:: Parse optional launcher flags:
::   (default)   Production frontend (auto-rebuild when frontend files change)
::   --dev       Development frontend (npm run dev with hot reload)
::   --rebuild   Force production frontend rebuild before starting
set "FRONTEND_MODE=prod"
set "FORCE_REBUILD=0"
:parse_args
if "%~1"=="" goto done_args
if /I "%~1"=="--dev" set "FRONTEND_MODE=dev"
if /I "%~1"=="--rebuild" set "FORCE_REBUILD=1"
shift
goto parse_args
:done_args

:: Check if venv exists
if exist "venv\Scripts\activate.bat" (
    echo [INFO] Virtual environment already exists
) else (
    echo [INFO] Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
    echo [SUCCESS] Virtual environment created
)

:: Activate venv
echo [INFO] Activating virtual environment...
call venv\Scripts\activate.bat

:: Check if backend dependencies need to be installed/updated
echo [INFO] Checking backend dependencies...
set INSTALL_DEPS=0

:: Check if .requirements_hash exists
if not exist "backend\.requirements_hash" (
    set INSTALL_DEPS=1
) else (
    :: Calculate current requirements.txt hash
    for /f %%A in ('certutil -hashfile backend\requirements.txt SHA256 ^| findstr /v "hash"') do set CURRENT_HASH=%%A

    :: Older stamps include a trailing space after the digest.
    set "STORED_HASH="
    for /f "usebackq tokens=1" %%A in ("backend\.requirements_hash") do set "STORED_HASH=%%A"

    :: Compare hashes
    if not "!CURRENT_HASH!"=="!STORED_HASH!" (
        echo [INFO] requirements.txt has been updated
        set INSTALL_DEPS=1
    )
)

if !INSTALL_DEPS!==1 (
    echo [INFO] Installing/updating backend dependencies...
    cd backend
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies
        cd ..
        pause
        exit /b 1
    )

    :: Store hash of requirements.txt
    for /f %%A in ('certutil -hashfile requirements.txt SHA256 ^| findstr /v "hash"') do >".requirements_hash" echo %%A

    cd ..
    echo [SUCCESS] Backend dependencies installed
) else (
    echo [INFO] Backend dependencies are up to date
)

:: Check if frontend dependencies need to be installed/updated
echo [INFO] Checking frontend dependencies...
set INSTALL_FRONTEND=0

:: Check if node_modules exists
if not exist "frontend\node_modules" (
    set INSTALL_FRONTEND=1
) else (
    :: Check if .package_hash exists
    if not exist "frontend\.package_hash" (
        set INSTALL_FRONTEND=1
    ) else (
        :: Calculate current package.json hash
        for /f %%A in ('certutil -hashfile frontend\package.json SHA256 ^| findstr /v "hash"') do set CURRENT_PKG_HASH=%%A

        :: Older stamps include a trailing space after the digest.
        set "STORED_PKG_HASH="
        for /f "usebackq tokens=1" %%A in ("frontend\.package_hash") do set "STORED_PKG_HASH=%%A"

        :: Compare hashes
        if not "!CURRENT_PKG_HASH!"=="!STORED_PKG_HASH!" (
            echo [INFO] package.json has been updated
            set INSTALL_FRONTEND=1
        )
    )
)

if !INSTALL_FRONTEND!==1 (
    echo [INFO] Installing/updating frontend dependencies...
    cd frontend
    call npm install
    if errorlevel 1 (
        echo [ERROR] npm install failed
        cd ..
        pause
        exit /b 1
    )

    :: Store hash of package.json
    for /f %%A in ('certutil -hashfile package.json SHA256 ^| findstr /v "hash"') do >".package_hash" echo %%A

    cd ..
    echo [SUCCESS] Frontend dependencies installed
) else (
    echo [INFO] Frontend dependencies are up to date
)

:: Create necessary directories
echo [INFO] Creating necessary directories...
if not exist "models" mkdir models
if not exist "outputs" mkdir outputs
if not exist "thumbnails" mkdir thumbnails

:: Create .env file if not exists
if not exist "backend\.env" (
    if exist ".env.example" (
        echo [INFO] Creating .env file...
        copy .env.example backend\.env > nul
        echo [SUCCESS] .env file created
    )
)

echo.
echo ==========================================
echo   Starting Servers
echo ==========================================
echo.
echo [INFO] Backend:  http://localhost:8000
echo [INFO] Frontend: http://localhost:3000 (mode: !FRONTEND_MODE!)
echo.
echo [NOTE] Press Ctrl+C in server windows to stop servers
echo [NOTE] Use "start.bat --dev" for hot-reload dev mode, or "start.bat --rebuild" to force rebuild
echo.

:: Start backend in background (runs in parallel while any frontend build happens)
echo [INFO] Starting backend server...
start "SD WebUI Backend" cmd /k "cd /d %~dp0 && venv\Scripts\activate.bat && cd backend && python main.py"

:: Wait briefly so backend writes .port_info before frontend build/start
timeout /t 3 /nobreak > nul

:: Start frontend
cd frontend
if /I "!FRONTEND_MODE!"=="dev" (
    echo [INFO] Starting frontend server in development mode...
    start "SD WebUI Frontend (dev)" cmd /k "npm run dev"
) else (
    set "NEED_BUILD=0"
    if !FORCE_REBUILD!==1 (
        echo [INFO] Forced frontend rebuild requested ^(--rebuild^)
        set "NEED_BUILD=1"
    ) else (
        call node scripts\build-fingerprint.cjs check
        if errorlevel 1 set "NEED_BUILD=1"
    )

    if !NEED_BUILD!==1 (
        echo [INFO] Building production frontend...
        call npm run build
        if errorlevel 1 (
            echo [ERROR] Frontend production build failed
            cd ..
            pause
            exit /b 1
        )
        call node scripts\build-fingerprint.cjs write
        echo [SUCCESS] Production frontend built
    )

    echo [INFO] Starting frontend server in production mode...
    start "SD WebUI Frontend (prod)" cmd /k "npm run start"
)
cd ..

echo.
echo [SUCCESS] Servers started successfully!
echo.
echo Please open http://localhost:3000 in your browser
echo.
pause
