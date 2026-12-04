@echo off
SETLOCAL ENABLEDELAYEDEXPANSION

@echo off

:: Disable QuickEdit which can cause the uvicorn server to hang
call quickEdit 2

echo ===== Wan2GP API Setup Script =====

:: Go to the directory, including separate/external drives
pushd "%~dp0"

:: Check for conda
IF NOT EXIST "C:\Miniconda3" (
    echo Conda not found. Launching Miniconda installer...

    :: Launch install_miniconda.bat in a new admin command window
    powershell -NoProfile -Command "Start-Process cmd.exe -ArgumentList '/k \"%CD%\install_miniconda.bat\"' -Verb RunAs"

    echo Miniconda installation started in new window. Please wait for it to complete...
    exit \B
)

echo Conda already installed. Setting PATH...

SET "PATH=C:\Miniconda3;C:\Miniconda3\Scripts;%PATH%"

:: Accepting TOS
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2

:: Create environment if it doesn't exist
echo Creating conda environment...
conda create -y -n wan2gp python=3.11.14

:: Setup Wan2GP itself
call conda run -n wan2gp --live-stream pip install torch==2.10.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
call conda run -n wan2gp --live-stream pip install -r requirements.txt

:: Download improved_klein.safetensors if it doesn't exist (Dropbox link - may need manual download)
if not exist "loras\flux2_klein_9b\improved_klein.safetensors" (
    echo Downloading improved_klein.safetensors...
    if not exist "loras\flux2_klein_9b" mkdir "loras\flux2_klein_9b"
    powershell -NoProfile -Command "& { $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://www.dropbox.com/scl/fi/v48q3apj77w4o6g61yugc/improved_klein.safetensors?rlkey=qqx97pc3hd2djtiep82qm7fj4&e=1&st=tyvoiz7g&dl=1' -OutFile 'loras\flux2_klein_9b\improved_klein.safetensors' }"
    echo Download complete.
) else (
    echo improved_klein.safetensors already exists, skipping.
)

:: Download Flux2-Klein-9B-consistency-V2.safetensors if it doesn't exist
if not exist "loras\flux2_klein_9b\Flux2-Klein-9B-consistency-V2.safetensors" (
    echo Downloading Flux2-Klein-9B-consistency-V2.safetensors...
    if not exist "loras\flux2_klein_9b" mkdir "loras\flux2_klein_9b"
    powershell -NoProfile -Command "& { $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://huggingface.co/dx8152/Flux2-Klein-9B-Consistency/resolve/main/Flux2-Klein-9B-consistency-V2.safetensors' -OutFile 'loras\flux2_klein_9b\Flux2-Klein-9B-consistency-V2.safetensors' }"
    echo Download complete.
) else (
    echo Flux2-Klein-9B-consistency-V2.safetensors already exists, skipping.
)

:: Download krea2_improved.safetensors if it doesn't exist
if not exist "loras\krea2\krea2_improved.safetensors" (
    echo Downloading krea2_improved.safetensors...
    if not exist "loras\krea2" mkdir "loras\krea2"
    powershell -NoProfile -Command "& { $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://www.dropbox.com/scl/fi/az6ks3wdiio38bd6ffttf/krea2_improved.safetensors?rlkey=vmuvyjtkb2oxcmawan65zz26m&st=2dv9khsj&dl=1' -OutFile 'loras\krea2\krea2_improved.safetensors' }"
    echo Download complete.
) else (
    echo krea2_improved.safetensors already exists, skipping.
)

:: Download ltx-2.3-foley-400-steps.safetensors if it doesn't exist
if not exist "loras\ltx2\ltx-2.3-foley-400-steps.safetensors" (
    echo Downloading ltx-2.3-foley-400-steps.safetensors...
    if not exist "loras\ltx2" mkdir "loras\ltx2"
    powershell -NoProfile -Command "& { $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://huggingface.co/FuzzPuppy/LTX-2.3-Foley-LoRA/resolve/main/ltx-2.3-foley-400-steps.safetensors' -OutFile 'loras\ltx2\ltx-2.3-foley-400-steps.safetensors' }"
    echo Download complete.
) else (
    echo ltx-2.3-foley-400-steps.safetensors already exists, skipping.
)

:: Now setup the FastAPI server wrapper
pushd "wgp_fastapi"
call conda run -n wan2gp --live-stream uv sync
popd

:: ===== Optional DLSS 5 runtime =====
:: Detect the DLSS 5 Neural Rendering / Frame Generation runtime files and
:: auto-install them (checksum-verified) when missing, mirroring the approach
:: of scripts/install_dlss5.ps1. See docs/DLSS5.md for the license and
:: security warning covering these third-party binaries.
set "DLSS5_MISSING=0"
for %%F in (
    "dlss5\host\dxgi.dll"
    "dlss5\host\renodx-dlss5.addon64"
    "dlss5\host\nvngx_dlssnr.dll"
    "dlss5\host\nr-depth-worker.exe"
    "dlss5\dlss\nvngx_dlss.dll"
    "dlss5\dlssg\nvngx_dlssg.dll"
    "dlss5\dlssg\dlssg-worker.exe"
) do (
    if not exist %%F set "DLSS5_MISSING=1"
)

if "%DLSS5_MISSING%"=="0" (
    echo DLSS 5 runtime already installed, skipping.
) else (
    echo.
    echo ===== Installing optional DLSS 5 runtime =====
    echo WARNING: This downloads native third-party binaries with GPU and
    echo filesystem access. The RenoDX and DLSSNR downloads are community-
    echo hosted, not official NVIDIA/RenoDX releases. Continue only if you
    echo accept the copyright, licensing, and security risks. See docs/DLSS5.md.
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_dlss5.ps1" -WanGPRoot "%~dp0." -AcceptThirdPartyRisk
    if errorlevel 1 (
        echo DLSS 5 installation failed. The upscale endpoint will report it as unavailable until the runtime is installed.
    ) else (
        echo DLSS 5 runtime installed.
    )
)

echo Setup done. Please open 'run.bat' to run the server.

pause

exit \B