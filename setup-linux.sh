#!/bin/bash
# Linux setup script — installs miniconda and creates 'wan2gp' conda env
# Usage: ./setup-linux.sh [--skip-lora-download] [--skip-dlss5]

set -e

SKIP_LORA_DOWNLOAD=false
SKIP_DLSS5=false

for arg in "$@"; do
    case $arg in
        --skip-lora-download) SKIP_LORA_DOWNLOAD=true ;;
        --skip-dlss5) SKIP_DLSS5=true ;;
        *) echo "Unknown option: $arg"; exit 1 ;;
    esac
done

echo "===== Wan2GP Setup Script ====="

CONDA="$HOME/miniconda/bin/conda"

# Install miniconda if not present
if [ ! -f "$CONDA" ]; then
    echo "Installing miniconda..."
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$HOME/miniconda"
    rm /tmp/miniconda.sh
    "$CONDA" init bash
else
    echo "miniconda already installed, skipping."
fi

# Accept Anaconda terms of service for channels
echo "Accepting Anaconda terms of service..."
$CONDA tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
$CONDA tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true

# Create or update the wan2gp conda env
if ! "$CONDA" env list | grep -q "^wan2gp "; then
    echo "Creating conda environment 'wan2gp' with Python 3.10..."
    "$CONDA" create -n wan2gp python=3.10 -y
else
    echo "Conda environment 'wan2gp' already exists, skipping creation."
fi

# Setup Wan2GP itself
$CONDA run -n wan2gp --live-stream pip install torch==2.10.0 torchvision torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu130
$CONDA run -n wan2gp --live-stream pip install -r requirements.txt

# Download LoRA models unless skipped
if [ "$SKIP_LORA_DOWNLOAD" = false ]; then
    echo "Downloading LoRA models..."

    # improved_klein.safetensors
    if [ ! -f "loras/flux2_klein_9b/improved_klein.safetensors" ]; then
        echo "Downloading improved_klein.safetensors..."
        mkdir -p "loras/flux2_klein_9b"
        curl -L -o "loras/flux2_klein_9b/improved_klein.safetensors" \
            "https://www.dropbox.com/scl/fi/v48q3apj77w4o6g61yugc/improved_klein.safetensors?rlkey=qqx97pc3hd2djtiep82qm7fj4&e=1&st=tyvoiz7g&dl=1"
    else
        echo "improved_klein.safetensors already exists, skipping."
    fi

    # Flux2-Klein-9B-consistency-V2.safetensors
    if [ ! -f "loras/flux2_klein_9b/Flux2-Klein-9B-consistency-V2.safetensors" ]; then
        echo "Downloading Flux2-Klein-9B-consistency-V2.safetensors..."
        mkdir -p "loras/flux2_klein_9b"
        curl -L -o "loras/flux2_klein_9b/Flux2-Klein-9B-consistency-V2.safetensors" \
            "https://huggingface.co/dx8152/Flux2-Klein-9B-Consistency/resolve/main/Flux2-Klein-9B-consistency-V2.safetensors"
    else
        echo "Flux2-Klein-9B-consistency-V2.safetensors already exists, skipping."
    fi

    # krea2_improved.safetensors
    if [ ! -f "loras/krea2/krea2_improved.safetensors" ]; then
        echo "Downloading krea2_improved.safetensors..."
        mkdir -p "loras/krea2"
        curl -L -o "loras/krea2/krea2_improved.safetensors" \
            "https://www.dropbox.com/scl/fi/az6ks3wdiio38bd6ffttf/krea2_improved.safetensors?rlkey=vmuvyjtkb2oxcmawan65zz26m&st=2dv9khsj&dl=1"
    else
        echo "krea2_improved.safetensors already exists, skipping."
    fi
else
    echo "Skipping LoRA downloads (--skip-lora-download specified)"
fi

# ===== Optional DLSS 5 runtime =====
# Native Linux Neural Rendering is not supported; DLSS 5 NR runs through the
# Windows worker under WSL, and native Linux gets the experimental DLSS Frame
# Generation x2 worker. See docs/DLSS5.md for licenses and security warnings
# covering these third-party binaries.
if [ "$SKIP_DLSS5" = true ]; then
    echo "Skipping DLSS 5 runtime (--skip-dlss5 specified)"
elif grep -qi microsoft /proc/version 2>/dev/null; then
    # WSL: DLSS 5 Neural Rendering uses the Windows worker via Windows
    # interoperability. Install the Windows runtime from a Windows prompt:
    #   scripts\install_dlss5.bat
    # keeping this checkout on a Windows drive (e.g. under /mnt/e/).
    echo ""
    echo "WSL detected: DLSS 5 Neural Rendering runs through the Windows worker."
    echo "Install the Windows runtime from Windows (keep this checkout on a Windows drive):"
    echo "  scripts\\install_dlss5.bat"
    echo "Windows executable interoperability must be enabled in WSL."
else
    DLSSG_WORKER="dlss5/dlssg/dlssg-worker"
    DLSSG_NVIDIA_LIB="dlss5/dlssg/libnvidia-ngx-dlssg.so.310.9.16"
    if [ -f "$DLSSG_WORKER" ] && [ -f "$DLSSG_NVIDIA_LIB" ]; then
        echo "DLSS 5 Frame Generation runtime already installed, skipping."
    else
        echo ""
        echo "===== Installing optional DLSS 5 Frame Generation runtime (experimental, Linux x2) ====="
        echo "WARNING: this downloads native third-party binaries with GPU and filesystem access."
        echo "See docs/DLSS5.md for the copyright, licensing, and security warning."

        DLSS5_RELEASE="https://github.com/DeepBeepMeep/dlss5-visual-enhancer/releases/download/wangp-linux-v0.1.0"
        DLSS5_ARCHIVE="WanGP-DLSSG-linux-x86_64-v0.1.0.tar.gz"

        if [ ! -f "$DLSS5_ARCHIVE" ]; then
            echo "Downloading $DLSS5_ARCHIVE..."
            curl -L -o "$DLSS5_ARCHIVE" "$DLSS5_RELEASE/$DLSS5_ARCHIVE"
            curl -L -o SHA256SUMS.txt "$DLSS5_RELEASE/SHA256SUMS.txt"
        fi

        echo "Verifying checksums..."
        grep " $DLSS5_ARCHIVE\$" SHA256SUMS.txt | sha256sum -c -

        echo "Extracting DLSS 5 worker into dlss5/..."
        mkdir -p dlss5
        tar -xzf "$DLSS5_ARCHIVE" -C dlss5
        rm -f "$DLSS5_ARCHIVE" SHA256SUMS.txt

        # The worker package does not contain NVIDIA's runtime shared library.
        # Obtain it from the pinned official NVIDIA SDK and keep its license.
        if [ ! -f "$DLSSG_NVIDIA_LIB" ]; then
            echo "Fetching NVIDIA DLSS runtime (pinned SDK commit)..."
            rm -rf NVIDIA-DLSS
            git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/DLSS.git NVIDIA-DLSS
            git -C NVIDIA-DLSS sparse-checkout set include lib/Linux_x86_64
            git -C NVIDIA-DLSS checkout 9981c6350dc58c0ce21f024fd65e31e851c31689
            cp NVIDIA-DLSS/lib/Linux_x86_64/rel/libnvidia-ngx-dlssg.so.310.9.16 "$DLSSG_NVIDIA_LIB"
            cp NVIDIA-DLSS/LICENSE.txt dlss5/dlssg/LICENSE-NVIDIA-DLSS-Linux.txt
            rm -rf NVIDIA-DLSS
        fi

        echo "DLSS 5 Frame Generation runtime installed. Restart the server to refresh available modes."
    fi
fi

echo "===== Setup complete ====="
