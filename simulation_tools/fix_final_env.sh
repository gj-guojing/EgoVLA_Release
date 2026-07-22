#!/bin/bash
set -e

source /opt/conda/etc/profile.d/conda.sh
conda activate vila

echo "Forcing PyTorch 2.3.1 (cu118) to overwrite any cu121 versions..."
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu118 --force-reinstall

echo "Installing missing dependencies like chumpy..."
pip install git+https://ghproxy.net/https://github.com/mattloper/chumpy || echo "Chumpy failed, ignoring for now"

echo "Downloading and installing PyTorch3D..."
cd /root
wget -nc -O pytorch3d.zip https://ghproxy.net/https://github.com/facebookresearch/pytorch3d/archive/refs/heads/main.zip || true
unzip -q -o pytorch3d.zip
cd pytorch3d-main
pip install -e .

echo "ENVIRONMENT FULLY READY!"
