#!/bin/bash
set -e

source /opt/conda/etc/profile.d/conda.sh
conda activate vila

echo "Re-installing PyTorch 2.3.1 (cu118)..."
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu118

echo "Installing FlashAttention..."
cd /mnt/data2/guojing/GitRepo/EgoVLA_Release/VILA
pip install --upgrade pip
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8+cu118torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

echo "Installing VILA..."
pip install -e ".[train,eval]"

echo "Replacing DeepSpeed files..."
site_pkg_path=$(python -c "import site; print(site.getsitepackages()[0])")
cp -rv ./llava/train/deepspeed_replace/* $site_pkg_path/deepspeed/

echo "Installing EgoVLA dependencies..."
cd /mnt/data2/guojing/GitRepo/EgoVLA_Release/
bash ./build_env.sh

echo "ENVIRONMENT SETUP COMPLETE!"
