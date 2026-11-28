#!/usr/bin/env bash
# one-time: conda env vla_env (Python 3.12) + LeRobot 0.7.0 + transformers/peft. Safe to re-run.
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q '^vla_env ' || conda create -y -n vla_env python=3.12
conda activate vla_env
conda install -y -c conda-forge ffmpeg=7.1.1
pip install "lerobot[training,pusht,smolvla,diffusion,peft,xvla]==0.7.0"
mkdir -p ~/VLA_Wave1/{code,queue/state,logs,runs,tensor_tests,data}
pip freeze > ~/VLA_Wave1/env.lock
python -c "import torch,lerobot,transformers;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-','lerobot',lerobot.__version__,'transformers',transformers.__version__)"
