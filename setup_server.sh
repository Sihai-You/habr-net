#!/usr/bin/env bash
set -e
ROOT=/data/HABR
mkdir -p "$ROOT"
cd "$ROOT"

if [ ! -d "$ROOT/venv" ]; then
    echo "[setup] creating venv ..."
    python3 -m venv "$ROOT/venv"
fi

PY="$ROOT/venv/bin/python"
PIP="$ROOT/venv/bin/pip"

echo "[setup] upgrading pip ..."
"$PIP" install --upgrade pip >> "$ROOT/setup.log" 2>&1

echo "[setup] installing torch (cu124) ..."
"$PIP" install torch torchvision --index-url https://download.pytorch.org/whl/cu124 >> "$ROOT/setup.log" 2>&1

echo "[setup] installing scientific stack ..."
"$PIP" install numpy matplotlib scikit-image scipy pillow >> "$ROOT/setup.log" 2>&1

echo "[setup] verifying ..."
"$PY" -c "import torch, torchvision, numpy, matplotlib, skimage, scipy, PIL; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count()); print('OK')" >> "$ROOT/setup.log" 2>&1

echo "DONE" >> "$ROOT/setup.log"
