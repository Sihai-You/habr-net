#!/usr/bin/env bash
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT/venv/bin/python"
cd "$ROOT"

echo "===== Training baseline (BL): global L1+SSIM ====="
"$PY" train.py --kind baseline --epochs 60 --n_train 2000 --n_test 400 --outdir runs

echo "===== Training HL (highlight-aware loss only) ====="
"$PY" train.py --kind hl --epochs 60 --n_train 2000 --n_test 400 --outdir runs

echo "===== Training HABR (proposed) ====="
"$PY" train.py --kind habr --epochs 60 --n_train 2000 --n_test 400 --outdir runs

echo "===== Evaluation + figures ====="
"$PY" eval.py --outdir runs
echo "ALL DONE"
