#!/bin/bash
# Convert a merged 16-bit HF model (produced by train_qlora.py) into a quantized
# GGUF for the engine (Ollama). Done as a SEPARATE step from training on purpose:
# unsloth's in-process GGUF export OOM-kills on low-RAM machines during the bf16
# conversion. llama.cpp's converter loads tensors lazily, so it survives here.
#
# Usage:  training/scripts/export_gguf.sh [SRC_DIR] [QUANT]
#   SRC_DIR  merged 16-bit HF model dir   (default: training/outputs/gguf)
#   QUANT    llama-quantize type          (default: q4_k_m)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

SRC="${1:-training/outputs/gguf}"
QUANT="${2:-q4_k_m}"
LC="$HOME/.unsloth/llama.cpp"
PY="training/.venv/bin/python"

F16="$SRC/model-f16.gguf"
OUT="$SRC/model-$QUANT.gguf"

[ -d "$SRC" ] || { echo "ERROR: source dir not found: $SRC (run train_qlora.py first)"; exit 1; }
[ -x "$LC/llama-quantize" ] || { echo "ERROR: llama.cpp not found at $LC (run training once so unsloth installs it)"; exit 1; }

echo "[1/2] HF -> f16 GGUF ..."
"$PY" "$LC/convert_hf_to_gguf.py" "$SRC" --outfile "$F16" --outtype f16
echo "[1/2] done: $(ls -lh "$F16" | awk '{print $5}')"

echo "[2/2] quantize -> $QUANT ..."
LD_LIBRARY_PATH="$LC" "$LC/llama-quantize" "$F16" "$OUT" "$QUANT"
echo "[2/2] done: $(ls -lh "$OUT" | awk '{print $5}')"

echo "ALL DONE -> $OUT"
echo "(intermediate $F16 can be deleted to save disk)"
