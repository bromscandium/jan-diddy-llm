#!/bin/bash
set -uo pipefail
LLM="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$LLM"
echo "[1/3] parse_export -> clean (appends a new _vN snapshot, previous versions kept)"
poetry run python -m parsing.ingest.parse_export
echo "[2/3] build_identity -> shared/identity.json"
poetry run python -m parsing.ingest.build_identity
echo "[3/3] build_finetune -> datasets/finetune/train.jsonl"
poetry run python -m parsing.sft.build_finetune
echo "done. optional dedup: DEDUP_EMBED_MAX=300000 poetry run python -m parsing.hygiene.dedup_embed  then TRAIN_FILE=datasets/finetune/train.dedup.jsonl"
