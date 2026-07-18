# training/

Local QLoRA fine-tune of Gemma-3-4B on the RTX 5060 (8 GB, WSL2), then preference tuning and GGUF export. Runs in the separate `training/.venv` (plain pip). Full details in `../docs/TRAIN.md`.

## Layout
- `run.py` — single entrypoint. `python -m training.run {sft|orpo|kto}` with flags `--smoke`, `--resume [ckpt]`, `--no-merge`, `--export-gguf`. Applies CUDA/HF env, then dispatches.
- `sft/train_qlora.py` — SFT stage as a pure `train(...)`.
- `preference/{train_orpo,train_kto}.py` — preference stages as pure `train(...)`. Base model auto-tracks the current version's SFT output.
- `scripts/export_gguf.sh` — merged HF dir → quantized GGUF via llama.cpp. `scripts/rebuild_dataset.sh` — regenerate the dataset from the raw export.
- `modelfiles/Modelfile.*` — Ollama model definitions per version.
- `outputs_<version>/` — run artifacts (`lora/`, `gguf/`, checkpoints).

## Config
All hyperparams, versions, and runtime env live in `shared/configs/training.py` (`TrainSettings` + `EnvSettings`), env-overridable. Output dirs derive from `TRAIN_VERSION` — bump it to retarget SFT and preference base together.
