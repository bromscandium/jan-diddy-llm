# Training & Serving

How jan-diddy's model is trained, exported, and deployed. Data pipeline is separate — see `DATASET.md`. **No code comments anywhere.**

## Hardware / constraints
RTX 5060 Laptop, **8 GB VRAM**, WSL2. Everything must fit 8 GB. Gotchas:
- Always export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — without it WSL2 sysmem-fallback tanks speed (3.5 → 72 s/it).
- Launch long jobs with `setsid <py> ... > log 2>&1 </dev/null &` (plain `nohup` dies on the shell-snapshot bug before python starts).
- HF downloads stall on the Xet CDN → `HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0`.
- Ollama model thrash: keep `OLLAMA_MAX_LOADED_MODELS=2` so bge-m3 (RAG/judge) and the LLM coexist.
- The training stack lives in a separate `training/.venv` (plain pip — torch/unsloth are CUDA wheels poetry won't resolve cleanly). Its exact pinned combo (unsloth/torch/trl/transformers/…) is recorded in `pyproject.toml` `[dependency-groups] training` as the source-of-truth version record. The venv is disposable — recreate it with `training/scripts/setup_training_venv.sh` (uv provisions python 3.12 + `uv pip install`s the pinned group straight from `pyproject.toml`); ~7.6GB, so it's fine to delete between training runs and rebuild on demand. Not `poetry install`.

## SFT — QLoRA (`training/sft/train_qlora.py`)
- unsloth `FastLanguageModel`, 4-bit QLoRA on `unsloth/gemma-3-4b-it`; frozen base + LoRA (r=16) on `q/k/v/o + gate/up/down`; only adapters train.
- `SFTTrainer` on chat-templated `{system,user,assistant}` samples (system folded into user via `_fold_system`).
- Run via the single entrypoint: `training/.venv/bin/python -m training.run sft` (stages: `sft`/`orpo`/`kto`). Flags: `--smoke` (3k samples, no merge), `--resume [ckpt]`, `--no-merge`, `--export-gguf`. No `.sh` wrappers. Redirect to a log: `… > training/train_v5.log 2>&1`.
- Monitor: `poetry run python -m training.status` — step/total, ETA, latest loss, checkpoints, running?. If several `train_*.log` exist, pick with `--version v5`; live tail with `--follow`.
- All hyperparams live in `shared/configs/training.py` (`TrainSettings`, env-overridable): `SFT_BASE_MODEL`, `TRAIN_MAX_SEQ=1024`, `SFT_EPOCHS`, `TRAIN_LORA_R`, `SFT_LR`, `SFT_BATCH_SIZE`, `SFT_GRAD_ACCUM`, `SFT_MAX_SAMPLES`. Runtime env (CUDA/HF) is `EnvSettings.apply()`, called once in `run.py`. Output dir is derived from `TRAIN_VERSION` (`outputs_<version>`) — bump one field to retarget SFT + preference base together.
- **v4 efficiency (measured: examples are short — median ~340 tok, p99 ~776 — vs seq 2048, so most of each sequence was padding):**
  - `RESPONSES_ONLY=1` (default) → `train_on_responses_only(trainer, "<start_of_turn>user\n", "<start_of_turn>model\n")` masks loss to the assistant reply only (was training on full system+context+reply) → gradient focuses on generation, less over-learning of context artifacts (timestamps). This is the main quality lever.
  - `PACKING=0` (**default off — deliberate**): `PACKING=1` sets `SFTConfig(packing=True)` (~×4-5 fewer steps by packing short chat examples per 2048 block), BUT packing + `train_on_responses_only` is a known-fragile combo — on some unsloth/trl versions it raises during collation or silently unmasks only the first response per packed block (most target tokens dropped from loss = weak fine-tune, no error). **Before enabling: run a ~200-step smoke test with `PACKING=1` and confirm the loss/masked-token count looks right, then flip it on for the full run.** Off by default so a rebuild never silently trains broken.
  - Full dataset: leave `MAX_SAMPLES` unset (0 = all; v3 used 50k = ~25% coverage). Affordable with packing.
- Speed (v3, no packing): ~3.5 s/it, ~4h15m for 50k. v2 eval: usable(≥3) 84%, good(≥4) 32%, fragments ~2%.
- The tagged format (speaker tags + word-bucket times + temporal + mood + `↩` reply markers) is just different text in the same sample structure — one message per target (bursts removed in v5).

## Export → Ollama
- SFT merges LoRA → 16-bit HF at `<output>/gguf` by default (skip with `--no-merge`). Do NOT do in-process GGUF conversion (OOMs RAM on low-RAM machines).
- `training/scripts/export_gguf.sh` converts the merged HF dir → GGUF `q4_k_m` via cached llama.cpp.
- `training/modelfiles/Modelfile.*` (`FROM …/gguf/model-q4_k_m.gguf`, gemma3 template, stops) → `ollama create jan-diddy-v4 -f training/modelfiles/Modelfile.v4`.
- Real decoding params (temperature/top_p/seed/num_predict) are sent per-request by the engine; Modelfile values are just fallbacks.

## Preference tuning (after SFT)
Consumes preference data built per `DATASET.md` (`build_orpo.py` / `build_kto.py`).
- Run: `training/.venv/bin/python -m training.run orpo` (or `kto`). Base model = `TrainSettings.preference_base` = the current version's SFT output (`outputs_<version>/gguf`) — auto-tracks `TRAIN_VERSION`, no stale hardcode. Params: `ORPO_LR`, `ORPO_BETA`, `ORPO_EPOCHS`, `ORPO_GRAD_ACCUM` (KTO_* likewise).
- **ORPO** (preferred): `trl.ORPOTrainer`, **no reference model** → ~half the memory, batch 1 ok → fits 8 GB.
- **KTO**: **BLOCKED on 8 GB** — crashes at step-0 KL forward with `CUDA driver error: device not ready` (unsloth 2026.6.9 KTO path vs torch 2.10/CUDA 12.8; needs batch≥2). Use ORPO instead, or a bigger GPU.
- Both save LoRA + merged 16-bit → run `training/scripts/export_gguf.sh` on the new output dir.

## Retrain v3 — run order (ONLY on user command)
1. Build the dataset — see `DATASET.md` (re-parse for media → build_finetune → optional dedup/perplexity).
2. `setsid training/.venv/bin/python -m training.run sft > training/train_v3.log 2>&1 </dev/null &` (CUDA/HF env is applied inside `run.py`).
3. `training/scripts/export_gguf.sh` → `ollama create jan-diddy-v3 -f training/modelfiles/Modelfile.v3`
4. **Flip** (atomic, only now): set `PERSONA_FORMAT=tagged` + `OLLAMA_MODEL=jan-diddy-v3` in engine `.env`; `PERSONA_FORMAT=tagged` in bot env; restart engine + rebuild bot.
5. Eval v3 vs v2 (below). If good, later: `build_orpo` → `train_orpo` on accrued new-format flywheel data → v3-orpo.

## Eval (`eval/`)
- `eval/from_dataset.py` samples the val split, generates via the engine → `eval/review.jsonl` for manual 1-5 rating.
- `eval/import_rated.py` writes rating≥`MIN_RATING` rows into `successful_dialogs`.
- `eval/run.py` + `cases.json` — fixed regression scenarios (flags: empty / multiline / @-mentions).
- Compare v3 vs v2 on the same cases; watch usable≥3, good≥4, fragment rate.

## Sequencing rule
Build dataset → train → export → deploy model → THEN flip `PERSONA_FORMAT=tagged` (engine+bot together). Never ship the new serving format before the v3 model is live, or it serves out-of-distribution.
