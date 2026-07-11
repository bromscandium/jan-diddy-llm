# Training & Serving

How jan-diddy's model is trained, exported, and deployed. Data pipeline is separate — see `DATASET.md`. **No code comments anywhere.**

## Hardware / constraints
RTX 5060 Laptop, **8 GB VRAM**, WSL2. Everything must fit 8 GB. Gotchas:
- Always export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — without it WSL2 sysmem-fallback tanks speed (3.5 → 72 s/it).
- Launch long jobs with `setsid <py> ... > log 2>&1 </dev/null &` (plain `nohup` dies on the shell-snapshot bug before python starts).
- HF downloads stall on the Xet CDN → `HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0`.
- Ollama model thrash: keep `OLLAMA_MAX_LOADED_MODELS=2` so bge-m3 (RAG/judge) and the LLM coexist.
- The training stack lives in a separate `training/.venv` (plain pip — torch/unsloth are CUDA wheels poetry won't resolve cleanly). Its exact pinned combo (unsloth/torch/trl/transformers/…) is recorded in `pyproject.toml` `[dependency-groups] training` as the source-of-truth version record; provision the venv per the unsloth install docs, not `poetry install`.

## SFT — QLoRA (`training/sft/train_qlora.py`)
- unsloth `FastLanguageModel`, 4-bit QLoRA on `unsloth/gemma-3-4b-it`; frozen base + LoRA (r=16) on `q/k/v/o + gate/up/down`; only adapters train.
- `SFTTrainer` on chat-templated `{system,user,assistant}` samples (system folded into user via `_fold_system`).
- Env knobs: `BASE_MODEL`, `OUTPUT_DIR`, `MAX_SEQ_LENGTH=2048`, `EPOCHS=1`, `LORA_R=16`, `LEARNING_RATE=2e-4`, `BATCH_SIZE=2`, `GRAD_ACCUM=4` (eff. 8), `MAX_SAMPLES`. `RESUME_FROM_CHECKPOINT=auto` to resume.
- **v4 efficiency (measured: examples are short — median ~340 tok, p99 ~776 — vs seq 2048, so most of each sequence was padding):**
  - `RESPONSES_ONLY=1` (default) → `train_on_responses_only(trainer, "<start_of_turn>user\n", "<start_of_turn>model\n")` masks loss to the assistant reply only (was training on full system+context+reply) → gradient focuses on generation, less over-learning of context artifacts (timestamps). This is the main quality lever.
  - `PACKING=0` (**default off — deliberate**): `PACKING=1` sets `SFTConfig(packing=True)` (~×4-5 fewer steps by packing short chat examples per 2048 block), BUT packing + `train_on_responses_only` is a known-fragile combo — on some unsloth/trl versions it raises during collation or silently unmasks only the first response per packed block (most target tokens dropped from loss = weak fine-tune, no error). **Before enabling: run a ~200-step smoke test with `PACKING=1` and confirm the loss/masked-token count looks right, then flip it on for the full run.** Off by default so a rebuild never silently trains broken.
  - Full dataset: leave `MAX_SAMPLES` unset (0 = all; v3 used 50k = ~25% coverage). Affordable with packing.
- Speed (v3, no packing): ~3.5 s/it, ~4h15m for 50k. v2 eval: usable(≥3) 84%, good(≥4) 32%, fragments ~2%.
- The tagged format (speaker tags + word-bucket times + temporal + mood + bursts) is just different text in the same sample structure — the only `train_qlora.py` changes are the packing/response-only toggles above.

## Export → Ollama
- `training/sft/train_qlora.py` merges LoRA → 16-bit HF at `OUTPUT_DIR/gguf` (`MERGE_16BIT=1`). Do NOT do in-process GGUF conversion (OOMs RAM on low-RAM machines).
- `training/export_gguf.sh` converts the merged HF dir → GGUF `q4_k_m` via cached llama.cpp.
- `training/Modelfile.*` (`FROM …/gguf/model-q4_k_m.gguf`, gemma3 template, stops) → `ollama create jan-diddy-v3 -f Modelfile`.
- Real decoding params (temperature/top_p/seed/num_predict) are sent per-request by the engine; Modelfile values are just fallbacks.

## Preference tuning (after SFT)
Consumes preference data built per `DATASET.md` (`build_orpo.py` / `build_kto.py`).
- **ORPO** (`training/preference/train_orpo.py`, preferred): `trl.ORPOTrainer`, **no reference model** → ~half the memory, `BATCH_SIZE=1` ok → should fit 8 GB. Base = SFT model (`ORPO_BASE_MODEL=training/outputs_v3/gguf`). Env: `ORPO_LR=8e-6`, `ORPO_BETA=0.1`, `ORPO_EPOCHS=1`, `GRAD_ACCUM=8`.
- **KTO** (`training/preference/train_kto.py`): **BLOCKED on 8 GB** — crashes at step-0 KL forward with `CUDA driver error: device not ready` (unsloth 2026.6.9 KTO path vs torch 2.10/CUDA 12.8; needs batch≥2). Use ORPO instead, or a bigger GPU.
- Both save LoRA + merged 16-bit → run `export_gguf.sh` on the new `OUTPUT_DIR`.

## Retrain v3 — run order (ONLY on user command)
1. Build the dataset — see `DATASET.md` (re-parse for media → build_finetune → optional dedup/perplexity).
2. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid <poetry-py> -m training.sft.train_qlora > training/train_v3.log 2>&1 </dev/null &`
3. `training/export_gguf.sh` → `ollama create jan-diddy-v3 -f training/Modelfile.v3`
4. **Flip** (atomic, only now): set `PERSONA_FORMAT=tagged` + `OLLAMA_MODEL=jan-diddy-v3` in engine `.env`; `PERSONA_FORMAT=tagged` in bot env; restart engine + rebuild bot.
5. Eval v3 vs v2 (below). If good, later: `build_orpo` → `train_orpo` on accrued new-format flywheel data → v3-orpo.

## Eval (`eval/`)
- `eval/from_dataset.py` samples the val split, generates via the engine → `eval/review.jsonl` for manual 1-5 rating.
- `eval/import_rated.py` writes rating≥`MIN_RATING` rows into `successful_dialogs`.
- `eval/run.py` + `cases.json` — fixed regression scenarios (flags: empty / multiline / @-mentions).
- Compare v3 vs v2 on the same cases; watch usable≥3, good≥4, fragment rate.

## Sequencing rule
Build dataset → train → export → deploy model → THEN flip `PERSONA_FORMAT=tagged` (engine+bot together). Never ship the new serving format before the v3 model is live, or it serves out-of-distribution.
