# Specs

Single source of truth for hardware, training runs, and serving footprints. Numbers are measured on the dev box; keep this file updated instead of scattering specs across other docs.

## Hardware
- **GPU:** NVIDIA RTX 5060 Laptop, **8 GB VRAM** (Blackwell, compute capability `12.0` / `sm_120`).
- **Effective usable VRAM ≈ 7.4 GB** (WSL2 baseline holds ~0.5 GB).
- **OS:** WSL2 (Linux 6.6), Windows host. The WSL ext4 lives inside a `.vhdx` on Windows `C:` — deleting inside WSL does not shrink `C:` until the vhdx is compacted (`wsl --shutdown` + `Optimize-VHD`). Watch `C:` free space during large pulls/downloads.
- **CUDA:** toolkit 12.8, torch `2.10.0+cu128`, Triton 3.6.0, xFormers 0.0.35.

## Training stack
- Runs in a **separate `training/.venv`** (uv/pip, disposable — rebuild via `training/scripts/setup_training_venv.sh`). Not the poetry venv.
- Pinned in `pyproject.toml [dependency-groups] training`: `unsloth==2026.7.3`, `torch==2.10.0`, `transformers==5.5.0`, `trl==0.24.0`, `bitsandbytes==0.49.2`, `peft==0.19.1`, `accelerate==1.14.0`, `datasets==4.3.0`, `xformers==0.0.35`, `triton==3.6.0`.
- Mandatory env: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `HF_HUB_DISABLE_XET=1`, `HF_HUB_ENABLE_HF_TRANSFER=0` (applied by `EnvSettings.apply()`).

## Fine-tune runs (QLoRA on `unsloth/gemma-3-4b-it`)
QLoRA r=16 on `q/k/v/o + gate/up/down`, `RESPONSES_ONLY=1`, `PACKING=0` (unsloth skips packing for gemma-3 — processor-based/multimodal). ~50k samples per run.

| ver | format | max_seq | batch × grad_accum | approx time | notes |
|---|---|---|---|---|---|
| v2 | flat (`username: text`) | 2048 | 2 × — | — | eval: usable≥3 84%, good≥4 32% |
| v3 | tagged | 2048 | 2 × ? | ~4–7 h (resumed from ckpt-5000) | ~3.5 s/it |
| v4 | tagged | 1024 | 4 × 2 | resumed twice (env teardowns) | loss 3.5 → 1.5 |
| v5 | tagged (word-buckets, `↩`, single-msg) | 1536 | 2 × 4 | — | current last fine-tune |

- Export: LoRA → merged 16-bit HF → GGUF `q4_k_m` via `training/scripts/export_gguf.sh` (cached llama.cpp).

## Serving footprints (Ollama, text inference)
| model | on-disk | VRAM (loaded) | GPU/CPU split | speed |
|---|---|---|---|---|
| `jan-diddy-v5` (fine-tuned gemma-3-4b, q4_k_m) | 2.5 GB | ~2.7 GB | 100% GPU | fast |
| `gemma4:e4b` (stock, **current serving**) | 9.6 GB | 3.1 GB | 100% GPU | ~52 tok/s (~1 s/reply) |
| `gemma4:12b` (stock) | 8.9 GB | 8.9 GB | 35% CPU / 65% GPU | ~6.3 tok/s (~5 s/reply) |
- **Everything now runs on one resident chat model — stock `gemma4:e4b`** (multimodal): persona replies, emoji reactions, **vision** (photo + gif captions), memory summaries, and dossiers all run on `gemma4:e4b`. Because vision reuses the same resident model, there is **no separate vision-model load and no VRAM swap**. The offline preference **judge** is deliberately a **non-Gemma** model (`JUDGE_MODEL=qwen2.5:7b`, pulled only for preference tuning) — a Gemma judging Gemma would self-prefer and poison the ORPO/KTO signal.
- Aux model kept resident: only `bge-m3` (embed/RAG, ~1.2 GB) — a different model class, not replaceable by gemma. `moondream` (vision) and `llama3.1:8b` (judge/dossier) are **no longer used** — removed from the Ollama install; the only resident Ollama models are `gemma4:e4b` + `bge-m3` (plus the `jan-diddy-v*` fine-tune registrations). Keep `OLLAMA_MAX_LOADED_MODELS=2`.
- Stock Gemma-4 needs `OLLAMA_THINK=false` (else thinking mode eats the token budget → empty replies).
- Offline hygiene still uses HF (not Ollama) `unsloth/gemma-3-4b-it` for perplexity filtering (`PPL_MODEL`, unchanged).

## Gemma-4 QLoRA investigation (2026-07-16) — NOT trainable on this 8 GB box
- Root cause: E2B/E4B are edge-arch with **tied 262k-vocab embeddings + Per-Layer Embeddings (PLE)**, unquantized, that dominate the footprint.
- E2B text tower alone = **6.55 GB just to load**; full multimodal load is rejected (accelerate spills 4-bit layers to CPU, bitsandbytes forbids 4-bit on CPU).
- Even unsloth `text_only=True` + `offload_embedding=True` + `device_map={"":0}` loads at **7.30 GB** → the training step OOMs at fused cross-entropy.
- `Gemma4ClippableLinear` also breaks raw peft (unsloth required for any Gemma-4 LoRA).
- **Verdict:** train on gemma-3-4b locally, or rent a ≥24 GB cloud GPU for E4B. GGUF caveat (training-side, for a merged fine-tune GGUF): llama.cpp E2B/E4B GGUF drops PLE from the forward pass → degraded output; dense 12B GGUF is clean. **Note:** this did NOT block serving — the **stock `gemma4:e4b` from Ollama serves fine**, vision included (tested: describes images in Ukrainian, reads text/OCR). The caveat is specific to a locally-merged-and-converted E4B GGUF, not the stock Ollama pull.

## Switching the served model (when testing)
Edit the engine env (`.env` / `.env.dev`), then restart the engine. Both formats are train/serve-coupled — flip only with the matching model. (Code defaults in `shared/configs/serving.py` are `OLLAMA_MODEL=jan-diddy` / `VISION_MODEL=moondream`; the live values below come from `.env`.)
- **Stock Gemma-4 (current):** `OLLAMA_MODEL=gemma4:e4b` (or `gemma4:12b`) · `VISION_MODEL=gemma4:e4b` · `PERSONA_FORMAT=flat` · `OLLAMA_THINK=false` (required — else thinking eats the token budget → empty replies) · optionally `RAG_ENABLED=true` once the example corpus is seeded (`python -m parsing.rag.seed`).
- **Fine-tuned `jan-diddy-v5`:** `OLLAMA_MODEL=jan-diddy-v5` · `PERSONA_FORMAT=tagged` · leave `OLLAMA_THINK` unset/empty (gemma-3 has no thinking mode).
- Back up the env before a flip: `cp .env.dev .env.dev.bak.<label>` (e.g. `.preGemma4`), so a revert is one `cp` away.
- Speed reference (this box): e4b ~52 tok/s (100% GPU), 12b ~6 tok/s (35% CPU offload), v5 fast (100% GPU). See the serving-footprints table above.
- Disk/model state: `training/outputs_v5/` is trimmed to just `lora/` (the GGUF + merged safetensors were deleted — v5 is recoverable by re-merging the LoRA adapter).
