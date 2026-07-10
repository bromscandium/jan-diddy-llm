# jan-diddy-llm

LLM persona engine + dataset/training tooling for the **jan-diddy** Telegram persona bot (a passive listener that lives in its own repo). This repo turns real chat logs into a fine-tuned persona model and serves it as a FastAPI HTTP service (`POST /v1/generate-reply`) that the bot calls.

## Docs
- **`DATASET.md`** — data pipeline: parse → clean (media placeholders) → speaker/mood/timestamp-tagged training pairs, scoring/flywheel, preference datasets.
- **`TRAIN.md`** — QLoRA SFT, export → Ollama, ORPO/KTO, the v3 retrain run order + `PERSONA_FORMAT` flip.
- **`engine/README.md`** — serving: request flow, dynamic temperature, per-mode/mood, RAG, reranking, priming, auth.
- **`OPS.md`** — runbook: `dev.sh`, local dev DB, gotchas.
- **`ROADMAP.md`** — what's live / gated / awaiting retrain / not built.

## Layout
```
datasets/     ALL data (gitignored — private chats): dirty/ (raw exports) · clean/ · finetune/ · orpo/ · kto/
shared/       config, logger, persona, rendering, mood — used across phases
parsing/      exports → clean → training pairs; judge/dossier/dedup/perplexity tooling
training/     QLoRA fine-tune (train_qlora), preference tuning (train_orpo/kto), GGUF export, Modelfiles
engine/       FastAPI persona service (see engine/README.md)
eval/         eval harness (cases + from-dataset sampling)
```

## Quick start (local, full stack)
```bash
./dev.sh    # local pgvector DB + redis + engine + bot, tails logs, Ctrl+C stops all
```
See `OPS.md` for details and gotchas.

## Dataset → model (summary; full steps in DATASET.md / TRAIN.md)
```bash
poetry run python -m parsing.ingest.run_parse    # dirty/ -> clean/ (media kept as [фото]/[стікер]/…)
poetry run python -m parsing.sft.run_build    # clean/ -> datasets/finetune/train.jsonl (tagged + mood + reply-chain + timestamps)
# then train per TRAIN.md -> ollama create jan-diddy-v3 -> flip PERSONA_FORMAT=tagged
```

## Persona format
The engine serves two formats gated by `PERSONA_FORMAT` (`flat` = current v2, `tagged` = v3: speaker tags + timestamps + mood). Train and serve formats are coupled — flip only with the matching model. Config in `shared/config.py` + `engine/config.py`.
