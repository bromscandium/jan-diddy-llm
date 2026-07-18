# jan-diddy-llm

LLM persona engine + dataset/training tooling for the **jan-diddy** Telegram persona bot (a passive listener that lives in [its own repo](https://github.com/bromscandium/jan-diddy)). This repo turns real chat logs into a fine-tuned persona model and serves it as a FastAPI HTTP service (`POST /v1/text`) that the bot calls.

## Language
This project is built for **Ukrainian**. The persona is trained on Ukrainian-language chat data and is focused entirely on producing Ukrainian output. Ukrainian identifiers, keywords, lexicon entries, prompt content, and any Ukrainian strings that appear anywhere in the code, logs, or config are intentional and reflect the target language.

## License
Proprietary — all rights reserved. See [LICENSE](LICENSE). No use, copying, or distribution without the author's prior written consent.

## Docs
- **`docs/DATASET.md`** — data pipeline: parse → clean (media placeholders) → speaker/mood/timestamp-tagged training pairs, scoring/flywheel, preference datasets.
- **`docs/TRAIN.md`** — QLoRA SFT (packing/response-only), export → Ollama, ORPO/KTO, the v4 retrain run order + `PERSONA_FORMAT` flip.
- **`docs/SPECS.md`** — hardware, VRAM budget, per-version training runs, and serving footprints (incl. the Gemma-4-on-8GB findings).
- **`engine/README.md`** — serving: request flow, dynamic temperature, per-mode/mood, RAG, reranking, priming, auth.
- **`docs/OPS.md`** — runbook: `dev.sh`, local dev DB, gotchas.
- **`docs/ROADMAP.md`** — what's live / gated / awaiting retrain / not built.

## Layout
```
datasets/     ALL data (gitignored — private chats): dirty/ (raw exports) · clean/ · finetune/ · orpo/ · kto/
shared/       configs/ (dataset·persona·parsing·serving), lexicon (json+matcher), logger, persona, rendering, mood
parsing/      exports → clean → training pairs; judge/dossier/dedup/perplexity tooling
engine/       routes · service · providers · retrieval · schemas · generation/{prompt,tuning,rerank}
training/     QLoRA fine-tune (train_qlora), preference tuning (train_orpo/kto), GGUF export, Modelfiles
engine/       FastAPI persona service (see engine/README.md)
eval/         eval harness (cases + from-dataset sampling)
```

## Quick start (local, full stack)
```bash
./dev.sh    # local pgvector DB + redis + engine + bot, tails logs, Ctrl+C stops all
```
See `docs/OPS.md` for details and gotchas.

## Dataset → model (summary; full steps in docs/DATASET.md / docs/TRAIN.md)
```bash
poetry run python -m parsing.ingest.parse_export    # dirty/ -> clean/ (media kept as [фото]/[стікер]/…, bot account excluded)
poetry run python -m parsing.ingest.build_identity  # -> shared/identity.json (@handle -> user_id, for mention dossiers)
poetry run python -m parsing.sft.build_finetune    # clean/ -> datasets/finetune/train.jsonl (tagged + mood + reply-chain + word-bucket times + temporal + persona oversample; one message per target)
# then train per docs/TRAIN.md -> ollama create jan-diddy-v4 -> flip PERSONA_FORMAT=tagged
```

## Persona format
The engine serves two formats gated by `PERSONA_FORMAT` (`flat` = legacy v2, `tagged` = **v4/v5**: speaker tags + word-bucket relative times (no digits) + a temporal note (час доби/день тижня/місяць, no digits) + mood + media placeholders (incl. `[стікер <emoji>]`) + `↩` reply markers + @-mention→dossier; single-message replies). Train and serve formats are coupled — flip only with the matching model (gated on the retrain, see `docs/ROADMAP.md`). Config lives in the `shared/configs/` package (`dataset` · `persona` · `parsing` · `serving` · `training` · `eval`), all `.env`-overridable; bot/LLM prompt content in `shared/prompts.py`.
