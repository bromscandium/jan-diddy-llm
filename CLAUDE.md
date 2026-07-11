# CLAUDE.md

Guidance for working in this repository.

## What this is

`jan-diddy-llm` — the persona engine + training pipeline for the JánDiddy Telegram bot (Python 3.14, FastAPI, Ollama, pgvector, Poetry). It serves a fine-tuned Gemma-3-4B persona over HTTP and holds the whole offline data → SFT → preference → GGUF pipeline. Version `4.0.0`.

Companion repo: `../jan-diddy` (the bot). It calls this engine at `PERSONA_ENGINE_URL` with header `X-Engine-Secret` (== `ENGINE_SECRET`) and sends per-message `ts`/`user_id`. This repo never touches Telegram; the bot never loads the model.

## Structure

- `engine/` — FastAPI service. `main.py` (app), `routes.py` (HTTP + persona prime/strip + k-candidate path), `service.py` (orchestration: mood, dossier, build_prompt), `backends.py` (Ollama `/api/generate` raw prefill + Gemini), `retrieval.py` (RAG + `fetch_dossier`), `schemas.py`, `generation/{prompt,tuning,rerank}.py`.
- `shared/` — code shared in spirit with the bot (no shared package — duplicated, see Parity). `rendering.py` (speaker/time/gap line rendering + `strip_speaker_prefix`), `mood.py`, `lexicon.{json,py}` (data-driven mood/mode/temperature classifiers), `configs/`.
- `shared/configs/` — pydantic settings split by domain (`base`, `dataset`, `persona`, `serving`, `parsing`), `.env`-overridable via `from shared.configs import persona, serving, …`. No single `settings`. Persona id/name default to neutral `user0`/`persona` in code; real values (`user768717304`/`bromscandium`) live only in gitignored `.env`.
- `parsing/` — offline data pipeline, grouped by stage: `ingest/` (parse_export, text, clean), `sft/` (build_finetune), `preference/` (build_orpo, build_kto), `labeling/` (judge_label, build_dossiers), `hygiene/` (dedup_embed, perplexity_filter). Run each via `python -m parsing.<group>.<module>`.
- `training/` — QLoRA + preference training, mirrors parsing layout: `sft/train_qlora.py`, `preference/{train_orpo,train_kto}.py`. `export_gguf.sh` + `Modelfile.*` at the root. Runs land in `training/outputs_vN/`.
- `eval/` — `from_dataset.py`, `import_rated.py`, `run.py` + `cases.json`.

## Conventions

- **No comments in code — none.** Prefer self-explanatory code + type hints. Empty decorated bodies use `...`. This holds for configs and scripts too.
- Config is read via the split `shared.configs` objects, never scattered `os.environ.get`.
- Keyword classifiers (mood/mode/temperature) are data — edit `shared/lexicon.json`, not if-chains. Matching is word-boundary (`shared/lexicon.py`).
- The training stack lives in a **separate `training/.venv`** (plain pip — torch/unsloth CUDA wheels poetry won't resolve). The engine/parsing run in the poetry venv. `pyproject` `[dependency-groups] training` is the version record, not a poetry-installable group.

## Persona format (gated)

`PERSONA_FORMAT` (`flat` | `tagged`) selects serving format. `tagged` is the v4 format: context lines `[from_id] name · <rel_time>: text` where `<rel_time>` is a **word bucket** (`щойно/недавно/давно/дуже давно`, no digits), gap markers `— велика пауза —`, media placeholders, a `Зараз <час доби>, <день тижня>.` temporal note, and same-author bursts joined by `‖`; targets `[from_id mood:x] display: text`; engine primes the persona line via raw `/api/generate` prefill and strips it back off, resolves @-mentions → per-user dossiers. Format changes must edit **both repos** (`shared/rendering.py` ↔ bot `app/persona/services/rendering.py`) — see the parity table in `DATASET.md`. (v4 code is landed; the v4 model flip is gated on the retrain — `ROADMAP.md`.)

## Commands

- Full local stack (db + redis + engine + bot): `./dev.sh` (Ctrl+C stops all). Points the engine at the local pgvector mirror on `:5433`.
- Tests: `poetry run pytest` (23 pass — rendering/parity/regression).
- Train / export / deploy: see `TRAIN.md` (run order is strict — build → train → export → deploy model → THEN flip `PERSONA_FORMAT`).

## Docs map

`DATASET.md` (data pipeline + scoring + parity), `TRAIN.md` (QLoRA/ORPO/export/eval), `OPS.md` (running the stack), `engine/README.md` (serving internals), `ROADMAP.md` (honest status — v3 model live; v4 code landed, rebuild+retrain gated). Keep docs in sync with code on any change.
