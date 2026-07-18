# CLAUDE.md

Guidance for working in this repository.

## What this is

`jan-diddy-llm` — the persona engine + training pipeline for the JánDiddy Telegram bot (Python 3.14, FastAPI, Ollama, pgvector, Poetry). It serves a fine-tuned Gemma-3-4B persona over HTTP and holds the whole offline data → SFT → preference → GGUF pipeline. Version `5.6.0`.

Companion repo: `../jan-diddy` (the bot). It calls this engine at `PERSONA_ENGINE_URL` with header `X-Engine-Secret` (== `ENGINE_SECRET`) and sends per-message `ts`/`user_id`. This repo never touches Telegram; the bot never loads the model.

## Structure

- `engine/` — FastAPI service. `main.py` (app + startup checks), `routes.py` (HTTP + verify_secret), `services/` (`reply.generate_reply` orchestration + `reaction.pick_reaction` emoji), `providers/` (`ollama` + `gemini` persona providers via `get_provider`, + `client` — shared ollama transport `generate/chat/embed/tags`), `retrieval/` (`examples` RAG + `dossiers` profile-lookup + `embed`/`db`), `generation/{prompt,tuning,rerank}.py`, `utils/{text,image}.py`, `schemas/` (base + generate/react/caption, with input caps).
- `shared/` — code shared in spirit with the bot (no shared package — duplicated, see Parity). `rendering.py` (speaker/time/gap line rendering + `strip_speaker_prefix`), `lexicon.{json,py}` (data-driven mood/mode/temperature classifiers + `detect_mood`/`detect_mode`), `prompts.py` (all Ukrainian bot/LLM prompt content — SYSTEM_PROMPT, chat header, per-mode instructions, judge/dossier prompts), `logger.py`, `configs/`.
- `shared/configs/` — pydantic settings split by domain (`base`, `dataset`, `persona`, `serving`, `parsing`, `training`, `eval`), `.env`-overridable via `from shared.configs import persona, serving, …`. No single `settings`. Persona id/name default to neutral `user0`/`persona` in code; real values live only in gitignored `.env`.
- `parsing/` — offline data pipeline, grouped by stage: `ingest/` (parse_export, text, clean), `sft/` (build_finetune), `preference/` (build_orpo, build_kto), `labeling/` (judge_label, build_dossiers, grade — interactive good/bad+mood+mode CLI → `datasets/labeled/grades.jsonl` + DB write-back), `hygiene/` (dedup_embed, perplexity_filter). `inspect_dataset.py` (viewer). Run each via `python -m parsing.<group>.<module>`.
- `training/` — QLoRA + preference training, mirrors parsing layout: `sft/train_qlora.py`, `preference/{train_orpo,train_kto}.py`, each a pure `train(...)`. Single entrypoint `training/run.py` (`python -m training.run {sft|orpo|kto} [--smoke/--resume/--no-merge/--export-gguf]`) — no `.sh` wrappers. Hyperparams in `shared/configs/training.py` (`TrainSettings`, version-derived output dirs) + runtime env in `EnvSettings`. Shell helpers in `training/scripts/` (`setup_training_venv.sh` — rebuild the disposable `.venv` via uv from the pinned `[dependency-groups] training`; `export_gguf.sh`; `rebuild_dataset.sh`); `modelfiles/Modelfile.*`. Runs land in `training/outputs_vN/`.
- `eval/` — `from_dataset.py` (val→engine, in-distribution v5 tagged parse), `rate.py` (interactive 1-5 rater), `import_rated.py`, `run.py` + `cases.json`. Config via `shared/configs/eval.py`.

## Conventions

- **No comments in code — none.** Prefer self-explanatory code + type hints. Empty decorated bodies use `...`. This holds for configs and scripts too.
- Config is read via the split `shared.configs` objects, never scattered `os.environ.get`.
- No `print()` — log via `from shared.logger import logger`. Log messages in English; Ukrainian belongs only to bot/LLM prompt content, which lives in `shared/prompts.py`, not inline in logic.
- Keyword classifiers (mood/mode/temperature) are data — edit `shared/lexicon.json`, not if-chains. Matching is word-boundary (`shared/lexicon.py`).
- The training stack lives in a **separate `training/.venv`** (plain pip — torch/unsloth CUDA wheels poetry won't resolve). The engine/parsing run in the poetry venv. `pyproject` `[dependency-groups] training` is the version record, not a poetry-installable group.

## Persona format (gated)

`PERSONA_FORMAT` (`flat` | `tagged`) selects serving format. `tagged` is the v4 format: context lines `[from_id] name · <rel_time>: text` where `<rel_time>` is a **word bucket** (`щойно/недавно/давно/дуже давно`, no digits), gap markers `— велика пауза —`, media placeholders, a `Зараз <час доби>, <день тижня>, <місяць>.` temporal note, `↩<parent>` reply markers, and `[стікер <emoji>]` media placeholders; targets `[from_id mood:x] display: text` (one message per target — bursts removed in v5); engine primes the persona line via raw `/api/generate` prefill and strips it back off, resolves @-mentions → per-user dossiers. Format changes must edit **both repos** (`shared/rendering.py` ↔ bot `app/persona/services/rendering.py`) — see the parity table in `docs/DATASET.md`. (v5 code is landed; the model flip is gated on the retrain — `docs/ROADMAP.md`.)

## Commands

- Full local stack (db + redis + engine + bot): `./dev.sh` (Ctrl+C stops all). Points the engine at the local pgvector mirror on `:5433`.
- Tests: `poetry run pytest` (31 pass — rendering/parity/regression/engine).
- Train / export / deploy: see `docs/TRAIN.md` (run order is strict — build → train → export → deploy model → THEN flip `PERSONA_FORMAT`).

## Docs map

`docs/DATASET.md` (data pipeline + scoring + parity), `docs/TRAIN.md` (QLoRA/ORPO/export/eval), `docs/SPECS.md` (hardware + training runs + serving footprints), `docs/OPS.md` (running the stack), `engine/README.md` (serving internals), `docs/ROADMAP.md` (honest status — current serving = stock `gemma4:12b`; last fine-tune = v5). Keep docs in sync with code on any change.
