# Roadmap / Status

Honest state of the jan-diddy overhaul. Legend: ✅ live · 🟡 code-done but gated/not-run · ⬜ not built · ⏳ awaiting the v3 retrain.

## ✅ Live now (bot on local dev stack)
- **Scoring rework** — laughter/engagement vs genuine-negative channels (ironic cringe scores +, not −); ignored-but-active reply → −1; `/q` → +5; delta+total logging. (`app/persona/services/scoring.py`)
- **Flywheel schema** — `successful_dialogs` + `thread_id/user_id/topic` (migration 4).
- **Engine serving** — dynamic temperature, per-mode detection, candidate reranking (k=2), RAG (score≥4), engine-secret auth. Model = `jan-diddy-v2` (flat format).

## 🟡 Code-done, gated behind `PERSONA_FORMAT` (flat→tagged), not active until v3
- Speaker-tagged targets `[from_id mood:x] name:`, reply-chain context, timestamps + gap markers, media placeholders (offline `clean.py` + live `media_listener`).
- Engine tagged path: timestamped transcript, mood prime (raw prefill) + strip.
- Bot: payload `ts/user_id`, `_context_text` tagged render.
- Shared rendering duplicated in both repos (`shared/rendering.py` ↔ `app/persona/services/rendering.py`).

## 🟡 Code-done, run offline when needed
- `parsing/build_finetune.py` (tagged+mood+chain+timestamps, tiny topics dropped), `clean.py` media.
- `parsing/judge_label.py` (LLM-judge → judged.jsonl; needs `JUDGE_MODEL`).
- `parsing/build_orpo.py` + `training/train_orpo.py` (ORPO, no ref model → fits 8GB), `build_kto.py` (blocked on 8GB).
- `parsing/dedup_embed.py`, `parsing/perplexity_filter.py`.
- Docs: `DATASET.md`, `TRAIN.md`, `OPS.md`, `engine/README.md`.

## ✅ / 🟡 Features (built this pass)
- **Command awareness** ✅ — real bot commands listed in `SYSTEM_PROMPT` (persona can point users to them; goes into v3 training).
- **Persona-restyle `/joke` `/predict`** ✅ live — engine `mode=rewrite` + `persona_client.rewrite` (short timeout, fallback to DB original). Quality modest on v2, better on v3.
- **Per-user memory / dossier** 🟡 code-done — `UserProfiles.notes` (migration 5), `parsing/build_dossiers.py` (summarize live `llm.messages` per user → notes; needs `DOSSIER_MODEL`), engine `fetch_dossier` + prompt injection (`Про {user}: …`) on addressed. Run the builder to populate; works flat+tagged.

## ⏳ Awaiting the v3 retrain (only on command)
- Re-parse (for media) → build dataset → `train_qlora` (~4h) → export → `ollama create jan-diddy-v3`.
- Flip `PERSONA_FORMAT=tagged` + `OLLAMA_MODEL=jan-diddy-v3` (engine+bot), restart, eval v3 vs v2.
- Then ORPO on accrued new-format flywheel data; run `build_dossiers` for per-user notes.

## Cleanup / tech-debt
- ✅ **parsing/ grouping** (done): modules grouped by stage — `ingest/` (parse_export, text, clean), `sft/` (build_finetune), `preference/` (build_kto, build_orpo), `labeling/` (judge_label, build_dossiers), `hygiene/` (dedup_embed, perplexity_filter). Each stage's entrypoint runs via `python -m parsing.<group>.<module>` (`__main__` in the module itself — no `run_*` wrappers). Imports + docs updated.
- ✅ **structure / config / lexicon cleanup** (done): engine flattened (`routes`·`service`·`backends`·`retrieval` flat modules + `generation/{prompt,tuning,rerank}`); single config home `shared/configs/` (dataset·persona·parsing·serving, pydantic, `.env`) replacing `shared/config.py` + `engine/config.py` + scattered `os.environ.get`; persona id/name moved to gitignored `.env` (neutral `user0`/`persona` defaults in code); keyword if-chains replaced by data-driven `shared/lexicon.json` + word-boundary matcher (bot mirrored in `app/persona/services/lexicon.{json,py}`); `pyproject` version → `3.0.0` + pinned `[dependency-groups] training`; unit + parity + regression tests (llm 23 pass, bot scoring/render green).
- ✅ **old-version checkpoints** deleted (`outputs_v2/checkpoint-*`); final model kept in `outputs_v2/gguf`.
- ⬜ **Version folders** (deferred, cosmetic): nest runs under `training/runs/vN/{lora,gguf,checkpoints,Modelfile,log}` instead of flat `outputs_vN/`. Needs updating `export_gguf.sh`, `Modelfile.*`, `.env`, `.gitignore`. Do AFTER v3 finishes (can't move an in-use dir).
- ⬜ optional: delete `outputs_v2/gguf/model-f16.gguf` (7.3G intermediate; q4 already in Ollama).

## Known constraints
- KTO blocked on 8GB (unsloth/CUDA) → use ORPO.
- Rendering + lexicon duplicated across repos (no shared package) — edit both (`shared/rendering.py`↔`app/persona/services/rendering.py`, `shared/lexicon.*`↔`app/persona/services/lexicon.*`) on any format/keyword change.
- Everything local; cloud (Railway) untouched in dev.
