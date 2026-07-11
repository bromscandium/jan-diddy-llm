# Roadmap / Status

Honest state of the jan-diddy overhaul. Legend: ✅ live · 🟡 code-done but gated/not-run · ⬜ not built · ⏳ pending.

## ✅ Live now (bot on local dev stack)
- **v3 TRAINED + DEPLOYED** — QLoRA on the tagged dataset (50k, resumed from ckpt-5000, ~7h), exported → `ollama create jan-diddy-v3`, engine serving **`PERSONA_FORMAT=tagged` + jan-diddy-v3** (speaker `user768717304`/bromscandium primed). Coherent, in-character; see v4 caveat below.
- **Scoring rework** — laughter/engagement vs genuine-negative channels (ironic cringe scores +, not −); ignored-but-active reply → −1; neutral reply → **0** (no free +1); `/q` → +5; delta+total logging. (`app/persona/services/scoring.py`)
- **Flywheel schema** — `successful_dialogs` + `thread_id/user_id/topic` (migration 4); `UserProfiles.notes` (migration 5). **Flywheel DB wiped clean** (successful_dialogs/bot_replies/messages/user_profiles + Redis) → fresh collection with fixed scoring; cloud untouched.
- **Engine serving** — dynamic temperature, per-mode/mood, candidate reranking (k=2), RAG (score≥4, currently empty post-wipe), dossier injection, engine-secret auth.

## ✅ Tagged format — ACTIVE on v3
- Speaker-tagged targets `[from_id mood:x] name:`, reply-chain context, timestamps + gap markers, media placeholders (offline `clean.py` + live `media_listener`).
- Engine tagged path: timestamped transcript, mood prime (raw prefill) + strip.
- Bot: payload `ts/user_id`, `_context_text` tagged render (bot needs `PERSONA_FORMAT=tagged` on next rebuild to render stored context tagged + activate media_listener).
- Shared rendering duplicated in both repos (`shared/rendering.py` ↔ `app/persona/services/rendering.py`).

## 🟡 Code-done, run offline when needed
- `parsing/build_finetune.py` (tagged+mood+chain+timestamps, tiny topics dropped), `clean.py` media.
- `parsing/judge_label.py` (LLM-judge → judged.jsonl; needs `JUDGE_MODEL`).
- `parsing/build_orpo.py` + `training/preference/train_orpo.py` (ORPO, no ref model → fits 8GB), `build_kto.py` (blocked on 8GB).
- `parsing/dedup_embed.py`, `parsing/perplexity_filter.py`.
- Docs: `DATASET.md`, `TRAIN.md`, `OPS.md`, `engine/README.md`.

## ✅ / 🟡 Features (built this pass)
- **Command awareness** ✅ — real bot commands listed in `SYSTEM_PROMPT` (persona can point users to them; goes into v3 training).
- **Persona-restyle `/joke` `/predict`** ✅ live — engine `mode=rewrite` + `persona_client.rewrite` (short timeout, fallback to DB original). Quality modest on v2, better on v3.
- **Per-user memory / dossier** 🟡 code-done — `UserProfiles.notes` (migration 5), `parsing/build_dossiers.py` (summarize live `llm.messages` per user → notes; needs `DOSSIER_MODEL`), engine `fetch_dossier` + prompt injection (`Про {user}: …`) on addressed. Run the builder to populate; works flat+tagged.

## ✅ v3 shipped — eval + findings
- Dataset rebuilt (media placeholders, 205,922 pairs, tiny topics dropped) → trained → deployed (above).
- **Eval (v3 vs v2, `eval/run.py`):** with `ts`/`user_id` (as the bot sends) v3 is coherent & in-character; the plain harness (no `ts`/`user_id`) makes v3 look worse (OOD) — harness cases need `ts`/`user_id` for a fair test.
- **KNOWN ISSUE — numeric/topic bias:** v3 tends to start replies with a number and fixate on one topic (e.g. iot). Data targets are clean (0.8% digit-start); root cause is the **per-line numeric timestamps `· N хв тому`** flooding context with digits. Not a data bug — a format side-effect.

## ⬜ v4 — format fix (word-bucket timestamps)
- Replace numeric times in `shared/rendering.py`: `· N хв тому` → `· щойно/недавно/давно/дуже давно`; `— пауза N хв —` → `— велика пауза —`. No digits → kills the numeric bias, keeps staleness signal.
- Optionally tune decoding (repeat_penalty / temperature) to reduce topic fixation; add "ти бот"/"я бот" to NEGATIVE scoring lexicon.
- Then: rebuild dataset → retrain v4 → redeploy. (Format change ⇒ full retrain, no resume.)

## ⬜ Preference tuning (after fresh flywheel accrues)
- ORPO on accrued tagged flywheel data (`ORPO_BASE_MODEL=training/outputs_v3/gguf`); run `build_dossiers`/`judge_label` (need `DOSSIER_MODEL`/`JUDGE_MODEL`).

## Cleanup / tech-debt
- ✅ **parsing/ grouping** (done): modules grouped by stage — `ingest/` (parse_export, text, clean), `sft/` (build_finetune), `preference/` (build_kto, build_orpo), `labeling/` (judge_label, build_dossiers), `hygiene/` (dedup_embed, perplexity_filter). Each stage's entrypoint runs via `python -m parsing.<group>.<module>` (`__main__` in the module itself — no `run_*` wrappers). Imports + docs updated.
- ✅ **structure / config / lexicon cleanup** (done): engine flattened (`routes`·`service`·`backends`·`retrieval` flat modules + `generation/{prompt,tuning,rerank}`); single config home `shared/configs/` (dataset·persona·parsing·serving, pydantic, `.env`) replacing `shared/config.py` + `engine/config.py` + scattered `os.environ.get`; persona id/name moved to gitignored `.env` (neutral `user0`/`persona` defaults in code); keyword if-chains replaced by data-driven `shared/lexicon.json` + word-boundary matcher (bot mirrored in `app/persona/services/lexicon.{json,py}`); `pyproject` version → `3.0.0` + pinned `[dependency-groups] training`; unit + parity + regression tests (llm 23 pass, bot scoring/render green).
- ✅ **training/ scripts grouped** (done): `training/sft/train_qlora.py`, `training/preference/{train_kto,train_orpo}.py` (matching `parsing/` layout); run via `python -m training.sft.train_qlora`. `export_gguf.sh` + `Modelfile.*` stay at `training/` root.
- ✅ **artifact cleanup** (done, 46G→19G): deleted `outputs_v3/checkpoint-*` + `outputs_v3/gguf/model-f16.gguf`, and the whole `outputs_v2/gguf` (v2 lives in Ollama). Kept `outputs_v3/{gguf/{merged safetensors, q4_k_m.gguf}, lora}` + `outputs_v2/lora`. `ORPO/KTO_BASE_MODEL` default → `outputs_v3/gguf`.
- ⬜ **Version folders** (deferred, cosmetic): nest runs under `training/runs/vN/{lora,gguf,checkpoints,Modelfile,log}` instead of flat `outputs_vN/`. Needs updating `export_gguf.sh`, `Modelfile.*`, `.env`, `.gitignore`.

## Known constraints
- KTO blocked on 8GB (unsloth/CUDA) → use ORPO.
- Rendering + lexicon duplicated across repos (no shared package) — edit both (`shared/rendering.py`↔`app/persona/services/rendering.py`, `shared/lexicon.*`↔`app/persona/services/lexicon.*`) on any format/keyword change.
- Everything local; cloud (Railway) untouched in dev.
