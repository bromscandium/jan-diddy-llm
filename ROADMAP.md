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

## 🟡 Code-done — but NOT runnable yet (preconditions unmet, checked 2026-07-11)
Blockers common to the DB/flywheel-fed scripts:
- **`.env` `DATABASE_URL` points at CLOUD Railway**, not local `:5433`. Parsing scripts read `parsing.DATABASE_URL` → would read/write PROD. Must override to local before any run (cloud stays untouched).
- **Flywheel just wiped, barely re-accrued** — local `:5433` has ~93 `llm.messages`, 74 `successful_dialogs`, 4 `user_profiles`. Far too sparse for dossiers/preference sets.
- **Aux-model assignment (decided 2026-07-11):** `DOSSIER_MODEL=gemma-3-4b-it` (reuse the SFT base — already pulled, holds UA), **mood-labeling → `gemma-3-1b-it`** (cheap 5-class classify, pull ~0.8GB), `JUDGE_MODEL` stays a **different family** — `llama3.1:8b` or Gemini. **Rule: never judge Gemma outputs with a Gemma** — self-preference bias poisons the ORPO/KTO signal. So dossier/mood need no llama pull; only the judge does (`ollama pull llama3.1:8b` ~4.7GB) when preference tuning runs.

Per-script status:
- `parsing/build_finetune.py` (tagged+mood+chain+timestamps), `clean.py` media — runnable (used for v3; rerun for v4).
- `parsing/dedup_embed.py`, `parsing/perplexity_filter.py` — runnable now on `datasets/finetune/train.jsonl`, but that's the **v3** dataset which v4 replaces → don't run until v4's dataset exists.
- `parsing/build_dossiers.py` — **blocked**: needs users with ≥`DOSSIER_MIN_MESSAGES`=100 msgs; only 93 total exist → 0 qualify. Run when flywheel grows + `llama3.1:8b` pulled + DB local.
- `parsing/judge_label.py`, `build_orpo.py`, `build_kto.py` (+ `training/preference/train_orpo.py`) — **blocked**: 74 dialogs too sparse for a preference set; need model pulled + DB local. `build_kto` also blocked on 8GB at train time. Run after flywheel accrues (see Preference-tuning section).
- Docs: `DATASET.md`, `TRAIN.md`, `OPS.md`, `engine/README.md` — done.

## ✅ / 🟡 Features (built this pass)
- **Command awareness** ✅ — real bot commands listed in `SYSTEM_PROMPT` (persona can point users to them; goes into v3 training).
- **Persona-restyle `/joke` `/predict`** ✅ live — engine `mode=rewrite` + `persona_client.rewrite` (short timeout, fallback to DB original). Quality modest on v2, better on v3.
- **Per-user memory / dossier** 🟡 code-done, **not yet populated** — `UserProfiles.notes` (migration 5), `parsing/build_dossiers.py`, engine `fetch_dossier` + prompt injection (`Про {user}: …`) on addressed. Builder blocked on preconditions (see the 🟡 section above: DB local + flywheel ≥100 msgs/user + `llama3.1:8b`). Works flat+tagged once notes exist.

## ✅ v3 shipped — eval + findings
- Dataset rebuilt (media placeholders, 205,922 pairs, tiny topics dropped) → trained → deployed (above).
- **Eval (v3 vs v2, `eval/run.py`):** with `ts`/`user_id` (as the bot sends) v3 is coherent & in-character; the plain harness (no `ts`/`user_id`) makes v3 look worse (OOD) — harness cases need `ts`/`user_id` for a fair test.
- **KNOWN ISSUE — numeric/topic bias:** v3 tends to start replies with a number and fixate on one topic (e.g. iot). Data targets are clean (0.8% digit-start); root cause is the **per-line numeric timestamps `· N хв тому`** flooding context with digits. Not a data bug — a format side-effect.

## ⬜ Eval harness — OOD, unfair to tagged (fix before trusting eval numbers)
- **Both harnesses feed the tagged model out-of-distribution**, so `review.jsonl` looks dumber than the live bot really is:
  - `run.py` + `cases.json`: hand-written cases use tiny fake `user_id`s (1–6) and send NO `ts`/`user_id` per message. Synthetic names, no reply-chain — written for flat v2.
  - `from_dataset.py`: reads the real tagged val context but `_parse_context` splits on `": "`, discarding the `[from_id]` tag + timestamp, and `_call` sends no `ts`/`user_id` → the tagged context is flattened back to bare `username/text` (double-mangled).
- **Fix (deferred):** parse each tagged val line back into `{username, user_id, ts}` — regex `^\[(user\d+)\] (name)( · <rel>)?: text$`, skip gap lines, invert `relative_time` buckets (`щойно/N хв/год/дн тому` → ts offset from a synthetic now) — then send structured messages so the engine re-renders the identical training transcript. Same idea for `cases.json` (add real `ts`/`user_id`).
- Note: this OOD is a v3-format artifact; once v4 uses word-bucket times (below) the ts-inversion simplifies (bucket words, no digits).
- Cleanup done: removed stray `eval/review.jsonl` + `run50.log` (generated, gitignored).

## 🟡 v4 — CODE DONE, pending rebuild + retrain (implemented 2026-07-11)
Bundled: format fix + dataset hygiene + training efficiency + mentions→identity. All code landed + 29 llm tests green + bot parity verified byte-for-byte + build_finetune spot-check passed (0 bot targets, persona ×3 oversample, bursts joined by `‖`, temporal note present, no numeric times). Full plan: `~/.claude/plans/imperative-enchanting-nebula.md`.
- ✅ **Word-bucket times** — `shared/rendering.py` both repos: `relative_time` → `щойно/недавно/давно/дуже давно`; `gap_marker` → `— велика пауза —`. No digits.
- ✅ **Temporal fields** — `time_of_day`/`day_of_week`/`temporal_note` (Europe/Bratislava, DST, word-valued) injected per-example in `build_finetune` + serve `build_prompt` (tagged only). System prompt softened `студентський` → time-neutral.
- ✅ **Dataset hygiene** — `BOT_EXCLUDE_ID=user8150451385` dropped in `clean.py` + `build_finetune` (self-training loop); persona `user768717304` oversampled ×`PERSONA_OVERSAMPLE=3` (16.7% → ~35-40%); dedup_embed to run on the rebuilt set.
- ✅ **Multi-message bursts** — same-author consecutive joined by `‖` (`BURST_WINDOW_SEC=90`, `BURST_MAX=3`); bot has `BURST_SEP` to split on send (send-path split still TODO in bot).
- ✅ **Mentions→identity** — `build_identity.py` → gitignored `shared/identity.json` (11/268 handles resolved, 182 users); engine `_collect_dossiers` resolves @-mentions → `fetch_dossier` → `Про @X: …`.
- ✅ **Training efficiency** — `train_qlora.py` `RESPONSES_ONLY=1` (default) + `PACKING=0` (default off — packing+response-only is fragile; smoke-test before enabling, see TRAIN.md); leave `MAX_SAMPLES` unset for full data.
- ✅ **Code-review pass (2026-07-11)** — 15 findings triaged; fixed the real ones: batched per-mention dossier fetch into one query (`fetch_dossiers`, `ANY($1)`); persona excluded from mention-dossier; `(?<!\w)@` so emails don't resolve; identity cache no longer freezes an empty map; burst skip-paths advance `i+=1` (recover topic-opening targets); temporal note anchors on context ts (train↔serve parity); `build_identity` guards `int()`; PACKING default off; bot `listener` now splits `‖` into separate messages. Security-review: clean (no exploitable vulns).
- ⬜ **REMAINING (gated, GPU/long):** clear `datasets/clean/` → rebuild (`parse_export`→`build_identity`→`build_finetune`→`dedup_embed`) → full retrain (no resume) → `export_gguf.sh` → `ollama create jan-diddy-v4` → deploy → flip engine → bot rebuild (PERSONA_FORMAT=tagged + burst-split + media_listener). Then eval v4 vs v3 (fix OOD harness first).
- ⬜ **Optional (not yet):** decoding tune (repeat_penalty/temperature) vs topic fixation; add "ти бот"/"я бот" to NEGATIVE scoring lexicon; situational grounding (`calendar.json`/`world.json`) serve-side.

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
