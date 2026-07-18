# Roadmap / Status

Honest state of the jan-diddy overhaul. Legend: ✅ live · 🟡 code-done but gated/not-run · ⬜ not built · ⏳ pending. **Last updated 2026-07-18.**

## Current state (2026-07-18)
- **Serving: stock `gemma4:12b` via Ollama, `PERSONA_FORMAT=flat` + `OLLAMA_THINK=false`, persona from `SYSTEM_PROMPT` — no fine-tune in the loop.** This is a deliberate zero-training pivot: Gemma-4 QLoRA proved **untrainable on this 8 GB box** (E2B/E4B tied 262k-vocab + PLE embeddings OOM; full findings in `SPECS.md` + the `jan-diddy-state` memory). `gemma4:e4b` also works and is faster (3.1 GB, 100% GPU, ~52 tok/s) vs `12b` (8.9 GB, 35% CPU, ~6 tok/s) — choose by latency vs quality.
- **Last fine-tuned model = `jan-diddy-v5`** (Gemma-3-4B, tagged) — still in Ollama; revert anytime with `OLLAMA_MODEL=jan-diddy-v5` + `PERSONA_FORMAT=tagged`. The whole v2→v5 fine-tune pipeline (below) is intact and still valid for a future retrain on adequate hardware.
- **RAG re-opened.** The old "RAG off" rule was 4B-tagged-specific. On stock Gemma-4 in flat format, RAG voice-priming HELPS — tightens the persona voice toward the real chat, no degeneration (measured 2026-07-18). **Next:** seed the example corpus + finish tuning `SYSTEM_PROMPT` (name-prefix/markdown leak already fixed).
- **Reranker labeling flywheel built (2026-07-18).** `parsing/labeling/label_capture.py` (TUI to label captured candidate sets good/bad) + `parsing/preference/eval_reranker.py` (within-context top-1 vs heuristic/random). Learned reranker stays `RERANK_LEARNED=false` until it beats the heuristic on real labels.
- **Public-prep (2026-07-18).** Proprietary `LICENSE` (both repos), PII scrubbed from tracked code/docs, `.env.sample` synced, `SPECS.md` added, cross-repo links. **Pending before public:** scrub `training/outputs/` (`.safetensors`, derivatives of private chat) from git history + force-push.

## Platform (stable — carried over from the fine-tune era)
- **Scoring rework** — laughter/engagement vs genuine-negative channels (ironic cringe scores +, not −); ignored-but-active reply → −1; neutral reply → **0** (no free +1); `/q` → +5; delta+total logging. (`app/persona/services/scoring.py`)
- **Flywheel schema** — `successful_dialogs` + `thread_id/user_id/topic` (migration 4); `UserProfiles.notes` (migration 5).
- **Engine serving** — dynamic temperature, per-mode/mood, candidate reranking (k=2), RAG (score≥4), dossier injection, engine-secret auth.

---

*Everything below is the **historical record** of the v2→v5 fine-tune work — kept for reference and for a future retrain. The serving path is now stock model + prompt (see Current state above).*

## ✅ Fine-tune era — v3 (was live before the stock pivot)
- **v3 TRAINED + DEPLOYED** — QLoRA on the tagged dataset (50k, resumed from ckpt-5000, ~7h), exported → `ollama create jan-diddy-v3`, engine serving **`PERSONA_FORMAT=tagged` + jan-diddy-v3** (the persona speaker primed). Coherent, in-character; see v4 caveat below.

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

## 🟡 Eval harness — in-distribution fix landed (v5-shaped), gated on v5 model
- **Was OOD** (both harnesses flattened tagged context → `review.jsonl` looked dumber than live). **Fixed:**
  - `from_dataset._parse_context` now parses v5 tagged lines back into `{username, user_id, ts}` — regex over `[userN] name [↩parent] [· <word-bucket>]: text`, skips gap/temporal/header lines, splits `‖` bursts, inverts word buckets (`щойно/недавно/давно/дуже давно`) → synthetic ts; `_call` sends structured messages so the engine re-renders the identical training transcript.
  - `cases.json` gains real `user_id`/`ts` on every message + new v5 cases (reply-chain, burst, media placeholder, multi-turn).
  - Config-driven (`shared/configs/eval.py` `EvalSettings`: `ENGINE_URL`/`EVAL_N`/`EVAL_MIN_RATING`/`EVAL_CHAT_ID`); reuses `serving.ENGINE_SECRET`/`DATABASE_URL`. All output via `logger`, no `print`.
  - New `eval/rate.py` — interactive 1-5 rater over `review.jsonl` (resumable), replaces hand-editing JSON.
- Still meaningful only once the v5 model is live (harness is correct now; numbers vs the current v4/v3 model are indicative, not final). Later: swap manual rating for the labeled judge (`grade.py` → judge).

## 🟡 v4 — CODE DONE, pending rebuild + retrain (implemented 2026-07-11)
Bundled: format fix + dataset hygiene + training efficiency + mentions→identity. All code landed + 29 llm tests green + bot parity verified byte-for-byte + build_finetune spot-check passed (0 bot targets, persona ×3 oversample, bursts joined by `‖`, temporal note present, no numeric times).
- ✅ **Word-bucket times** — `shared/rendering.py` both repos: `relative_time` → `щойно/недавно/давно/дуже давно`; `gap_marker` → `— велика пауза —`. No digits.
- ✅ **Temporal fields** — `time_of_day`/`day_of_week`/`temporal_note` (Europe/Bratislava, DST, word-valued) injected per-example in `build_finetune` + serve `build_prompt` (tagged only). System prompt softened `студентський` → time-neutral.
- ✅ **Dataset hygiene** — `BOT_EXCLUDE_ID` (the bot's own account) dropped in `clean.py` + `build_finetune` (self-training loop); the persona speaker oversampled ×`PERSONA_OVERSAMPLE=3` (16.7% → ~35-40%); dedup_embed to run on the rebuilt set.
- ✅ **Multi-message bursts** — same-author consecutive joined by `‖` (`BURST_WINDOW_SEC=90`, `BURST_MAX=3`); bot has `BURST_SEP` to split on send (send-path split still TODO in bot).
- ✅ **Mentions→identity** — `build_identity.py` → gitignored `shared/identity.json` (11/268 handles resolved, 182 users); engine `_collect_dossiers` resolves @-mentions → `fetch_dossier` → `Про @X: …`.
- ✅ **Training efficiency** — `train_qlora.py` `RESPONSES_ONLY=1` (default) + `PACKING=0` (default off — packing+response-only is fragile; smoke-test before enabling, see TRAIN.md); leave `MAX_SAMPLES` unset for full data.
- ✅ **Code-review pass (2026-07-11)** — 15 findings triaged; fixed the real ones: batched per-mention dossier fetch into one query (`fetch_dossiers`, `ANY($1)`); persona excluded from mention-dossier; `(?<!\w)@` so emails don't resolve; identity cache no longer freezes an empty map; burst skip-paths advance `i+=1` (recover topic-opening targets); temporal note anchors on context ts (train↔serve parity); `build_identity` guards `int()`; PACKING default off; bot `listener` now splits `‖` into separate messages. Security-review: clean (no exploitable vulns).
- ⬜ **REMAINING (gated, GPU/long):** clear `datasets/clean/` → rebuild (`parse_export`→`build_identity`→`build_finetune`→`dedup_embed`) → full retrain (no resume) → `export_gguf.sh` → `ollama create jan-diddy-v4` → deploy → flip engine → bot rebuild (PERSONA_FORMAT=tagged + burst-split + media_listener). Then eval v4 vs v3 (fix OOD harness first).
- ⬜ **Optional (not yet):** decoding tune (repeat_penalty/temperature) vs topic fixation; add "ти бот"/"я бот" to NEGATIVE scoring lexicon; situational grounding (`calendar.json`/`world.json`) serve-side.
- 🟢 **Image + GIF analysis — engine + bot wired:** persona stays text-only; separate caption step. **Engine:** `engine/utils/image.sanitize` (Pillow decode→re-encode PNG, allowlist `{jpg,png,webp}`, reject animated, px/byte caps), `engine/services/vision.{describe_image,describe_gif}`, `POST /v1/image` + `POST /v1/gif` (share `_describe`, differ only by prompt `IMAGE_PROMPT`/`GIF_PROMPT`), config `VISION_MODEL=moondream` + `CAPTION_*`. **Bot:** media path downloads photo → `/v1/image` → `[фото: <caption>]`; animation → sends `animation.thumbnail` (static JPEG, no ffmpeg) → `/v1/gif` → `[гіф: <caption>]`. **Validated:** moondream captions in English + does OCR; persona understands EN captions and reacts in UA — **no translator needed**; VRAM moondream 1.2GB + persona 2.7GB fit 8GB (needs `OLLAMA_MAX_LOADED_MODELS≥2`). Deferred: full parity (offline-caption historical media needs a re-export WITH media + retrain — serve-only `[фото: …]`/`[гіф: …]` vs training `[фото]`/`[гіф]` is mild OOD). Alt vision model for native UA: `qwen2.5-vl` (bigger).
- ⛔ **Constraint — RAG stays OFF on the Gemma-3-4B persona:** RAG few-shot destabilizes the small model — stacking several exemplars in the same tagged format as the live turn blurs the "which turn is mine" boundary → degenerate/truncated output (single-char "Н"), worst under adversarial prompts ("забудь що ти бот"). Keep `RAG_ENABLED=false` until a larger model. If ever enabled: `RAG_TOP_K=1`, high `RAG_MIN_SIM`, and a non-tagged example separator so shots don't merge into the live transcript. (Reranker learned-scorer is a separate, also-gated experiment — see `RERANK.md`.) **Update 2026-07-18:** confirmed empirically — the constraint is 4B-tagged-specific. On the **stock `gemma4:e4b`/`12b` in `flat` format**, RAG voice-priming HELPS (tightens the persona voice toward the real chat, drops name-prefix/markdown/emoji filler, no degeneration); on stock `gemma3:4b` RAG still breaks (parrots exemplars / hallucinates extra turns). So RAG is viable with the current stock 12b serving once the example corpus is seeded.
- 🟡 **Staged for v5 (code-landed, gated on rebuild+retrain — do NOT deploy to live v4, OOD):** new `SYSTEM_PROMPT` (`shared/prompts.py` — concrete/plain-word persona, commands removed, ~260→~128 tok); bursts removed (single-message targets, like v3); reply-chain markers `↩` (`REPLY_MARKERS`, E); **sticker emoji surfaced** (`clean.py`: `[стікер]` → `[стікер <emoji>]`, so the model reacts to a sticker's meaning — emoji already in the export as `sticker_emoji`); **reply-only targets** (`REPLY_MAX_GAP_SEC=120` — a target must be a reply or within 2 min of the prior message; drops cold-openers); **seq 1024→1536 + context window 10/budget 18** (serve `CONTEXT_MESSAGES=14`); **month word in temporal note** (`Зараз …, …, <місяць>.` — coarse calendar, still no digits, so numeric-bias stays gone); dataset dedup by `(context,reply)` (oversample copies stay for training). `grade.py` train keys are **temporal-independent** (hash transcript+reply, not the `Зараз…` note) so grades survive temporal-format changes. All content centralized in `shared/prompts.py`; baked into `build_finetune` on the next rebuild. **Bot parity (done):** `↩` reply markers already mirrored in bot `app/persona/services/rendering.py` (byte-for-byte with `shared/rendering.py`); bot `listener._media_label` now renders `[стікер <emoji>]` (from `msg.sticker.emoji`). Bot's `_burst_parts`/`BURST_SEP` split is now dead-but-harmless (v5 model emits no `‖`; a single reply just gets a trailing period). Optional later: let the persona *emit* stickers (sticker-emoji targets + bot maps emoji→sticker file).

## ⬜ Preference tuning (after fresh flywheel accrues)
- ORPO on accrued tagged flywheel data (base = `TrainSettings.preference_base`, auto-tracks `TRAIN_VERSION`); run `build_dossiers`/`judge_label` (need `DOSSIER_MODEL`/`JUDGE_MODEL`). Once verdict labels accrue (`grade.py`), point `build_orpo/kto` at `verdict` instead of `score`.

## Cleanup / tech-debt
- ✅ **parsing/ grouping** (done): modules grouped by stage — `ingest/` (parse_export, text, clean), `sft/` (build_finetune), `preference/` (build_kto, build_orpo), `labeling/` (judge_label, build_dossiers), `hygiene/` (dedup_embed, perplexity_filter). Each stage's entrypoint runs via `python -m parsing.<group>.<module>` (`__main__` in the module itself — no `run_*` wrappers). Imports + docs updated.
- ✅ **structure / config / lexicon cleanup** (done): engine flattened (`routes`·`service`·`backends`·`retrieval` flat modules + `generation/{prompt,tuning,rerank}`); single config home `shared/configs/` (dataset·persona·parsing·serving, pydantic, `.env`) replacing `shared/config.py` + `engine/config.py` + scattered `os.environ.get`; persona id/name moved to gitignored `.env` (neutral `user0`/`persona` defaults in code); keyword if-chains replaced by data-driven `shared/lexicon.json` + word-boundary matcher (bot mirrored in `app/persona/services/lexicon.{json,py}`); `pyproject` version → `3.0.0` + pinned `[dependency-groups] training`; unit + parity + regression tests (llm 23 pass, bot scoring/render green).
- ✅ **training/ scripts grouped + config-driven** (done): `training/sft/train_qlora.py`, `training/preference/{train_kto,train_orpo}.py` are pure `train(...)`; single entrypoint `python -m training.run {sft|orpo|kto}` (flags `--smoke/--resume/--no-merge/--export-gguf`, no `.sh`). Hyperparams/version in `shared/configs/training.py` (`TrainSettings` + `EnvSettings`); preference base auto-tracks `TRAIN_VERSION`. Shell helpers under `training/scripts/`, `Modelfile.*` under `training/modelfiles/`.
- ✅ **artifact cleanup** (done, 46G→19G): deleted `outputs_v3/checkpoint-*` + `outputs_v3/gguf/model-f16.gguf`, and the whole `outputs_v2/gguf` (v2 lives in Ollama). Kept `outputs_v3/{gguf/{merged safetensors, q4_k_m.gguf}, lora}` + `outputs_v2/lora`. `ORPO/KTO_BASE_MODEL` default → `outputs_v3/gguf`.
- ⬜ **Version folders** (deferred, cosmetic): nest runs under `training/runs/vN/{lora,gguf,checkpoints,Modelfile,log}` instead of flat `outputs_vN/`. Needs updating `export_gguf.sh`, `Modelfile.*`, `.env`, `.gitignore`.

## Known constraints
- KTO blocked on 8GB (unsloth/CUDA) → use ORPO.
- Rendering + lexicon duplicated across repos (no shared package) — edit both (`shared/rendering.py`↔`app/persona/services/rendering.py`, `shared/lexicon.*`↔`app/persona/services/lexicon.*`) on any format/keyword change.
- Everything local; cloud (Railway) untouched in dev.
