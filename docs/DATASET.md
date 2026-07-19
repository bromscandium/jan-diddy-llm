# Dataset Pipeline

How jan-diddy's data is built and scored — from raw Telegram export to training-ready JSONL and flywheel preference data. **Training/serving is separate — see `TRAIN.md`.** Formats are shared with the bot repo; any change edits both — see Parity. **No code comments anywhere.**

## Overview
```
Telegram export (result.json)
  → parse_export.py        reconstruct topics + reply graph
  → clean.py               filter + MEDIA PLACEHOLDERS ([фото]/[стікер]/…), is_media flag
  → build_finetune.py      reply-chain context + timestamps + speaker+mood-tagged targets;
                           tiny topics dropped → train.jsonl / val.jsonl
  → (dedup_embed.py)       optional semantic near-dup removal
  → (perplexity_filter.py) optional noise cut
Live chat (bot)
  → llm.messages / llm.successful_dialogs   flywheel: replies + scores
  → judge_label.py         LLM-judge densifies labels → judged.jsonl
  → build_kto.py / build_orpo.py            preference datasets
```

## Canonical formats (single source: `shared/rendering.py`, `shared/lexicon.py`, `shared/prompts.py`)
- **Context line**: `[<from_id>] <display> · <rel_time>: <text>` — rel_time is a **word bucket, no digits** (`щойно` <1min / `недавно` <1h / `давно` <1d / `дуже давно`). Gap line `— велика пауза —` when consecutive Δ ≥ `GAP_THRESHOLD_MIN`. **(v4: was numeric `N хв тому` — digits flooded context and drove a numeric/topic-fixation bias; word buckets keep the staleness signal with no digits.)**
- **Temporal note**: one line `Зараз <час доби>, <день тижня>, <місяць>.` prepended to the user turn — `time_of_day`/`day_of_week` from the target's real `ts` in `Europe/Bratislava` (DST-aware, word-valued). Dense per-example signal (varies), unlike the constant system prompt.
- **Target**: `[<from_id> mood:<m>] <display>: <text>` — mood via `detect_mood` (`shared/lexicon.py`; ∈ toxic/nerd/funny/based/sad/empathy/boring/angry/lovely/neutral). **One message = one target** (bursts removed in v5 — like v3; the model generates a single reply within the token budget).
- **Media**: non-text kept as `[фото]/[стікер <emoji>]/[гіф]/[голосове]/[відео]/[аудіо]` (context only, never a target). Stickers surface their `sticker_emoji` so the model can react to the sticker's meaning.
- **Speaker identity**: stable `from_id` (`user{N}`, == bot runtime `user_id`), NOT the renameable display name.
- The format is consumed at inference/flywheel too (gated `PERSONA_FORMAT`, flat|tagged) — see `TRAIN.md` for the flip.

## Parsing & cleaning
- `parse_export.py`: two-pass — build topic roots (`topic_created`) + reply graph, resolve each message's topic by walking replies (default `General`).
- `clean.py`: drops service/via_bot/link/URL/`/command`/too-short **text** **and messages from `BOT_EXCLUDE_ID`** (the bot's own account — v4 hygiene, stops the model self-training on its past outputs); keeps **media** as placeholders with `is_media=True`. Record: `id, topic, from, from_id, ts, reply_to, text, is_media`.

## Context construction (`build_finetune.py`)
- `_build_context`: walk `reply_to` ancestry up to `REPLY_CHAIN_DEPTH` (same topic, ts≤target) + last `CONTEXT_WINDOW` ambient, dedup by id, sort (ts,id), truncate to `CONTEXT_BUDGET_MESSAGES`. (72.5% of messages have `reply_to` → chain matters.)
- Targets: every non-media message (also skipping `BOT_EXCLUDE_ID`) passing length/symbol filters, tagged `[from_id mood] display:` (one message per target). All authors are targets; **the persona voice (`PERSONA_SPEAKER_ID`) is oversampled ×`PERSONA_OVERSAMPLE`** into train (was 16.7% of targets → muddy collective voice; oversample sharpens it). Oversampling is train-only.
- Split: `val` if `id % round(1/VAL_RATIO) == 0`, else `train`. Exact dedup by `hash(context,target)`.
- Tiny topics (< `TOPIC_MIN_MESSAGES`) dropped (e.g. ASAP=9, FII=295); General (~48%) kept.

## Identity map & mentions (`build_identity.py` → `shared/identity.json`, gitignored PII)
- `build_identity.py` scans the export → `handle_to_id` (@username → telegram user_id, resolved where a `@handle` normalizes to a known display/`mention_name` alias; seeded with the persona) + `id_to_display`. @-mentions are **kept** in SFT data (identity co-occurrence signal for future person-training).
- Serve-time: engine resolves @-mentions in the incoming turn via the map → `fetch_dossier(user_id)` → injects `Про @X: …` for mentioned users (not just the addressed target).

## Scoring (flywheel — `jan-diddy/app/persona/services/scoring.py`)
- Two channels: **laughter/engagement** (ахах/ор/ржу/база/😂🔥) vs **genuine-negative** (не смішно/нудно/тупо/🤮). Insult banter (хуйня/кринж/🤡) is **ambiguous** — does NOT penalize when laughter present (fixes ironic-cringe mislabeling).
- **Ignored = weak-negative (−1)**: a reply with no reaction after the window, in an active chat, is finalized to −1 (the "boring" class); quiet chat not punished. `/q` → +5.
- Row created at reply time (score 0), mutated by signals, swept for ignore. `successful_dialogs` has `thread_id/user_id/topic` (migration 4).

## Preference datasets
- `judge_label.py`: `JUDGE_MODEL` (local Ollama, now `qwen2.5:7b` — a **non-Gemma** judge to avoid self-preference; was `llama3.1:8b`) or Gemini rates (context,reply) → `judged.jsonl`.
- `build_kto.py`: unpaired good(≥`KTO_GOOD_MIN`=4)/bad(≤`KTO_BAD_MAX`=−1) → `{prompt,completion,label}`.
- `build_orpo.py`: pairs (chosen good / rejected bad) matched by nearest context (bge-m3); judge score blended via `_combined`; per-user cap `ORPO_MAX_PER_USER` (counters bias overfit). Run on new-format flywheel data (post-flip).

## Hygiene (optional)
- `dedup_embed.py`: normalized dedup always; embedding near-dup (bge-m3, `DEDUP_SIM`) when `DEDUP_EMBED_MAX` set. Logs what's dropped — no silent truncation.
- `perplexity_filter.py`: drop top `PPL_DROP_PCT`% highest-perplexity samples (heavy, GPU).

## Config knobs (`shared/configs/`)
Split by domain (pydantic, `.env`-overridable via `from shared.configs import dataset, persona, parsing`):
- **dataset**: `CONTEXT_WINDOW=10`, `REPLY_CHAIN_DEPTH=6`, `CONTEXT_BUDGET_MESSAGES=18`, `TOPIC_MIN_MESSAGES=500`, `MIN_MESSAGE_LEN=2`, `VAL_RATIO=0.02`, `BOT_EXCLUDE_ID`, `PERSONA_OVERSAMPLE=3`, `REPLY_MAX_GAP_SEC=120`. (v5: window widened for seq 1536.) **Target filter**: a message is a target only if it's a **reply** — has `reply_to` OR within `REPLY_MAX_GAP_SEC` of the previous message; isolated cold-openers after a silence are context-only.
- **persona**: `GAP_THRESHOLD_MIN=30`, `MOOD_TOKENS=true`, `TEMPORAL_NOTE=true`, `TEMPORAL_TZ=Europe/Bratislava`, `PERSONA_SPEAKER_ID/DISPLAY` (neutral defaults in code — `user0`/`persona`; real values only in gitignored `.env`).
- **parsing**: `OLLAMA_URL`, `EMBED_MODEL`, `DATABASE_URL`, `ORPO_*`, `KTO_*`, `JUDGE_*` (`JUDGE_MODEL=qwen2.5:7b`), `DOSSIER_*` (`DOSSIER_MODEL=gemma4:e4b`), `MEMORY_*` (`MEMORY_MODEL=gemma4:e4b`, `MEMORY_DAY_LIMIT=400`, `MEMORY_MAX_LEN=400`, `MEMORY_NUM_CTX=16384`), `DEDUP_*`, `PPL_*`.

## Chat memory (`llm.chat_memory`, `parsing/labeling/build_memory.py`)
Per-chat daily recap table `llm.chat_memory(chat_id, thread_id, day, summary)` (bot Tortoise model `ChatMemory`; needs an `aerich migrate`). The engine `services/memory.refresh` backfills every missing `(chat_id, thread_id)` day — active days get an LLM summary (per-person actions captured), empty days a "nothing happened / don't remember" placeholder. Built via `python -m parsing.labeling.build_memory [YYYY-MM-DD]` (default = full backfill) or the bot's nightly job. Served back via `retrieval/memory.fetch_memory` when `MEMORY_ENABLED` — see `engine/README.md`.

Keyword classifiers (mood/mode/temperature) are data-driven: `shared/lexicon.json` + word-boundary matcher `shared/lexicon.py` (`detect_mood`, `detect_mode`, `pick_temperature`). Bot mirrors it in `app/persona/services/lexicon.{json,py}`.

## Parity — format must match across repos (verified byte-for-byte)
| Concern | Train (`build_finetune`) | Serve (`engine/prompt.py`) | Flywheel (`bot _context_text`) | Preference (`build_orpo`) |
|---|---|---|---|---|
| Context line + gap + word-bucket rel-time | ✓ | ✓ | ✓ | ✓ |
| Temporal note `Зараз …` | user turn | build_prompt (tagged) | — | — |
| Speaker `[from_id] name` + mood | target | prime+strip | context | completion |
| Reply marker `↩<parent>` (v5, `REPLY_MARKERS`) | context | context (tagged) | context | — |
| Media placeholders (incl. `[стікер <emoji>]`) | clean.py | live media_listener | live media_listener | — |
Rendering is duplicated: `shared/rendering.py` (llm) and `app/persona/services/rendering.py` (bot) — no shared package; **edit both** (`relative_time`/`gap_marker`/`render_line` reply-marker mirrored; temporal helpers are llm-only since the bot doesn't assemble the served prompt). Bot must render incoming stickers as `[стікер <emoji>]` to match.

## Build order
1. `python -m parsing.ingest.parse_export` → clean (with media, bot-excluded). **Clear `datasets/clean/` first on a format change** — `_load_clean` merges all versions by id, so stale files would reintroduce excluded messages.
2. `python -m parsing.ingest.build_identity` → `shared/identity.json` (once; for serve-time mention→dossier)
3. `python -m parsing.sft.build_finetune` → train.jsonl / val.jsonl
4. optional: `parsing.hygiene.dedup_embed`, `parsing.hygiene.perplexity_filter`

→ then train per **`TRAIN.md`**.
