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

## Canonical formats (single source: `shared/rendering.py`, `shared/mood.py`)
- **Context line**: `[<from_id>] <display> · <rel_time>: <text>` — rel_time anchored to the reply moment (`щойно`/`N хв тому`/`N год тому`/`N дн тому`). Gap line `— пауза N хв —` when consecutive Δ ≥ `GAP_THRESHOLD_MIN`.
- **Target**: `[<from_id> mood:<m>] <display>: <text>` — mood ∈ {toxic, nerd, funny, based, neutral} via `detect_mood`.
- **Media**: non-text kept as `[фото]/[стікер]/[гіф]/[голосове]/[відео]/[аудіо]` (context only, never a target).
- **Speaker identity**: stable `from_id` (`user{N}`, == bot runtime `user_id`), NOT the renameable display name.
- The format is consumed at inference/flywheel too (gated `PERSONA_FORMAT`, flat|tagged) — see `TRAIN.md` for the flip.

## Parsing & cleaning
- `parse_export.py`: two-pass — build topic roots (`topic_created`) + reply graph, resolve each message's topic by walking replies (default `General`).
- `clean.py`: drops service/via_bot/link/URL/`/command`/too-short **text**; keeps **media** as placeholders with `is_media=True`. Record: `id, topic, from, from_id, ts, reply_to, text, is_media`.

## Context construction (`build_finetune.py`)
- `_build_context`: walk `reply_to` ancestry up to `REPLY_CHAIN_DEPTH` (same topic, ts≤target) + last `CONTEXT_WINDOW` ambient, dedup by id, sort (ts,id), truncate to `CONTEXT_BUDGET_MESSAGES`. (72.5% of messages have `reply_to` → chain matters.)
- Targets: every non-media message passing length/symbol filters, tagged `[from_id mood] display:`. All authors are targets; inference voice chosen separately (`TRAIN.md`).
- Split: `val` if `id % round(1/VAL_RATIO) == 0`, else `train`. Exact dedup by `hash(context,target)`.
- Tiny topics (< `TOPIC_MIN_MESSAGES`) dropped (e.g. ASAP=9, FII=295); General (~48%) kept.

## Scoring (flywheel — `jan-diddy/app/persona/services/scoring.py`)
- Two channels: **laughter/engagement** (ахах/ор/ржу/база/😂🔥) vs **genuine-negative** (не смішно/нудно/тупо/🤮). Insult banter (хуйня/кринж/🤡) is **ambiguous** — does NOT penalize when laughter present (fixes ironic-cringe mislabeling).
- **Ignored = weak-negative (−1)**: a reply with no reaction after the window, in an active chat, is finalized to −1 (the "boring" class); quiet chat not punished. `/q` → +5.
- Row created at reply time (score 0), mutated by signals, swept for ignore. `successful_dialogs` has `thread_id/user_id/topic` (migration 4).

## Preference datasets
- `judge_label.py`: `JUDGE_MODEL` (local Ollama e.g. llama3.1:8b) or Gemini rates (context,reply) → `judged.jsonl`.
- `build_kto.py`: unpaired good(≥`KTO_GOOD_MIN`=4)/bad(≤`KTO_BAD_MAX`=−1) → `{prompt,completion,label}`.
- `build_orpo.py`: pairs (chosen good / rejected bad) matched by nearest context (bge-m3); judge score blended via `_combined`; per-user cap `ORPO_MAX_PER_USER` (counters bias overfit). Run on new-format flywheel data (post-flip).

## Hygiene (optional)
- `dedup_embed.py`: normalized dedup always; embedding near-dup (bge-m3, `DEDUP_SIM`) when `DEDUP_EMBED_MAX` set. Logs what's dropped — no silent truncation.
- `perplexity_filter.py`: drop top `PPL_DROP_PCT`% highest-perplexity samples (heavy, GPU).

## Config knobs (`shared/configs/`)
Split by domain (pydantic, `.env`-overridable via `from shared.configs import dataset, persona, parsing`):
- **dataset**: `CONTEXT_WINDOW=6`, `REPLY_CHAIN_DEPTH=6`, `CONTEXT_BUDGET_MESSAGES=12`, `TOPIC_MIN_MESSAGES=500`, `MIN_MESSAGE_LEN=2`, `VAL_RATIO=0.02`.
- **persona**: `GAP_THRESHOLD_MIN=30`, `MOOD_TOKENS=true`, `PERSONA_SPEAKER_ID/DISPLAY` (neutral defaults in code — `user0`/`persona`; real values only in gitignored `.env`).
- **parsing**: `OLLAMA_URL`, `EMBED_MODEL`, `DATABASE_URL`, `ORPO_*`, `KTO_*`, `JUDGE_*`, `DOSSIER_*`, `DEDUP_*`, `PPL_*`.

Keyword classifiers (mood/mode/temperature) are data-driven: `shared/lexicon.json` + word-boundary matcher `shared/lexicon.py` (`detect_mood`, `detect_mode`, `pick_temperature`). Bot mirrors it in `app/persona/services/lexicon.{json,py}`.

## Parity — format must match across repos (verified byte-for-byte)
| Concern | Train (`build_finetune`) | Serve (`engine/prompt.py`) | Flywheel (`bot _context_text`) | Preference (`build_orpo`) |
|---|---|---|---|---|
| Context line + gap + rel-time | ✓ | ✓ | ✓ | ✓ |
| Speaker `[from_id] name` + mood | target | prime+strip | context | completion |
| Media placeholders | clean.py | live media_listener | live media_listener | — |
Rendering is duplicated: `shared/rendering.py` (llm) and `app/persona/services/rendering.py` (bot) — no shared package; **edit both**.

## Build order
1. `python -m parsing.ingest.parse_export` → clean (with media)
2. `python -m parsing.sft.build_finetune` → train.jsonl / val.jsonl
3. optional: `parsing.hygiene.dedup_embed`, `parsing.hygiene.perplexity_filter`

→ then train per **`TRAIN.md`**.
