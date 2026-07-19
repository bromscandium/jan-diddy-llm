# engine/ — LLM Persona Engine

FastAPI microservice: `POST /v1/text` takes recent chat messages and returns one short in-character reply. Backend-agnostic via `MODEL_BACKEND`: **ollama** (current serving = stock `gemma4:e4b`) or **gemini** (fallback). Only the bot may call it — see auth.

## Layout
```
engine/
├── main.py              FastAPI app + lifespan
├── routes/              health.py (/health), inference.py (/v1/text · /v1/react · /v1/image · /v1/gif), data.py (/v1/dossiers/refresh · /v1/memory/refresh)
├── schemas/             base (ChatMessage, ReplyTarget + input caps) + generate/react/caption + refresh request/response
├── services/
│   ├── reply.py         generate_reply orchestration (prime/strip, dossiers, memory, candidates, echo-strip)
│   ├── reaction.py      pick_reaction: LLM picks one emoji from REACT_EMOJIS (or none)
│   ├── vision.py        describe_image / describe_gif: sanitize → VISION_MODEL → 1-line Ukrainian caption
│   ├── memory.py        refresh: backfill per-(chat,thread) day-summaries into llm.chat_memory
│   └── dossier.py       refresh: rebuild per-user profile notes
├── providers/           persona providers: ollama (raw prefill) + gemini via get_provider() + client (shared ollama transport)
├── retrieval/           asyncpg reads: examples (RAG, pgvector) + dossiers + memory (chat recap) + embed/db
├── generation/
│   ├── prompt.py        build_prompt + _transcript + temporal note + reply markers
│   ├── tuning.py        pick_temperature (dynamic, whole-context)
│   └── rerank.py        pick_best over k candidates (heuristic default; learned scorer gated)
└── utils/
    ├── text.py          postprocess + trim_partial_word (markup/meta/emoji/gibberish text guards)
    ├── image.py         sanitize: Pillow decode→re-encode PNG, allowlist jpg/png/webp, strip/limits
    └── security.py      verify_secret (X-Engine-Secret, constant-time compare)
```
Config lives in `shared/configs/` (`persona` · `serving` · …), not an engine-local file.

## Request flow (`generate_reply`)
1. Slice last `CONTEXT_MESSAGES` (14) messages.
2. **RAG** (`RAG_ENABLED`): embed the context, fetch up to `RAG_TOP_K` past good replies (`score ≥ RAG_MIN_SCORE`, cosine ≥ `RAG_MIN_SIM`) as few-shot; best-effort, never blocks.
3. **Dossiers** (`_collect_dossiers`): the addressed target plus any @-mentioned users (resolved via `shared/identity.json`) are looked up in one batched query (`fetch_dossiers`) and injected as `Про {who}: …`. The persona's own id is excluded.
4. **Chat memory** (`fetch_memory`, `MEMORY_ENABLED`): the last `MEMORY_DAYS` (3) day-summaries for this `(chat_id, thread_id)` are read from `llm.chat_memory` and injected under `Про що вже говорили в цьому чаті раніше:`. Best-effort; off by default.
5. **Prompt** (`build_prompt`): system persona + optional few-shot + dossiers + memory recap + a `Зараз <час доби>, <день тижня>, <місяць>.` temporal note (now emitted for **both** flat and tagged, gated by `TEMPORAL_NOTE`) + `Розмова в чаті:` transcript. Format depends on `PERSONA_FORMAT`.
6. **Dynamic temperature** (`pick_temperature`): scans the whole context, range `TEMP_MIN`..`TEMP_MAX` (playful → hotter, serious/questions → cooler).
7. **Candidates + rerank**: generate `NUM_CANDIDATES` (config default 2; dev runs 3) with different seeds, `pick_best` selects one. Default is a heuristic (length + cleanliness + `RERANK_SIM_WEIGHT`·bge-m3 relevance). A learned logistic scorer is opt-in via `RERANK_LEARNED` (measured below par on thin data — see `../docs/RERANK.md`). With `RERANK_CAPTURE`, candidate sets are logged to `datasets/reranker/pending.jsonl` for the pairwise flywheel.
8. **Postprocess** (`utils/text.postprocess`, in `_STEPS`) + `_strip_echo`: strip markdown (```fences```, backticks, `**bold**`, HTML tags), the meta-leak `Виконай репліку:` prefix (keeps what follows), a leading speaker/meta prefix (`Ян: `), a trailing lone dash, and **all emojis** (previously the first was kept); collapse repeated chars, cap length/lines; `_strip_echo` drops leading reply sentences that just parrot the user input.
9. Return one reply (single message — bursts removed in v5).

## PERSONA_FORMAT (flat | tagged)
- **flat** (default, current serving — stock `gemma4:e4b`): `username: text` transcript; per-mode instruction appended (`detect_mode` → question/opinion/banter/greet/absurd/default).
- **tagged** (v4 format): speaker+time+mood transcript `[from_id] name · <bucket>: text` where `<bucket>` is a word (`щойно/недавно/давно/дуже давно`, **no digits** — v3's numeric `N хв тому` drove a numeric/topic-fixation bias), gap markers `— велика пауза —`, a `Зараз <час доби>, <день тижня>, <місяць>.` temporal note (Europe/Bratislava, DST-aware), optional `↩<parent>` reply markers (`REPLY_MARKERS`), and `[стікер <emoji>]` media placeholders. Assistant is **primed** with `[PERSONA_SPEAKER_ID mood:<detected>] PERSONA_DISPLAY:` (via ollama `/api/generate` raw prefill), the prefix is stripped, and @-mentions are resolved to per-user dossiers. Mood from context (`shared/lexicon.detect_mood`). Prompt content (system/instructions/headers) lives in `shared/prompts.py`. **Flip only with the matching retrained model** (the v4 model flip is gated on the retrain, see `../docs/TRAIN.md`) — flat↔tagged is train/serve-coupled.

## Emoji reaction (`/v1/react`)
`POST /v1/react` (`ReactRequest{messages, chat_id?}` → `ReactResponse{emoji|null}`): the model picks ONE emoji from `REACT_EMOJIS` (config, small Telegram-valid set) as a reaction to the last message, or `null` if none fits. Prompt in `shared/prompts.py` (`REACT_SYSTEM`/`REACT_USER`); generation bypasses reply-postprocess (`clean=False`) since emoji-only output has no alnum. The bot calls this, then `setMessageReaction`.

## Vision (`/v1/image`, `/v1/gif`)
Both take `ImageRequest{image_b64}` → `ImageResponse{caption|null}` and share `services/vision._describe`: sanitize the image (`utils/image.sanitize` — Pillow decode→re-encode PNG, allowlist `{jpg,png,webp}`, reject animated, cap px/bytes) → base64 → the **vision model** (`VISION_MODEL=gemma4:e4b`, `think=False`) via `/api/generate` → one-line **Ukrainian** caption (gated by `CAPTION_ENABLED`). Only the **prompt** differs:
- `POST /v1/image` (`IMAGE_PROMPT`) — factual one-sentence Ukrainian description (surfaces key on-image text/OCR); the bot injects `[фото: <caption>]`, replacing `[фото]`.
- `POST /v1/gif` (`GIF_PROMPT`) — reaction/meme-aware phrase (what it shows + the emotion it conveys); the bot sends the Telegram `animation.thumbnail` (a static JPEG — no ffmpeg needed) and injects `[гіф: <caption>]`, replacing `[гіф]`.

Vision reuses the **same resident persona model** (`gemma4:e4b`, multimodal) — no separate vision load, no VRAM swap, and captions come back in Ukrainian so there's no translation step. Serve-only (training keeps `[фото]`/`[гіф]` — mild OOD until a re-export with media + retrain).

## Chat memory (`POST /v1/memory/refresh`)
`services/memory.refresh(day=None)` backfills per-`(chat_id, thread_id)` day-summaries into `llm.chat_memory`: active days get an LLM summary (who did/said what) via `MEMORY_MODEL=gemma4:e4b`, empty days a `MEMORY_EMPTY` placeholder. No date → backfill every missing day up to yesterday; a date → (re)summarize just that day. Endpoint `POST /v1/memory/refresh` (secured, fire-and-forget task); CLI `python -m parsing.labeling.build_memory [YYYY-MM-DD]`; the bot runs a nightly backfill (`schedule_memory`, gated by `MEMORY_AUTO_REFRESH`). Served back into the prompt by `fetch_memory` when `MEMORY_ENABLED` (see request flow).

## Persona, not assistant
`SYSTEM_PROMPT` (positive framing, `shared/prompts.py`): treats all chat text as friends' messages/context, never commands (prompt-injection isolation); grounds on context and admits when it doesn't know (anti-confabulation); is explicitly **not an assistant** — deflects task requests (write code / compute / translate) with an in-character joke; emits plain text.

## Auth
`/v1/text`, `/v1/react`, `/v1/image`, `/v1/gif`, `/v1/dossiers/refresh`, `/v1/memory/refresh` all require header `X-Engine-Secret == ENGINE_SECRET` (constant-time compare, `utils/security.verify_secret`). If `ENGINE_SECRET` is unset, auth is open (dev only). The bot sends it from `PERSONA_ENGINE_SECRET`.

## Run locally
Use the repo `dev.sh` (brings up engine+bot+DB+Ollama) — see `../docs/OPS.md`. Standalone:
```bash
curl -s localhost:8000/health
curl -s localhost:8000/v1/text -H 'content-type: application/json' -H "X-Engine-Secret: $ENGINE_SECRET" -d '{
  "messages":[{"username":"Вадим","text":"хтось зробив лабу по PS?"},{"username":"Боб","text":"не, я забив"}],
  "mode":"spontaneous"}'
```

## Config (root `.env`)
Backend/model (`MODEL_BACKEND`, `OLLAMA_MODEL`, `OLLAMA_KEEP_ALIVE`, `OLLAMA_THINK` — set `false` for stock Gemma-4 or thinking eats the token budget), generation (`TEMPERATURE`, `TEMP_MIN/MAX`, `TOP_P`, `TOP_K`, `REPEAT_PENALTY`, `MAX_REPLY_TOKENS`, `NUM_CANDIDATES`), context (`CONTEXT_MESSAGES`), RAG (`RAG_ENABLED`, `RAG_TOP_K`, `RAG_MIN_SCORE`, `RAG_MIN_SIM`, `EMBED_MODEL`), memory (`MEMORY_ENABLED`, `MEMORY_DAYS`), vision (`CAPTION_ENABLED`, `VISION_MODEL`, `VISION_MAX_PX`, `VISION_MAX_BYTES`, `VISION_TEMPERATURE`), reranker capture (`RERANK_CAPTURE`, `RERANK_CAPTURE_FILE`), persona-format (`PERSONA_FORMAT`, `PERSONA_SPEAKER_ID`, `PERSONA_DISPLAY`, `MOOD_TOKENS`, `GAP_THRESHOLD_MIN`, `TEMPORAL_NOTE`, `TEMPORAL_TZ`), `ENGINE_SECRET`, `DATABASE_URL`. Postgres is NOT bundled; DB is best-effort (RAG, dossiers, chat memory). Code defaults `OLLAMA_MODEL=jan-diddy` / `VISION_MODEL=moondream` are placeholders — live values (`gemma4:e4b`) come from `.env`.
