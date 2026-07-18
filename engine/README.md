# engine/ — LLM Persona Engine

FastAPI microservice: `POST /v1/text` takes recent chat messages and returns one short in-character reply. Backend-agnostic via `MODEL_BACKEND`: **ollama** (serves the fine-tuned GGUF) or **gemini** (fallback). Only the bot may call it — see auth.

## Layout
```
engine/
├── main.py              FastAPI app + lifespan
├── routes.py            /health, /v1/text, /v1/react (+ verify_secret)
├── schemas/             base (ChatMessage, ReplyTarget + input caps) + generate/react/caption request/response
├── services/
│   ├── reply.py         generate_reply orchestration (prime/strip, dossiers, candidates)
│   ├── reaction.py      pick_reaction: LLM picks one emoji from REACT_EMOJIS (or none)
│   └── caption.py       caption_image: sanitize → vision model (moondream) → 1-line caption
├── providers/           persona providers: ollama (raw prefill) + gemini via get_provider() + client (shared ollama transport)
├── retrieval/           asyncpg reads: examples (RAG, pgvector) + dossiers + embed/db
├── generation/
│   ├── prompt.py        build_prompt + _transcript + temporal note + reply markers
│   ├── tuning.py        pick_temperature (dynamic, whole-context)
│   └── rerank.py        pick_best over k candidates (heuristic default; learned scorer gated)
└── utils/
    ├── text.py          postprocess + trim_partial_word (trim/cap/gibberish text guards)
    └── image.py         sanitize: Pillow decode→re-encode PNG, allowlist jpg/png/webp, strip/limits
```
Config lives in `shared/configs/` (`persona` · `serving` · …), not an engine-local file.

## Request flow (`generate_reply`)
1. Slice last `CONTEXT_MESSAGES` (14) messages.
2. **RAG** (`RAG_ENABLED`): embed the context, fetch up to `RAG_TOP_K` past good replies (`score ≥ RAG_MIN_SCORE`, cosine ≥ `RAG_MIN_SIM`) as few-shot; best-effort, never blocks.
3. **Dossiers** (`_collect_dossiers`): the addressed target plus any @-mentioned users (resolved via `shared/identity.json`) are looked up in one batched query (`fetch_dossiers`) and injected as `Про {who}: …`. The persona's own id is excluded.
4. **Prompt** (`build_prompt`): system persona + optional few-shot + dossiers + (tagged) a `Зараз <час доби>, <день тижня>, <місяць>.` temporal note + `Розмова в чаті:` transcript. Format depends on `PERSONA_FORMAT`.
5. **Dynamic temperature** (`pick_temperature`): scans the whole context, range `TEMP_MIN`..`TEMP_MAX` (playful → hotter, serious/questions → cooler).
6. **Candidates + rerank**: generate `NUM_CANDIDATES` (2) with different seeds, `pick_best` selects one. Default is a heuristic (length + cleanliness + `RERANK_SIM_WEIGHT`·bge-m3 relevance). A learned logistic scorer is opt-in via `RERANK_LEARNED` (measured below par on thin data — see `../docs/RERANK.md`). With `RERANK_CAPTURE`, candidate sets are logged to `datasets/reranker/pending.jsonl` for the pairwise flywheel.
7. Return one reply (single message — bursts removed in v5).

## PERSONA_FORMAT (flat | tagged)
- **flat** (default, current live v2 model): `username: text` transcript; per-mode instruction appended (`detect_mode` → question/opinion/banter/greet/absurd/default).
- **tagged** (v4 format): speaker+time+mood transcript `[from_id] name · <bucket>: text` where `<bucket>` is a word (`щойно/недавно/давно/дуже давно`, **no digits** — v3's numeric `N хв тому` drove a numeric/topic-fixation bias), gap markers `— велика пауза —`, a `Зараз <час доби>, <день тижня>, <місяць>.` temporal note (Europe/Bratislava, DST-aware), optional `↩<parent>` reply markers (`REPLY_MARKERS`), and `[стікер <emoji>]` media placeholders. Assistant is **primed** with `[PERSONA_SPEAKER_ID mood:<detected>] PERSONA_DISPLAY:` (via ollama `/api/generate` raw prefill), the prefix is stripped, and @-mentions are resolved to per-user dossiers. Mood from context (`shared/lexicon.detect_mood`). Prompt content (system/instructions/headers) lives in `shared/prompts.py`. **Flip only with the matching retrained model** (the v4 model flip is gated on the retrain, see `../docs/TRAIN.md`) — flat↔tagged is train/serve-coupled.

## Emoji reaction (`/v1/react`)
`POST /v1/react` (`ReactRequest{messages, chat_id?}` → `ReactResponse{emoji|null}`): the model picks ONE emoji from `REACT_EMOJIS` (config, small Telegram-valid set) as a reaction to the last message, or `null` if none fits. Prompt in `shared/prompts.py` (`REACT_SYSTEM`/`REACT_USER`); generation bypasses reply-postprocess (`clean=False`) since emoji-only output has no alnum. The bot calls this, then `setMessageReaction`.

## Vision (`/v1/image`, `/v1/gif`)
Both take `ImageRequest{image_b64}` → `ImageResponse{caption|null}` and share `services/vision._describe`: sanitize the image (`utils/image.sanitize` — Pillow decode→re-encode PNG, allowlist `{jpg,png,webp}`, reject animated, cap px/bytes) → base64 → a small **vision model** (`VISION_MODEL=moondream`) via `/api/generate` → one-line **English** caption. Only the **prompt** differs:
- `POST /v1/image` (`IMAGE_PROMPT`) — factual one-sentence description; the bot injects `[фото: <caption>]`, replacing `[фото]`.
- `POST /v1/gif` (`GIF_PROMPT`) — reaction/meme-aware phrase (what it shows + the emotion it conveys); the bot sends the Telegram `animation.thumbnail` (a static JPEG — no ffmpeg needed) and injects `[гіф: <caption>]`, replacing `[гіф]`.

The persona (Gemma-3-4B) understands English captions and reacts in Ukrainian, so **no translation step**. VRAM: moondream (~1.2GB) + persona (~2.7GB) fit 8GB together (needs `OLLAMA_MAX_LOADED_MODELS≥2`). Serve-only (training keeps `[фото]`/`[гіф]` — mild OOD until a re-export with media + retrain).

## Auth
`/v1/text`, `/v1/react`, `/v1/image`, `/v1/gif` all require header `X-Engine-Secret == ENGINE_SECRET` (constant-time compare). If `ENGINE_SECRET` is unset, auth is open (dev only). The bot sends it from `PERSONA_ENGINE_SECRET`.

## Run locally
Use the repo `dev.sh` (brings up engine+bot+DB+Ollama) — see `../docs/OPS.md`. Standalone:
```bash
curl -s localhost:8000/health
curl -s localhost:8000/v1/text -H 'content-type: application/json' -H "X-Engine-Secret: $ENGINE_SECRET" -d '{
  "messages":[{"username":"Вадим","text":"хтось зробив лабу по PS?"},{"username":"Боб","text":"не, я забив"}],
  "mode":"spontaneous"}'
```

## Config (root `.env`)
Backend/model (`MODEL_BACKEND`, `OLLAMA_MODEL`, `OLLAMA_KEEP_ALIVE`), generation (`TEMPERATURE`, `TEMP_MIN/MAX`, `TOP_P`, `TOP_K`, `REPEAT_PENALTY`, `MAX_REPLY_TOKENS`, `NUM_CANDIDATES`), context (`CONTEXT_MESSAGES`), RAG (`RAG_ENABLED`, `RAG_TOP_K`, `RAG_MIN_SCORE`, `RAG_MIN_SIM`, `EMBED_MODEL`), persona-format (`PERSONA_FORMAT`, `PERSONA_SPEAKER_ID`, `PERSONA_DISPLAY`, `MOOD_TOKENS`, `GAP_THRESHOLD_MIN`, `TEMPORAL_NOTE`, `TEMPORAL_TZ`), `ENGINE_SECRET`, `DATABASE_URL`. Postgres is NOT bundled; DB is best-effort (only for RAG).
