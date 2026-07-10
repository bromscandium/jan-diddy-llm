# engine/ — LLM Persona Engine

FastAPI microservice: `POST /v1/generate-reply` takes recent chat messages and returns one short in-character reply. Backend-agnostic via `MODEL_BACKEND`: **ollama** (serves the fine-tuned GGUF) or **gemini** (fallback). Only the bot may call it — see auth.

## Layout
```
engine/
├── main.py              FastAPI app + lifespan
├── config.py            EngineSettings (reads root .env)
├── schemas.py           ChatMessage{username,text,ts,user_id}, ReplyTarget, GenerateRequest/Response
├── api/routes.py        /health, /v1/generate-reply (+ verify_secret)
└── generation/
    ├── prompt.py        build_prompt + _transcript + detect_mode (per-mode)
    ├── tuning.py        pick_temperature (dynamic, whole-context)
    ├── rag.py           per-request asyncpg read of llm.successful_dialogs (pgvector)
    ├── rerank.py        pick_best over k candidates (bge-m3 relevance + anti-fragment)
    └── backends/        base + ollama + gemini + get_backend()
```

## Request flow (`generate_reply`)
1. Slice last `CONTEXT_MESSAGES` (8) messages.
2. **RAG** (`RAG_ENABLED`): embed the context, fetch up to `RAG_TOP_K` past good replies (`score ≥ RAG_MIN_SCORE`, cosine ≥ `RAG_MIN_SIM`) as few-shot; best-effort, never blocks.
3. **Prompt** (`build_prompt`): system persona + optional few-shot + `Розмова в чаті:` transcript. Format depends on `PERSONA_FORMAT`.
4. **Dynamic temperature** (`pick_temperature`): scans the whole context, range `TEMP_MIN`..`TEMP_MAX` (playful → hotter, serious/questions → cooler).
5. **Candidates + rerank**: generate `NUM_CANDIDATES` (2) with different seeds, `pick_best` picks the most relevant/cleanest.
6. Return one reply.

## PERSONA_FORMAT (flat | tagged)
- **flat** (default, current live v2 model): `username: text` transcript; per-mode instruction appended (`detect_mode` → question/opinion/banter/greet/absurd/default).
- **tagged** (for the v3 model): speaker+time+mood transcript `[from_id] name · N хв тому: text` with gap markers; assistant is **primed** with `[PERSONA_SPEAKER_ID mood:<detected>] PERSONA_DISPLAY: ` (via ollama `/api/generate` raw prefill) and the prefix is stripped from the output. Mood from context (`shared/mood.detect_mood`). **Flip only with the matching retrained model** (see `TRAIN.md`) — flat↔tagged is train/serve-coupled.

## Auth
`POST /v1/generate-reply` requires header `X-Engine-Secret == ENGINE_SECRET` (constant-time compare). If `ENGINE_SECRET` is unset, auth is open (dev only). The bot sends it from `PERSONA_ENGINE_SECRET`.

## Run locally
Use the repo `dev.sh` (brings up engine+bot+DB+Ollama) — see `OPS.md`. Standalone:
```bash
curl -s localhost:8000/health
curl -s localhost:8000/v1/generate-reply -H 'content-type: application/json' -H "X-Engine-Secret: $ENGINE_SECRET" -d '{
  "messages":[{"username":"Вадим","text":"хтось зробив лабу по PS?"},{"username":"Боб","text":"не, я забив"}],
  "mode":"spontaneous"}'
```

## Config (root `.env`)
Backend/model (`MODEL_BACKEND`, `OLLAMA_MODEL`, `OLLAMA_KEEP_ALIVE`), generation (`TEMPERATURE`, `TEMP_MIN/MAX`, `TOP_P`, `TOP_K`, `REPEAT_PENALTY`, `MAX_REPLY_TOKENS`, `NUM_CANDIDATES`), context (`CONTEXT_MESSAGES`), RAG (`RAG_ENABLED`, `RAG_TOP_K`, `RAG_MIN_SCORE`, `RAG_MIN_SIM`, `EMBED_MODEL`), persona-format (`PERSONA_FORMAT`, `PERSONA_SPEAKER_ID`, `PERSONA_DISPLAY`, `MOOD_TOKENS`, `GAP_THRESHOLD_MIN`), `ENGINE_SECRET`, `DATABASE_URL`. Postgres is NOT bundled; DB is best-effort (only for RAG).
