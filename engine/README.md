# engine/ — LLM Persona Engine

FastAPI microservice: `POST /v1/generate-reply` takes recent chat messages and returns one short in-character reply. Backend-agnostic via `MODEL_BACKEND`: **ollama** (serves the fine-tuned GGUF) or **gemini** (fallback). Only the bot may call it — see auth.

## Layout
```
engine/
├── main.py              FastAPI app + lifespan
├── routes.py            /health, /v1/generate-reply (+ verify_secret)
├── service.py           generate_reply orchestration (prime/strip, dossiers, candidates)
├── backends.py          ollama /api/generate raw prefill + gemini + get_backend()
├── retrieval.py         asyncpg reads: RAG (llm.successful_dialogs, pgvector) + fetch_dossiers
├── schemas.py           ChatMessage{username,text,ts,user_id}, ReplyTarget, GenerateRequest/Response
└── generation/
    ├── prompt.py        build_prompt + _transcript + temporal note + detect_mode
    ├── tuning.py        pick_temperature (dynamic, whole-context)
    └── rerank.py        pick_best over k candidates (bge-m3 relevance + anti-fragment)
```
Config lives in `shared/configs/` (`persona` · `serving` · …), not an engine-local file.

## Request flow (`generate_reply`)
1. Slice last `CONTEXT_MESSAGES` (8) messages.
2. **RAG** (`RAG_ENABLED`): embed the context, fetch up to `RAG_TOP_K` past good replies (`score ≥ RAG_MIN_SCORE`, cosine ≥ `RAG_MIN_SIM`) as few-shot; best-effort, never blocks.
3. **Dossiers** (`_collect_dossiers`): the addressed target plus any @-mentioned users (resolved via `shared/identity.json`) are looked up in one batched query (`fetch_dossiers`) and injected as `Про {who}: …`. The persona's own id is excluded.
4. **Prompt** (`build_prompt`): system persona + optional few-shot + dossiers + (tagged) a `Зараз <час доби>, <день тижня>.` temporal note + `Розмова в чаті:` transcript. Format depends on `PERSONA_FORMAT`.
5. **Dynamic temperature** (`pick_temperature`): scans the whole context, range `TEMP_MIN`..`TEMP_MAX` (playful → hotter, serious/questions → cooler).
6. **Candidates + rerank**: generate `NUM_CANDIDATES` (2) with different seeds, `pick_best` picks the most relevant/cleanest.
7. Return one reply (tagged: `‖`-joined bursts; the bot splits them into separate messages).

## PERSONA_FORMAT (flat | tagged)
- **flat** (default, current live v2 model): `username: text` transcript; per-mode instruction appended (`detect_mode` → question/opinion/banter/greet/absurd/default).
- **tagged** (v4 format): speaker+time+mood transcript `[from_id] name · <bucket>: text` where `<bucket>` is a word (`щойно/недавно/давно/дуже давно`, **no digits** — v3's numeric `N хв тому` drove a numeric/topic-fixation bias), gap markers `— велика пауза —`, a `Зараз <час доби>, <день тижня>.` temporal note (Europe/Bratislava, DST-aware), and same-author bursts joined by `‖`. Assistant is **primed** with `[PERSONA_SPEAKER_ID mood:<detected>] PERSONA_DISPLAY: ` (via ollama `/api/generate` raw prefill), the prefix is stripped, and @-mentions are resolved to per-user dossiers. Mood from context (`shared/mood.detect_mood`). **Flip only with the matching retrained model** (the v4 model flip is gated on the retrain, see `TRAIN.md`) — flat↔tagged is train/serve-coupled.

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
Backend/model (`MODEL_BACKEND`, `OLLAMA_MODEL`, `OLLAMA_KEEP_ALIVE`), generation (`TEMPERATURE`, `TEMP_MIN/MAX`, `TOP_P`, `TOP_K`, `REPEAT_PENALTY`, `MAX_REPLY_TOKENS`, `NUM_CANDIDATES`), context (`CONTEXT_MESSAGES`), RAG (`RAG_ENABLED`, `RAG_TOP_K`, `RAG_MIN_SCORE`, `RAG_MIN_SIM`, `EMBED_MODEL`), persona-format (`PERSONA_FORMAT`, `PERSONA_SPEAKER_ID`, `PERSONA_DISPLAY`, `MOOD_TOKENS`, `GAP_THRESHOLD_MIN`, `TEMPORAL_NOTE`, `TEMPORAL_TZ`), `ENGINE_SECRET`, `DATABASE_URL`. Postgres is NOT bundled; DB is best-effort (only for RAG).
