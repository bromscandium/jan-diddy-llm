# engine/ — LLM Persona Engine (Sprint 2)

FastAPI microservice: `POST /v1/generate-reply` takes recent chat messages and
returns one short in-character reply. Backend-agnostic via `MODEL_BACKEND`:
**ollama** (serves the fine-tuned GGUF) or **gemini** (fallback). Deploys to Railway.

## Layout

```
engine/
├── main.py                 app entrypoint (FastAPI)
├── config.py               settings (reads root .env)
├── schemas.py              request/response DTOs
├── api/routes.py           /health, /v1/generate-reply
└── generation/
    ├── prompt.py           builds the prompt (persona + few-shot)
    ├── rag.py              per-request asyncpg read of llm.successful_dialogs
    └── backends/           base + ollama + gemini + get_backend()
```

## Run locally

```bash
cp .env.sample .env
docker compose up --build          # ollama + engine (connects to your existing DB via DATABASE_URL)
docker compose exec ollama ollama pull gemma3:4b      # base model to start
# after fine-tune export: ollama create jan-diddy -f /path/Modelfile
```

For local GPU, add an NVIDIA `deploy.resources` reservation to the `ollama`
service in `docker-compose.yml`.

Test without Telegram:

```bash
curl -s localhost:${ENGINE_PORT:-8000}/health
curl -s localhost:${ENGINE_PORT:-8000}/v1/generate-reply -H 'content-type: application/json' -d '{
  "messages": [
    {"username": "Вадим", "text": "хтось зробив лабу по PS?"},
    {"username": "Боб", "text": "не, я забив"}
  ]
}'
```

The same image deploys to Railway unchanged.

## Config

All config lives in the single root `.env` (see `.env.sample`). Ports
(`ENGINE_PORT`, `OLLAMA_PORT`), backend, model, RAG and generation limits are set
there. Postgres is NOT bundled — the engine connects to the existing database via
`DATABASE_URL` (only used when `RAG_ENABLED=true`; best-effort, never blocks a reply).
