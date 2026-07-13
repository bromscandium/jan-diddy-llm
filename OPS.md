# Ops Runbook

Running jan-diddy locally (bot + engine + local DB) and the gotchas that bite. Everything runs **local** — cloud (Railway) is not touched in dev.

## One command
```
cd ~/Repositories/jan-diddy-llm && ./dev.sh
```
`dev.sh` (committed) brings up the whole local stack and opens a **tmux dashboard**; **Ctrl+C stops all of it**:
1. loads **`.env.dev`** by default (`set -a; source .env.dev`) → engine picks up local DB + dev config; no cloud `.env` needed
2. local **pgvector Postgres** + Redis (via `jan-diddy/docker-compose.dev.yml`), waits for DB health
3. **engine** on `:8000` (host process → `$LLM/engine.out`), waits for `/health`
4. **bot** (docker, `.env.dev` overlay → `db:5432`), builds + starts
5. clears the Telegram webhook **from inside the container** (polling needs it gone)
6. opens a **two-pane tmux dashboard** — left `🚀 ENGINE` (tails `engine.out`), right `🤖 BOT` (docker logs). Mouse on; detach `Ctrl+b d`, stop stack `Ctrl+C`. If `tmux` is absent (`sudo apt install tmux`) it falls back to interleaved `[engine]`/`[bot]` tail.

## Topology
| Component | Where | DB |
|---|---|---|
| engine | host process (uvicorn :8000) | `localhost:5433` |
| bot | docker `jan_diddy_bot` | `db:5432` (compose net) |
| Postgres | docker `jan_diddy_db` (`pgvector/pgvector:pg17`), published `5433:5432` | — |
| Redis | docker `jan_diddy_redis` | — |
| Ollama | host (`jan-diddy-v2` + `bge-m3`) | — |

Local DB mirrors the cloud (CSV-imported) — see `../.claude/.../memory/local-dev-db.md` and `DATASET.md`. `.env` = cloud, `.env.dev` = local (both gitignored).

## Manual start/stop
- **Engine** (must use the poetry venv — `training/.venv` has no uvicorn):
  ```
  DATABASE_URL="postgresql://postgres:postgres@localhost:5433/bot_db" \
  setsid /home/bromscandium/.cache/pypoetry/virtualenvs/jan-diddy-llm-iJy-EoHQ-py3.14/bin/python \
    -m uvicorn engine.main:app --host 0.0.0.0 --port 8000 > engine.out 2>&1 </dev/null &
  ```
- **Bot** (dev stack): `docker compose --project-directory ../jan-diddy -f ../jan-diddy/docker-compose.yml -f ../jan-diddy/docker-compose.dev.yml up -d --build bot`
- **Stop engine**: `pkill -9 -f "uvicorn engine.main"`
- **Health**: `curl -s localhost:8000/health`

## Gotchas (all hit in practice)
- **Launch with `setsid … </dev/null &`**, not plain `nohup`. Plain background launches often die on the shell-snapshot bug (exit 144) *before* python starts; `setsid` reliably starts.
- **Webhook vs polling**: if a Telegram webhook is ever set, the bot's `getUpdates` breaks with `Conflict: can't use getUpdates while webhook is active`. Fix: `deleteWebhook` — and run it **from inside the container** (`docker exec jan_diddy_bot sh -c 'curl …bot$BOT_TOKEN/deleteWebhook'`). The WSL host cannot reach `api.telegram.org` (nor always Railway); the container can. A container restart alone does NOT clear the webhook.
- **Ollama model thrash**: keep `OLLAMA_MAX_LOADED_MODELS=2` so `bge-m3` (RAG/embeddings) and the LLM stay resident; otherwise each request reloads a model (~10s cold).
- **VRAM (8 GB)**: training needs the GPU free — stop/unload Ollama + pause the engine before a train run. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on all GPU jobs.
- **Bash tool shell is zsh**: it does NOT word-split unquoted vars (`$PSQL` breaks) and `cd a && b` compounds can abort — prefer absolute paths and one clean command, or put multi-step logic in a `bash script.sh`.
- **First reply is slow (~15s)**: cold model load; steady-state ~5s (k=2 rerank). Not a bug.

## CSV export / import (cloud ↔ local)
- Export cloud → `exports/*.csv`: asyncpg per-table dump (gitignored).
- Import → local: `COPY … FROM stdin CSV HEADER` for most; `successful_dialogs` via asyncpg with `$n::text::timestamptz` / `$n::text::vector` casts (empty reply→NULL breaks COPY; embedding is a vector). Then reset sequences (`setval(pg_get_serial_sequence(...), max(id))`).

## Deploy the retrained model
See `TRAIN.md` — build dataset, train, export, `ollama create jan-diddy-v3`, then flip `PERSONA_FORMAT=tagged` + `OLLAMA_MODEL=jan-diddy-v3` (engine+bot) and restart.
