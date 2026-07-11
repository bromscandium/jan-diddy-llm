#!/bin/bash
set -uo pipefail

LLM="$(cd "$(dirname "$0")" && pwd)"
BOT="$(cd "$LLM/../jan-diddy" && pwd)"
COMPOSE="docker compose --project-directory $BOT -f $BOT/docker-compose.yml -f $BOT/docker-compose.dev.yml"
LOCAL_DB="postgresql://postgres:postgres@localhost:5433/bot_db"

cleanup() {
    echo ""
    echo "stopping engine + bot..."
    kill "$ENGINE_PID" 2>/dev/null || true
    kill "$TAIL_PID" 2>/dev/null || true
    $COMPOSE stop
    exit 0
}
trap cleanup INT TERM

pkill -f "uvicorn engine.main" 2>/dev/null || true
sleep 1

echo "starting local db + redis ..."
$COMPOSE up -d db redis
for _ in $(seq 1 30); do
    docker exec jan_diddy_db pg_isready -U postgres -d bot_db >/dev/null 2>&1 && break
    sleep 1
done

echo "starting engine on :8000 (local db) ..."
cd "$LLM"
PYTHONPATH="$LLM" OLLAMA_KEEP_ALIVE=1h DATABASE_URL="$LOCAL_DB" \
    poetry run python -m uvicorn engine.main:app --host 0.0.0.0 --port 8000 > "$LLM/engine.out" 2>&1 &
ENGINE_PID=$!

for _ in $(seq 1 30); do curl -s http://localhost:8000/health >/dev/null 2>&1 && break; sleep 1; done
if ! curl -s http://localhost:8000/health >/dev/null 2>&1; then
    echo "engine failed to come up, see $LLM/engine.out"
    tail -20 "$LLM/engine.out"
    cleanup
fi
echo "engine up: $(curl -s http://localhost:8000/health)"

echo "starting bot ..."
$COMPOSE up -d --build bot

for _ in $(seq 1 15); do
    docker ps --filter name=jan_diddy_bot --format '{{.Status}}' | grep -q Up && break
    sleep 1
done
docker exec jan_diddy_bot sh -c \
    'curl -s "https://api.telegram.org/bot$BOT_TOKEN/deleteWebhook?drop_pending_updates=false" >/dev/null 2>&1' \
    && echo "webhook cleared (polling ready)"

echo "running (local db). Ctrl+C to stop both. tailing engine + bot logs:"
stdbuf -oL tail -n0 -F "$LLM/engine.out" | sed -u 's/^/[engine] /' &
TAIL_PID=$!
$COMPOSE logs -f --no-log-prefix bot 2>&1 | sed -u 's/^/[bot] /'
