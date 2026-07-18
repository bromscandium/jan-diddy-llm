#!/bin/bash
set -uo pipefail

LLM="$(cd "$(dirname "$0")" && pwd)"
BOT="$(cd "$LLM/../jan-diddy" && pwd)"
COMPOSE="docker compose --project-directory $BOT -f $BOT/docker-compose.yml -f $BOT/docker-compose.dev.yml"
ENV_DEV="$LLM/.env.dev"
SESSION="jandiddy-dev"
ENGINE_PID=""
TAIL_PID=""

if [ -f "$ENV_DEV" ]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_DEV"
    set +a
    echo "loaded env: .env.dev"
else
    echo "WARNING: $ENV_DEV missing — falling back to process env"
fi

ENGINE_PORT="${ENGINE_PORT:-8100}"

cleanup() {
    echo ""
    echo "stopping engine + bot..."
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    kill "$ENGINE_PID" 2>/dev/null || true
    kill "$TAIL_PID" 2>/dev/null || true
    $COMPOSE stop
    exit 0
}
trap cleanup INT TERM

pkill -f "uvicorn engine.main" 2>/dev/null || true
lsof -ti "tcp:$ENGINE_PORT" 2>/dev/null | xargs -r kill 2>/dev/null || true
sleep 1

echo "starting local db + redis ..."
$COMPOSE up -d db redis
for _ in $(seq 1 30); do
    docker exec jan_diddy_db pg_isready -U postgres -d bot_db >/dev/null 2>&1 && break
    sleep 1
done

echo "starting engine on :$ENGINE_PORT (local db) ..."
cd "$LLM"
PYTHONPATH="$LLM" poetry run python -m uvicorn engine.main:app --host 0.0.0.0 --port "$ENGINE_PORT" > "$LLM/engine.out" 2>&1 &
ENGINE_PID=$!

for _ in $(seq 1 30); do curl -s "http://localhost:$ENGINE_PORT/health" >/dev/null 2>&1 && break; sleep 1; done
if ! curl -s "http://localhost:$ENGINE_PORT/health" >/dev/null 2>&1; then
    echo "engine failed to come up, see $LLM/engine.out"
    tail -20 "$LLM/engine.out"
    cleanup
fi
echo "engine up: $(curl -s "http://localhost:$ENGINE_PORT/health")"

echo "starting bot ..."
$COMPOSE up -d --build bot
for _ in $(seq 1 15); do
    docker ps --filter name=jan_diddy_bot --format '{{.Status}}' | grep -q Up && break
    sleep 1
done
docker exec jan_diddy_bot sh -c \
    'curl -s "https://api.telegram.org/bot$BOT_TOKEN/deleteWebhook?drop_pending_updates=false" >/dev/null 2>&1' \
    && echo "webhook cleared (polling ready)"

if command -v tmux >/dev/null 2>&1; then
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    tmux new-session -d -s "$SESSION"
    tmux set-option -t "$SESSION" mouse on
    tmux set-option -t "$SESSION" pane-border-status top
    tmux set-option -t "$SESSION" pane-border-format " #{pane_title} "
    tmux set-option -t "$SESSION" status-style "bg=colour24 fg=colour255"
    tmux set-option -t "$SESSION" status-left "#[bold] JánDiddy dev #[default]"
    tmux set-option -t "$SESSION" status-right " engine :$ENGINE_PORT · db :5433 · Ctrl+C stops · %H:%M "
    tmux set-option -t "$SESSION" status-left-length 30

    tmux send-keys -t "$SESSION" "tail -n 200 -F '$LLM/engine.out'" C-m
    tmux select-pane -t "$SESSION" -T "🚀 ENGINE (:$ENGINE_PORT, local db)"
    tmux split-window -h -t "$SESSION"
    tmux send-keys -t "$SESSION" "$COMPOSE logs -f --tail 200 --no-log-prefix bot" C-m
    tmux select-pane -t "$SESSION" -T "🤖 BOT (docker)"

    echo "opening dashboard (tmux). detach: Ctrl+b then d · stop stack: Ctrl+C"
    tmux attach -t "$SESSION"
    cleanup
else
    echo "tmux not found — install it for the split dashboard:  sudo apt install tmux"
    echo "running interleaved logs. Ctrl+C to stop both."
    stdbuf -oL tail -n0 -F "$LLM/engine.out" | sed -u 's/^/[engine] /' &
    TAIL_PID=$!
    $COMPOSE logs -f --no-log-prefix bot 2>&1 | sed -u 's/^/[bot] /'
fi
