import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
import termios
import tty
from pathlib import Path

import asyncpg

from shared.configs import serving as settings
from shared.lexicon import _data
from shared.prompts import CHAT_HEADER

TRAIN = Path("datasets/finetune/train.jsonl")
OUT = Path("datasets/labeled/grades.jsonl")
LOCAL_DB = "postgresql://postgres:postgres@localhost:5433/bot_db"

_DIM = "\x1b[2m"
_CYAN = "\x1b[36m"
_BOLD = "\x1b[1m"
_RST = "\x1b[0m"

_LIVE = """
    SELECT id, context, reply
    FROM llm.successful_dialogs
    WHERE reply IS NOT NULL AND reply <> ''
    ORDER BY created_at DESC
    LIMIT $1
"""

_UPDATE = "UPDATE llm.successful_dialogs SET verdict = $2, mood = $3, mode = $4 WHERE id = $1"


async def _save_live(dialog_id: int, verdict: str, mood: str, mode: str, db_url: str) -> None:
    conn = await asyncpg.connect(db_url)
    try:
        await conn.execute(_UPDATE, dialog_id, verdict, mood, mode)
    finally:
        await conn.close()


def _train_key(ctx: str, reply: str) -> str:
    body = ctx.split(CHAT_HEADER, 1)[-1]
    return "train:" + hashlib.sha1(f"{body}\x00{reply}".encode()).hexdigest()[:16]


def _moods() -> list[str]:
    return list(_data()["mood"].keys())


def _modes() -> list[str]:
    return list(_data()["mode"].keys())


def _load_train(limit: int) -> list[dict]:
    if not TRAIN.exists():
        return []
    out = []
    seen: set[tuple[str, str]] = set()
    with TRAIN.open() as f:
        for line in f:
            msgs = json.loads(line).get("messages", [])
            if len(msgs) < 3:
                continue
            ctx, reply = msgs[1]["content"], msgs[2]["content"]
            if (ctx, reply) in seen:
                continue
            seen.add((ctx, reply))
            key = _train_key(ctx, reply)
            out.append({"source": "train", "key": key, "context": ctx, "reply": reply})
    random.seed(0)
    random.shuffle(out)
    return out[:limit]


async def _load_live(limit: int, db_url: str | None) -> list[dict]:
    if not db_url:
        return []
    conn = await asyncpg.connect(db_url)
    try:
        rows = await conn.fetch(_LIVE, limit)
    finally:
        await conn.close()
    return [{"source": "live", "key": f"live:{r['id']}", "context": r["context"], "reply": r["reply"]} for r in rows]


def _done_keys() -> set[str]:
    if not OUT.exists():
        return set()
    with OUT.open() as f:
        return {json.loads(line)["key"] for line in f if line.strip()}


def _read_key() -> str:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = os.read(fd, 1).decode(errors="ignore")
        if ch == "\x1b":
            seq = os.read(fd, 2).decode(errors="ignore")
            return {"[A": "up", "[B": "down"}.get(seq, "esc")
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _row(i: int, opt: str, hi: int) -> str:
    if i == hi:
        return f"{_CYAN}{_BOLD} ❯ {i + 1} {opt}{_RST}"
    return f"   {i + 1} {opt}"


def _select_tty(title: str, options: list[str]) -> str | None:
    hi = 0
    sys.stdout.write(f"{_BOLD}{title}{_RST}  {_DIM}(↑↓/1-9 · enter · c cancel · s skip · q quit){_RST}\n")
    for i, o in enumerate(options):
        sys.stdout.write(_row(i, o, hi) + "\n")
    sys.stdout.flush()
    while True:
        k = _read_key()
        if k in ("q", "\x03"):
            result: str | None = "__quit__"
            break
        if k == "c":
            result = "__cancel__"
            break
        if k == "s":
            result = None
            break
        if k == "up":
            hi = (hi - 1) % len(options)
        elif k == "down":
            hi = (hi + 1) % len(options)
        elif k in ("\r", "\n"):
            result = options[hi]
            break
        elif k.isdigit() and 1 <= int(k) <= len(options):
            result = options[int(k) - 1]
            break
        else:
            continue
        sys.stdout.write(f"\x1b[{len(options)}A")
        for i, o in enumerate(options):
            sys.stdout.write("\x1b[2K" + _row(i, o, hi) + "\n")
        sys.stdout.flush()
    sys.stdout.write(f"\x1b[{len(options) + 1}A\x1b[J")
    labels = {None: f"{_DIM}(skip){_RST}", "__quit__": f"{_DIM}(quit){_RST}", "__cancel__": f"{_DIM}(cancel){_RST}"}
    shown = labels.get(result, f"{_CYAN}{result}{_RST}")
    sys.stdout.write(f"{title}: {shown}\n")
    sys.stdout.flush()
    return result


def _select_plain(title: str, options: list[str]) -> str | None:
    menu = "  ".join(f"[{i + 1}] {o}" for i, o in enumerate(options))
    while True:
        raw = input(f"{title}\n  {menu}\n  [c]ancel [s]kip [q]uit\n> ").strip().lower()
        if raw == "q":
            return "__quit__"
        if raw == "c":
            return "__cancel__"
        if raw == "s":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]


def _select(title: str, options: list[str]) -> str | None:
    return _select_tty(title, options) if sys.stdin.isatty() else _select_plain(title, options)


def _grade_one(moods: list[str], modes: list[str]) -> dict | str | None:
    while True:
        verdict = _select("good / bad?", ["good", "bad"])
        if verdict == "__cancel__":
            continue
        if verdict in ("__quit__", None):
            return verdict
        mood = _select("mood?", moods)
        if mood == "__cancel__":
            continue
        if mood in ("__quit__", None):
            return mood
        mode = _select("type (mode)?", modes)
        if mode == "__cancel__":
            continue
        if mode in ("__quit__", None):
            return mode
        return {"verdict": verdict, "mood": mood, "mode": mode}


def _run(items: list[dict], db_url: str | None) -> None:
    moods, modes = _moods(), _modes()
    done = _done_keys()
    todo = [it for it in items if it["key"] not in done]
    sys.stdout.write(f"{_BOLD}{len(done)} graded · {len(todo)} to go{_RST}\n")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for n, it in enumerate(todo, 1):
        sys.stdout.write(f"\n{_DIM}{'─' * 60}\n[{n}/{len(todo)}] {it['source']} · {it['key']}{_RST}\n")
        sys.stdout.write(f"{_DIM}context:{_RST}\n{it['context']}\n{_BOLD}reply:{_RST} {it['reply']}\n")
        res = _grade_one(moods, modes)
        if res == "__quit__":
            break
        if res is None:
            continue
        record = {"key": it["key"], "source": it["source"], "context": it["context"], "reply": it["reply"], **res}
        with OUT.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        dst = "file"
        if it["source"] == "live" and db_url:
            asyncio.run(_save_live(int(it["key"].split(":", 1)[1]), res["verdict"], res["mood"], res["mode"], db_url))
            dst = "file+db"
        tags = f"{res['verdict']}·{res['mood']}·{res['mode']}"
        sys.stdout.write(f"{_CYAN}✓ {tags}{_RST} {_DIM}→ {dst}{_RST}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["live", "train", "both"], default="both")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--local", action="store_true", help="use the local DB mirror (localhost:5433) for live")
    args = ap.parse_args()

    db_url = LOCAL_DB if args.local else settings.DATABASE_URL

    items: list[dict] = []
    if args.source in ("train", "both"):
        items += _load_train(args.limit)
    if args.source in ("live", "both"):
        items += asyncio.run(_load_live(args.limit, db_url))
    if not items:
        sys.stdout.write("nothing to grade (check --source / DATABASE_URL)\n")
        return
    random.seed(0)
    random.shuffle(items)
    _run(items, db_url)


if __name__ == "__main__":
    main()
