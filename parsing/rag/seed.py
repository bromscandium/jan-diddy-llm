import argparse
import asyncio
import json
import re

import asyncpg
from pgvector.asyncpg import register_vector

from parsing.embed import embed
from shared.configs import serving
from shared.logger import logger
from shared.rendering import strip_speaker_prefix

TRAIN = "datasets/finetune/train.jsonl"
_SKIP = ("Зараз", "Розмова", "—")
_TAG = re.compile(r"^\[[^\]]*\]\s*")
_DECOR = re.compile(r"\s*[·↩].*$")

_INSERT = """
    INSERT INTO llm.successful_dialogs (chat_id, context, reply, score, embedding, created_at)
    VALUES ($1, $2, $3, $4, $5, NOW())
"""


def _flatten_line(line: str) -> str | None:
    line = line.strip()
    if not line or line.startswith(_SKIP):
        return None
    rest = _TAG.sub("", line)
    if ": " not in rest:
        return None
    name, text = rest.split(": ", 1)
    name = _DECOR.sub("", name).strip()
    text = text.strip()
    return f"{name}: {text}" if name and text else None


def _flatten_context(ctx: str) -> str:
    lines = (_flatten_line(x) for x in ctx.splitlines())
    return "\n".join(x for x in lines if x)


def _load(limit: int, min_len: int, max_len: int) -> list[dict]:
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    with open(TRAIN, encoding="utf-8") as f:
        for line in f:
            msgs = json.loads(line).get("messages", [])
            if len(msgs) < 3:
                continue
            ctx = _flatten_context(msgs[1]["content"])
            reply = strip_speaker_prefix(msgs[2]["content"]).strip()
            if not ctx or not reply or not (min_len <= len(reply) <= max_len):
                continue
            key = (ctx, reply)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"context": ctx, "reply": reply})
            if len(rows) >= limit:
                break
    return rows


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chat-id", type=int, required=True)
    ap.add_argument("--db-url", default=serving.DATABASE_URL)
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--min-len", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=200)
    args = ap.parse_args()

    if not args.db_url:
        logger.info("no DATABASE_URL (set --db-url or serving.DATABASE_URL)")
        return

    rows = _load(args.limit, args.min_len, args.max_len)
    logger.info(f"prepared {len(rows)} flat examples; embedding + inserting (chat_id={args.chat_id})")

    conn = await asyncpg.connect(args.db_url)
    await register_vector(conn)
    n = 0
    try:
        for r in rows:
            v = await embed(r["context"])
            if not v:
                continue
            await conn.execute(_INSERT, args.chat_id, r["context"], r["reply"], serving.RAG_MIN_SCORE, v)
            n += 1
    finally:
        await conn.close()
    logger.info(f"seeded {n} RAG examples into llm.successful_dialogs (score={serving.RAG_MIN_SCORE})")


if __name__ == "__main__":
    asyncio.run(main())
