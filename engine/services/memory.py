from datetime import date, timedelta

import asyncpg
import httpx

from engine.providers import client
from engine.retrieval.db import connect
from shared.configs import parsing
from shared.configs import serving as settings
from shared.logger import logger
from shared.prompts import MEMORY_EMPTY, MEMORY_SYSTEM, MEMORY_USER

_CHATS = "SELECT DISTINCT chat_id, thread_id FROM llm.messages WHERE text <> ''"
_SPAN = """
    SELECT min(sent_at)::date AS lo, max(sent_at)::date AS hi
    FROM llm.messages WHERE chat_id = $1 AND thread_id IS NOT DISTINCT FROM $2 AND text <> ''
"""
_DONE = "SELECT day FROM llm.chat_memory WHERE chat_id = $1 AND thread_id IS NOT DISTINCT FROM $2"
_MSGS = """
    SELECT username, text FROM llm.messages
    WHERE chat_id = $1 AND thread_id IS NOT DISTINCT FROM $2 AND sent_at::date = $3 AND text <> ''
    ORDER BY id ASC LIMIT $4
"""
_UPDATE = "UPDATE llm.chat_memory SET summary=$4 WHERE chat_id=$1 AND thread_id IS NOT DISTINCT FROM $2 AND day=$3"
_INSERT = "INSERT INTO llm.chat_memory (chat_id, thread_id, day, summary, created_at) VALUES ($1,$2,$3,$4, now())"


def _days(lo: date, hi: date):
    d = lo
    while d <= hi:
        yield d
        d += timedelta(days=1)


async def _summarize(day: date, msgs: list[str]) -> str | None:
    data = await client.chat(
        parsing.MEMORY_MODEL,
        [
            {"role": "system", "content": MEMORY_SYSTEM},
            {"role": "user", "content": MEMORY_USER.format(day=day, msgs="\n".join(msgs))},
        ],
        options={"temperature": 0.3, "num_ctx": parsing.MEMORY_NUM_CTX},
        think=False,
    )
    text = data.get("message", {}).get("content", "").strip()
    return text[: parsing.MEMORY_MAX_LEN] or None


async def _write_day(conn, chat_id: int, thread_id: int | None, day: date) -> bool:
    rows = await conn.fetch(_MSGS, chat_id, thread_id, day, parsing.MEMORY_DAY_LIMIT)
    if rows:
        summary = await _summarize(day, [f"{r['username'] or '?'}: {r['text']}" for r in rows])
        if not summary:
            return False
    else:
        summary = MEMORY_EMPTY
    res = await conn.execute(_UPDATE, chat_id, thread_id, day, summary)
    if res.endswith("0"):
        await conn.execute(_INSERT, chat_id, thread_id, day, summary)
    logger.info(f"chat {chat_id}/{thread_id} {day}: {summary[:80]}")
    return True


async def refresh(day: date | None = None) -> None:
    if not settings.DATABASE_URL:
        logger.debug("no DB")
        return
    yesterday = date.today() - timedelta(days=1)
    written = 0
    try:
        async with connect() as conn:
            for c in await conn.fetch(_CHATS):
                cid, tid = c["chat_id"], c["thread_id"]
                if day is not None:
                    days = [day]
                else:
                    span = await conn.fetchrow(_SPAN, cid, tid)
                    if not span or not span["lo"]:
                        continue
                    done = {r["day"] for r in await conn.fetch(_DONE, cid, tid)}
                    days = [d for d in _days(span["lo"], min(span["hi"], yesterday)) if d not in done]
                for d in days:
                    if await _write_day(conn, cid, tid, d):
                        written += 1
    except (asyncpg.PostgresError, httpx.HTTPError, OSError) as exc:
        logger.warning(f"memory refresh failed: {exc!r}")
        return
    logger.info(f"chat memory refreshed: {written} day-summaries")
