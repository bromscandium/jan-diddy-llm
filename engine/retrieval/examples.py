import re

import asyncpg

from engine.retrieval.db import connect
from engine.retrieval.embed import embed
from shared.configs import serving as settings
from shared.logger import logger

_MENTION = re.compile(r"@\w+")

_SEARCH = """
    SELECT context, reply, 1 - (embedding <=> $3) AS sim
    FROM llm.successful_dialogs
    WHERE score >= $1 AND embedding IS NOT NULL AND ($2::bigint IS NULL OR chat_id = $2)
    ORDER BY embedding <=> $3
    LIMIT $4
"""

_FALLBACK = """
    SELECT context, reply
    FROM llm.successful_dialogs
    WHERE score >= $1 AND ($2::bigint IS NULL OR chat_id = $2)
    ORDER BY score DESC, created_at DESC
    LIMIT $3
"""


def _strip_mentions(text: str) -> str:
    return re.sub(r"\s{2,}", " ", _MENTION.sub("", text)).strip()


async def fetch_examples(
    chat_id: int | None, top_k: int, query: str = "", target_username: str | None = None
) -> list[tuple[str, str]]:
    if not settings.RAG_ENABLED or not settings.DATABASE_URL:
        logger.debug("RAG off / no DB")
        return []
    try:
        async with connect() as conn:
            qv = await embed(query) if query else None
            if qv is None:
                rows = await conn.fetch(_FALLBACK, settings.RAG_MIN_SCORE, chat_id, top_k)
                return [(_strip_mentions(r["context"]), _strip_mentions(r["reply"])) for r in rows]
            rows = await conn.fetch(_SEARCH, settings.RAG_MIN_SCORE, chat_id, qv, top_k * 3)
    except (asyncpg.PostgresError, OSError) as exc:
        logger.warning(f"RAG fetch failed: {exc!r}")
        return []

    user = target_username.lower() if target_username else None
    scored = []
    for r in rows:
        if r["sim"] < settings.RAG_MIN_SIM:
            continue
        rank = r["sim"] + (0.1 if user and user in r["context"].lower() else 0.0)
        scored.append((rank, r["context"], r["reply"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(_strip_mentions(c), _strip_mentions(rep)) for _, c, rep in scored[:top_k]]
