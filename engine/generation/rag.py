import asyncpg

from engine.config import settings
from shared.logger import logger

_QUERY = """
    SELECT context, reply
    FROM llm.successful_dialogs
    WHERE ($1::bigint IS NULL OR chat_id = $1)
    ORDER BY score DESC, created_at DESC
    LIMIT $2
"""


async def fetch_examples(chat_id: int | None, top_k: int) -> list[tuple[str, str]]:
    if not settings.RAG_ENABLED or not settings.DATABASE_URL:
        return []
    conn = None
    try:
        conn = await asyncpg.connect(settings.DATABASE_URL)
        rows = await conn.fetch(_QUERY, chat_id, top_k)
        return [(r["context"], r["reply"]) for r in rows]
    except Exception as exc:
        logger.warning(f"RAG fetch failed: {exc}")
        return []
    finally:
        if conn is not None:
            await conn.close()
