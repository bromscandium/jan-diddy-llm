import asyncpg

from engine.retrieval.db import connect
from shared.configs import serving as settings
from shared.logger import logger

_FETCH = """
    SELECT day, summary FROM llm.chat_memory
    WHERE chat_id = $1 AND thread_id IS NOT DISTINCT FROM $2
    ORDER BY day DESC LIMIT $3
"""


async def fetch_memory(chat_id: int | None, thread_id: int | None, days: int) -> list[tuple[str, str]]:
    if not settings.MEMORY_ENABLED or not settings.DATABASE_URL or chat_id is None:
        logger.debug("memory off / no DB / no chat")
        return []
    try:
        async with connect() as conn:
            rows = await conn.fetch(_FETCH, chat_id, thread_id, days)
    except (asyncpg.PostgresError, OSError) as exc:
        logger.warning(f"memory fetch failed: {exc!r}")
        return []
    return [(str(r["day"]), r["summary"]) for r in reversed(rows)]
