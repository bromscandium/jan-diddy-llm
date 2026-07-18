from engine.providers import client
from shared.configs import serving as settings

_TO_EMBED = """
    SELECT id, context FROM llm.successful_dialogs
    WHERE score >= $1 AND embedding IS NULL LIMIT $2
"""


async def embed(text: str, timeout: float = 60.0) -> list[float] | None:
    return await client.embed(settings.EMBED_MODEL, text, timeout=timeout)


async def backfill(conn) -> None:
    rows = await conn.fetch(_TO_EMBED, settings.RAG_MIN_SCORE, settings.RAG_BACKFILL)
    for r in rows:
        e = await embed(r["context"])
        if e:
            await conn.execute("UPDATE llm.successful_dialogs SET embedding=$1 WHERE id=$2", e, r["id"])
