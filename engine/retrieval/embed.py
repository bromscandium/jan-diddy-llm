from engine.providers import client
from shared.configs import serving as settings

_TO_EMBED = f"""
    SELECT id, context FROM llm.successful_dialogs
    WHERE score >= {settings.RAG_MIN_SCORE} AND embedding IS NULL LIMIT $1
"""


def vec(embedding: list[float]) -> str:
    return "[" + ",".join(str(x) for x in embedding) + "]"


async def embed(text: str, timeout: float = 60.0) -> list[float] | None:
    return await client.embed(settings.EMBED_MODEL, text, timeout=timeout)


async def backfill(conn) -> None:
    rows = await conn.fetch(_TO_EMBED, settings.RAG_BACKFILL)
    for r in rows:
        e = await embed(r["context"])
        if e:
            await conn.execute("UPDATE llm.successful_dialogs SET embedding=$1::vector WHERE id=$2", vec(e), r["id"])
