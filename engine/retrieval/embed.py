import httpx

from shared.configs import serving as settings
from shared.logger import logger

_TO_EMBED = f"""
    SELECT id, context FROM llm.successful_dialogs
    WHERE score >= {settings.RAG_MIN_SCORE} AND embedding IS NULL LIMIT $1
"""


def vec(embedding: list[float]) -> str:
    return "[" + ",".join(str(x) for x in embedding) + "]"


async def embed(text: str, timeout: float = 60.0) -> list[float] | None:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{settings.OLLAMA_URL}/api/embeddings",
                json={"model": settings.EMBED_MODEL, "prompt": text, "keep_alive": "1h"},
            )
            resp.raise_for_status()
            return resp.json().get("embedding") or None
    except Exception as exc:
        logger.warning(f"embed failed: {exc!r}")
        return None


async def backfill(conn) -> None:
    rows = await conn.fetch(_TO_EMBED, settings.RAG_BACKFILL)
    for r in rows:
        e = await embed(r["context"])
        if e:
            await conn.execute("UPDATE llm.successful_dialogs SET embedding=$1::vector WHERE id=$2", vec(e), r["id"])
