import re

import asyncpg
import httpx

from shared.configs import serving as settings
from shared.logger import logger

_MENTION = re.compile(r"@\w+")

_SEARCH = f"""
    SELECT context, reply, 1 - (embedding <=> $2::vector) AS sim
    FROM llm.successful_dialogs
    WHERE score >= {settings.RAG_MIN_SCORE} AND embedding IS NOT NULL AND ($1::bigint IS NULL OR chat_id = $1)
    ORDER BY embedding <=> $2::vector
    LIMIT $3
"""

_FALLBACK = f"""
    SELECT context, reply
    FROM llm.successful_dialogs
    WHERE score >= {settings.RAG_MIN_SCORE} AND ($1::bigint IS NULL OR chat_id = $1)
    ORDER BY score DESC, created_at DESC
    LIMIT $2
"""

_TO_EMBED = f"SELECT id, context FROM llm.successful_dialogs WHERE score >= {settings.RAG_MIN_SCORE} AND embedding IS NULL LIMIT $1"


def _strip_mentions(text: str) -> str:
    return re.sub(r"\s{2,}", " ", _MENTION.sub("", text)).strip()


def _vec(embedding: list[float]) -> str:
    return "[" + ",".join(str(x) for x in embedding) + "]"


async def _embed(text: str) -> list[float] | None:
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{settings.OLLAMA_URL}/api/embeddings",
                json={"model": settings.EMBED_MODEL, "prompt": text, "keep_alive": "1h"},
            )
            resp.raise_for_status()
            return resp.json().get("embedding") or None
    except Exception as exc:
        logger.warning(f"embed failed: {exc!r}")
        return None


async def _backfill(conn) -> None:
    rows = await conn.fetch(_TO_EMBED, settings.RAG_BACKFILL)
    for r in rows:
        e = await _embed(r["context"])
        if e:
            await conn.execute("UPDATE llm.successful_dialogs SET embedding=$1::vector WHERE id=$2", _vec(e), r["id"])


async def fetch_dossier(user_id: int | None) -> str | None:
    if not user_id or not settings.DATABASE_URL:
        return None
    conn = None
    try:
        conn = await asyncpg.connect(settings.DATABASE_URL)
        return await conn.fetchval("SELECT notes FROM llm.user_profiles WHERE user_id = $1", user_id)
    except Exception as exc:
        logger.warning(f"dossier fetch failed: {exc!r}")
        return None
    finally:
        if conn is not None:
            await conn.close()


async def fetch_dossiers(user_ids: list[int]) -> dict[int, str]:
    if not user_ids or not settings.DATABASE_URL:
        return {}
    conn = None
    try:
        conn = await asyncpg.connect(settings.DATABASE_URL)
        rows = await conn.fetch(
            "SELECT user_id, notes FROM llm.user_profiles WHERE user_id = ANY($1::bigint[]) AND notes IS NOT NULL",
            user_ids,
        )
        return {r["user_id"]: r["notes"] for r in rows}
    except Exception as exc:
        logger.warning(f"dossier batch fetch failed: {exc!r}")
        return {}
    finally:
        if conn is not None:
            await conn.close()


async def fetch_examples(
    chat_id: int | None, top_k: int, query: str = "", target_username: str | None = None
) -> list[tuple[str, str]]:
    if not settings.RAG_ENABLED or not settings.DATABASE_URL:
        return []
    conn = None
    try:
        conn = await asyncpg.connect(settings.DATABASE_URL)
        await _backfill(conn)
        qv = await _embed(query) if query else None
        if qv is None:
            rows = await conn.fetch(_FALLBACK, chat_id, top_k)
            return [(_strip_mentions(r["context"]), _strip_mentions(r["reply"])) for r in rows]
        rows = await conn.fetch(_SEARCH, chat_id, _vec(qv), top_k * 3)
    except Exception as exc:
        logger.warning(f"RAG fetch failed: {exc!r}")
        return []
    finally:
        if conn is not None:
            await conn.close()

    user = target_username.lower() if target_username else None
    scored = []
    for r in rows:
        if r["sim"] < settings.RAG_MIN_SIM:
            continue
        rank = r["sim"] + (0.1 if user and user in r["context"].lower() else 0.0)
        scored.append((rank, r["context"], r["reply"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(_strip_mentions(c), _strip_mentions(rep)) for _, c, rep in scored[:top_k]]
