import asyncpg

from engine.retrieval.db import connect
from shared.configs import serving as settings
from shared.logger import logger


async def fetch_dossiers(user_ids: list[int]) -> dict[int, str]:
    if not user_ids or not settings.DATABASE_URL:
        logger.debug("no user_ids / no DB")
        return {}
    try:
        async with connect() as conn:
            rows = await conn.fetch(
                "SELECT user_id, notes FROM llm.user_profiles WHERE user_id = ANY($1::bigint[]) AND notes IS NOT NULL",
                user_ids,
            )
            return {r["user_id"]: r["notes"] for r in rows}
    except (asyncpg.PostgresError, OSError) as exc:
        logger.warning(f"dossier batch fetch failed: {exc!r}")
        return {}
