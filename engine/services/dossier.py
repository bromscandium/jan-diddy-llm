import asyncpg
import httpx

from engine.providers import client
from engine.retrieval.db import connect
from shared.configs import parsing
from shared.configs import serving as settings
from shared.logger import logger
from shared.prompts import DOSSIER_SYSTEM, DOSSIER_USER

_MSGS = "SELECT text FROM llm.messages WHERE user_id = $1 AND text <> '' ORDER BY id DESC LIMIT $2"
_NAME = "SELECT max(username) FROM llm.messages WHERE user_id = $1"
_MIN = 10


async def _summarize(name: str, msgs: list[str]) -> str | None:
    data = await client.chat(
        parsing.DOSSIER_MODEL,
        [
            {"role": "system", "content": DOSSIER_SYSTEM},
            {"role": "user", "content": DOSSIER_USER.format(name=name, msgs="\n".join(msgs))},
        ],
        options={"temperature": 0.3},
        think=False,
    )
    text = data.get("message", {}).get("content", "").strip()
    return text[: parsing.DOSSIER_MAX_LEN] or None


async def refresh(user_ids: list[int]) -> None:
    if not settings.DATABASE_URL or not user_ids:
        logger.debug("no DB / no user_ids")
        return
    done = 0
    try:
        async with connect() as conn:
            for uid in user_ids:
                rows = await conn.fetch(_MSGS, uid, parsing.DOSSIER_RECENT)
                if len(rows) < _MIN:
                    continue
                name = await conn.fetchval(_NAME, uid)
                notes = await _summarize(name or "?", [r["text"] for r in rows])
                if not notes:
                    continue
                res = await conn.execute("UPDATE llm.user_profiles SET notes=$2 WHERE user_id=$1", uid, notes)
                if res.endswith("0"):
                    await conn.execute(
                        "INSERT INTO llm.user_profiles (user_id, username, notes, created_at) VALUES ($1,$2,$3, now())",
                        uid, name, notes,
                    )
                done += 1
    except (asyncpg.PostgresError, httpx.HTTPError, OSError) as exc:
        logger.warning(f"dossier refresh failed: {exc!r}")
        return
    logger.info(f"dossiers refreshed: {done}/{len(user_ids)}")
