from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI

from engine.providers import client
from engine.retrieval.db import close_pool, connect, init_pool
from engine.retrieval.embed import backfill
from engine.routes import routers
from shared.configs import persona
from shared.configs import serving as settings
from shared.logger import logger


async def _check_ollama() -> str:
    try:
        names = await client.tags()
    except Exception as exc:
        return f"UNREACHABLE ({exc!r})"
    if settings.OLLAMA_MODEL in names or f"{settings.OLLAMA_MODEL}:latest" in names:
        return f"ok (model {settings.OLLAMA_MODEL} present)"
    return f"UP but model {settings.OLLAMA_MODEL} MISSING (have: {names})"


async def _check_db() -> str:
    if not settings.DATABASE_URL:
        return "no DATABASE_URL (RAG/dossier off)"
    try:
        conn = await asyncpg.connect(settings.DATABASE_URL, timeout=5)
        await conn.close()
    except Exception as exc:
        return f"UNREACHABLE ({exc!r})"
    return "ok"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Persona Engine up | backend={settings.MODEL_BACKEND} model={settings.OLLAMA_MODEL}")
    ollama = await _check_ollama()
    (logger.info if ollama.startswith("ok") else logger.warning)(f"startup | ollama: {ollama}")
    db = await _check_db()
    (logger.info if db.startswith(("ok", "no ")) else logger.warning)(f"startup | db: {db}")
    if not settings.ENGINE_SECRET:
        logger.warning("startup | ENGINE_SECRET UNSET — auth OPEN; do not expose this port to untrusted networks.")
    logger.info(
        f"startup | format={persona.PERSONA_FORMAT} rag={'on' if settings.RAG_ENABLED else 'off'} "
        f"candidates={settings.NUM_CANDIDATES} max_tokens={settings.MAX_REPLY_TOKENS} ctx={settings.CONTEXT_MESSAGES}"
    )
    if settings.DATABASE_URL:
        await init_pool()
        if settings.RAG_ENABLED:
            try:
                async with connect() as conn:
                    await backfill(conn)
            except (asyncpg.PostgresError, OSError) as exc:
                logger.warning(f"startup backfill skipped: {exc!r}")
    yield
    await close_pool()


app = FastAPI(title="jan-diddy Persona Engine", lifespan=lifespan)
for _router in routers:
    app.include_router(_router)
