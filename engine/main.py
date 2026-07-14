from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from engine.routes import router
from shared.configs import persona
from shared.configs import serving as settings
from shared.logger import logger


async def _check_ollama() -> str:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.OLLAMA_URL}/api/tags")
            resp.raise_for_status()
            names = [m["name"] for m in resp.json().get("models", [])]
    except Exception as exc:
        return f"UNREACHABLE ({exc!r})"
    if settings.OLLAMA_MODEL in names or f"{settings.OLLAMA_MODEL}:latest" in names:
        return f"ok (model {settings.OLLAMA_MODEL} present)"
    return f"UP but model {settings.OLLAMA_MODEL} MISSING (have: {names})"


async def _check_db() -> str:
    if not settings.DATABASE_URL:
        return "no DATABASE_URL (RAG/dossier off)"
    import asyncpg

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
    yield


app = FastAPI(title="jan-diddy Persona Engine", lifespan=lifespan)
app.include_router(router)
