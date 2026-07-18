from contextlib import asynccontextmanager

import asyncpg
from pgvector.asyncpg import register_vector

from shared.configs import serving as settings

_pool: asyncpg.Pool | None = None


async def _register(conn) -> None:
    await register_vector(conn)


async def init_pool() -> None:
    global _pool
    if _pool is None and settings.DATABASE_URL:
        _pool = await asyncpg.create_pool(settings.DATABASE_URL, init=_register)


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


@asynccontextmanager
async def connect():
    if _pool is not None:
        async with _pool.acquire() as conn:
            yield conn
    else:
        conn = await asyncpg.connect(settings.DATABASE_URL)
        try:
            await _register(conn)
            yield conn
        finally:
            await conn.close()
