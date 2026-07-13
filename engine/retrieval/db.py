from contextlib import asynccontextmanager

import asyncpg

from shared.configs import serving as settings


@asynccontextmanager
async def connect():
    conn = await asyncpg.connect(settings.DATABASE_URL)
    try:
        yield conn
    finally:
        await conn.close()
