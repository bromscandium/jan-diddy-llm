import asyncio
import json

import asyncpg

from eval._engine import path
from shared.configs import evals, serving
from shared.logger import logger


async def main() -> None:
    if not serving.DATABASE_URL:
        logger.error("DATABASE_URL not set")
        return
    review = path("eval", "data", "review.jsonl")
    rows = [json.loads(line) for line in open(review) if line.strip()]
    rated = [r for r in rows if isinstance(r.get("rating"), int) and r["rating"] >= evals.EVAL_MIN_RATING]
    if not rated:
        logger.warning(f"no rows with rating>={evals.EVAL_MIN_RATING}")
        return
    conn = await asyncpg.connect(serving.DATABASE_URL)
    imported = 0
    for r in rated:
        reply = (r.get("generated") or "").strip()
        if not reply:
            continue
        exists = await conn.fetchval(
            "SELECT 1 FROM llm.successful_dialogs WHERE context=$1 AND reply=$2", r["context"], reply
        )
        if exists:
            continue
        await conn.execute(
            "INSERT INTO llm.successful_dialogs (chat_id, context, reply, score) VALUES ($1,$2,$3,$4)",
            evals.EVAL_CHAT_ID, r["context"], reply, r["rating"],
        )
        imported += 1
    total = await conn.fetchval("SELECT count(*) FROM llm.successful_dialogs")
    await conn.close()
    logger.info(f"imported {imported} (rating>={evals.EVAL_MIN_RATING}); total: {total}")


if __name__ == "__main__":
    asyncio.run(main())
