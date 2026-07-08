import asyncio
import json
import os

import asyncpg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_RATING = int(os.environ.get("MIN_RATING", "4"))


def _db_url() -> str:
    for line in open(os.path.join(ROOT, ".env")):
        if line.startswith("DATABASE_URL="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("DATABASE_URL not set")


def _chat_id() -> int:
    bot_env = os.path.join(os.path.dirname(ROOT), "jan-diddy", ".env")
    if os.path.exists(bot_env):
        for line in open(bot_env):
            if line.startswith("CHAT_ID="):
                return int(line.split("=", 1)[1].strip())
    return int(os.environ.get("CHAT_ID", "0"))


async def main() -> None:
    path = os.path.join(ROOT, "eval", "review.jsonl")
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rated = [r for r in rows if isinstance(r.get("rating"), int) and r["rating"] >= MIN_RATING]
    if not rated:
        print(f"нема рядків з rating>={MIN_RATING}")
        return
    conn = await asyncpg.connect(_db_url())
    chat_id = _chat_id()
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
            chat_id, r["context"], reply, r["rating"],
        )
        imported += 1
    total = await conn.fetchval("SELECT count(*) FROM llm.successful_dialogs")
    await conn.close()
    print(f"імпортовано {imported} (rating>={MIN_RATING}); всього в successful_dialogs: {total}")


if __name__ == "__main__":
    asyncio.run(main())
