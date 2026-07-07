import asyncio
import os

import asyncpg
import orjson
from dotenv import load_dotenv

from shared.persona import SYSTEM_PROMPT


async def main() -> None:
    load_dotenv()
    database_url = os.environ["DATABASE_URL"]
    out = os.environ.get("SUCCESS_OUT", "datasets/finetune/successful.jsonl")

    conn = await asyncpg.connect(database_url)
    rows = await conn.fetch("SELECT context, reply FROM llm.successful_dialogs ORDER BY created_at")
    await conn.close()

    with open(out, "wb") as f:
        for row in rows:
            sample = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": row["context"]},
                    {"role": "assistant", "content": row["reply"]},
                ]
            }
            f.write(orjson.dumps(sample) + b"\n")

    print(f"{len(rows)} dialogs -> {out}")


if __name__ == "__main__":
    asyncio.run(main())
