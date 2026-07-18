import asyncio
import json
import os

import asyncpg

from parsing.preference.filters import clean_reply, is_usable, pref_prompt
from shared.configs import parsing
from shared.logger import logger

GOOD_MIN = parsing.KTO_GOOD_MIN
BAD_MAX = parsing.KTO_BAD_MAX
OUT_FILE = parsing.KTO_FILE

_QUERY = """
    SELECT context, reply, score
    FROM llm.successful_dialogs
    WHERE (score >= $1 OR score <= $2) AND context <> '' AND reply <> ''
"""


async def main() -> None:
    url = parsing.DATABASE_URL
    conn = await asyncpg.connect(url)
    rows = await conn.fetch(_QUERY, GOOD_MIN, BAD_MAX)
    await conn.close()

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    good = bad = skipped = 0
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for r in rows:
            reply = clean_reply(r["reply"])
            if not is_usable(reply):
                skipped += 1
                continue
            label = r["score"] >= GOOD_MIN
            good += label
            bad += not label
            rec = {
                "prompt": pref_prompt(r["context"], fold_system=True),
                "completion": [{"role": "assistant", "content": reply}],
                "label": bool(label),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logger.info(f"wrote {good + bad} -> {OUT_FILE} (desirable={good}, undesirable={bad}, skipped_junk={skipped})")


if __name__ == "__main__":
    asyncio.run(main())
