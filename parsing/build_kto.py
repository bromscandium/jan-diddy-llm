import asyncio
import json
import os

import asyncpg
from dotenv import load_dotenv

from shared.persona import SYSTEM_PROMPT

load_dotenv()

GOOD_MIN = int(os.environ.get("KTO_GOOD_MIN", "4"))
BAD_MAX = int(os.environ.get("KTO_BAD_MAX", "-1"))
OUT_FILE = os.environ.get("KTO_FILE", "datasets/kto/train.jsonl")

_QUERY = """
    SELECT context, reply, score
    FROM llm.successful_dialogs
    WHERE (score >= $1 OR score <= $2) AND context <> '' AND reply <> ''
"""


def _prompt(context: str) -> list[dict]:
    return [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\nРозмова в чаті:\n{context}"}]


async def main() -> None:
    url = os.environ["DATABASE_URL"]
    conn = await asyncpg.connect(url)
    rows = await conn.fetch(_QUERY, GOOD_MIN, BAD_MAX)
    await conn.close()

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    good = bad = 0
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for r in rows:
            label = r["score"] >= GOOD_MIN
            good += label
            bad += not label
            rec = {
                "prompt": _prompt(r["context"]),
                "completion": [{"role": "assistant", "content": r["reply"]}],
                "label": bool(label),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"wrote {good + bad} samples -> {OUT_FILE} (desirable={good}, undesirable={bad})")


if __name__ == "__main__":
    asyncio.run(main())
