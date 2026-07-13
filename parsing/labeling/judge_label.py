import asyncio
import json
import os
import re

import asyncpg
import httpx

from shared.configs import parsing
from shared.logger import logger
from shared.prompts import JUDGE_SYSTEM, JUDGE_USER

OLLAMA_URL = parsing.OLLAMA_URL
JUDGE_MODEL = parsing.JUDGE_MODEL
JUDGE_LIMIT = parsing.JUDGE_LIMIT
OUT_FILE = parsing.JUDGE_FILE

_QUERY = "SELECT id, context, reply, score FROM llm.successful_dialogs WHERE context <> '' AND reply <> '' ORDER BY id"

_JSON = re.compile(r"\{.*\}", re.DOTALL)


def _judge_score(j: dict) -> int:
    base = int(j.get("funny", 0)) + int(j.get("on_point", 0)) + int(j.get("in_character", 0))
    verdict = str(j.get("verdict", "neutral")).lower()
    if verdict == "good":
        return base
    if verdict == "bad":
        return -max(2, base // 2)
    return 0


async def _judge(client: httpx.AsyncClient, context: str, reply: str) -> dict | None:
    prompt = JUDGE_USER.format(context=context, reply=reply)
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.0},
        "format": "json",
    }
    try:
        resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")
        match = _JSON.search(content)
        return json.loads(match.group(0)) if match else None
    except Exception:
        return None


async def main() -> None:
    url = parsing.DATABASE_URL
    conn = await asyncpg.connect(url)
    rows = await conn.fetch(_QUERY + (f" LIMIT {JUDGE_LIMIT}" if JUDGE_LIMIT else ""))
    await conn.close()

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    done = ok = 0
    async with httpx.AsyncClient(timeout=90.0) as client:
        with open(OUT_FILE, "w", encoding="utf-8") as f:
            for r in rows:
                j = await _judge(client, r["context"], r["reply"])
                done += 1
                if j is None:
                    continue
                ok += 1
                rec = {
                    "id": r["id"],
                    "context": r["context"],
                    "reply": r["reply"],
                    "human_score": r["score"],
                    "judge": j,
                    "judge_score": _judge_score(j),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if done % 25 == 0:
                    logger.info(f"judged {done}/{len(rows)} (ok {ok})")
    logger.info(f"done: {ok}/{len(rows)} judged -> {OUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
