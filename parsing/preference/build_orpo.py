import asyncio
import json
import math
import os

import asyncpg
import httpx

from parsing.preference.filters import clean_reply, is_usable
from shared.configs import parsing, persona
from shared.lexicon import detect_mood
from shared.logger import logger
from shared.prompts import CHAT_HEADER, SYSTEM_PROMPT
from shared.rendering import target_line

OLLAMA_URL = parsing.OLLAMA_URL
EMBED_MODEL = parsing.EMBED_MODEL
GOOD_MIN = parsing.ORPO_GOOD_MIN
BAD_MAX = parsing.ORPO_BAD_MAX
MAX_PER_USER = parsing.ORPO_MAX_PER_USER
JUDGE_FILE = parsing.JUDGE_FILE
OUT_FILE = parsing.ORPO_FILE

_QUERY = (
    "SELECT id, context, reply, score, user_id, verdict "
    "FROM llm.successful_dialogs WHERE context <> '' AND reply <> ''"
)


def _load_judge() -> dict[int, int]:
    scores: dict[int, int] = {}
    if not os.path.exists(JUDGE_FILE):
        return scores
    with open(JUDGE_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                scores[r["id"]] = r.get("judge_score", 0)
    return scores


def _combined(human: int, judge: int | None, verdict: str | None) -> int:
    if verdict == "good":
        return GOOD_MIN
    if verdict == "bad":
        return BAD_MAX
    if human != 0:
        return human
    if judge is not None and judge <= -3:
        return -1
    return 0


async def _embed(client: httpx.AsyncClient, text: str) -> list[float] | None:
    try:
        resp = await client.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text, "keep_alive": "1h"},
        )
        resp.raise_for_status()
        return resp.json().get("embedding") or None
    except Exception:
        return None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


async def main() -> None:
    url = parsing.DATABASE_URL
    conn = await asyncpg.connect(url)
    rows = await conn.fetch(_QUERY)
    await conn.close()

    judge = _load_judge()
    goods, bads = [], []
    per_user: dict[int, int] = {}
    skipped = 0
    for r in rows:
        reply = clean_reply(r["reply"])
        if not is_usable(reply):
            skipped += 1
            continue
        score = _combined(r["score"], judge.get(r["id"]), r["verdict"])
        item = {"context": r["context"], "reply": reply, "user_id": r["user_id"]}
        if score >= GOOD_MIN:
            uid = r["user_id"] or 0
            if per_user.get(uid, 0) >= MAX_PER_USER:
                continue
            per_user[uid] = per_user.get(uid, 0) + 1
            goods.append(item)
        elif score <= BAD_MAX:
            bads.append(item)

    if not goods or not bads:
        logger.info(f"not enough data: goods={len(goods)} bads={len(bads)}")
        return

    async with httpx.AsyncClient(timeout=60.0) as client:
        for g in goods:
            g["vec"] = await _embed(client, g["context"])
        for b in bads:
            b["vec"] = await _embed(client, b["context"])

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    persona_id = persona.PERSONA_SPEAKER_ID
    persona_name = persona.PERSONA_DISPLAY
    n = 0
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for g in goods:
            rejected = None
            if g.get("vec"):
                scored = [(_cosine(g["vec"], b["vec"]), b) for b in bads if b.get("vec")]
                if scored:
                    scored.sort(key=lambda x: x[0], reverse=True)
                    rejected = scored[0][1]
            if rejected is None:
                rejected = bads[n % len(bads)]
            mood = detect_mood(g["context"]) if persona.MOOD_TOKENS else None
            chosen = target_line(persona_id, persona_name, g["reply"], mood)
            rejected_text = target_line(persona_id, persona_name, rejected["reply"], mood)
            rec = {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"{CHAT_HEADER}\n{g['context']}"},
                ],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected_text}],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    logger.info(f"wrote {n} pairs -> {OUT_FILE} (goods {len(goods)}, bads {len(bads)}, skipped_junk {skipped})")


if __name__ == "__main__":
    asyncio.run(main())
