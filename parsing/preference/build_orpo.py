import asyncio
import json
import math
import os

import asyncpg
import httpx
from dotenv import load_dotenv

from shared.config import settings as data_settings
from shared.mood import detect_mood
from shared.persona import SYSTEM_PROMPT
from shared.rendering import target_line

load_dotenv()

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
GOOD_MIN = int(os.environ.get("ORPO_GOOD_MIN", "4"))
BAD_MAX = int(os.environ.get("ORPO_BAD_MAX", "-1"))
MAX_PER_USER = int(os.environ.get("ORPO_MAX_PER_USER", "40"))
JUDGE_FILE = os.environ.get("JUDGE_FILE", "datasets/judged.jsonl")
OUT_FILE = os.environ.get("ORPO_FILE", "datasets/orpo/train.jsonl")

_QUERY = "SELECT id, context, reply, score, user_id FROM llm.successful_dialogs WHERE context <> '' AND reply <> ''"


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


def _combined(human: int, judge: int | None) -> int:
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
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


async def main() -> None:
    url = os.environ["DATABASE_URL"]
    conn = await asyncpg.connect(url)
    rows = await conn.fetch(_QUERY)
    await conn.close()

    judge = _load_judge()
    goods, bads = [], []
    per_user: dict[int, int] = {}
    for r in rows:
        score = _combined(r["score"], judge.get(r["id"]))
        item = {"context": r["context"], "reply": r["reply"], "user_id": r["user_id"]}
        if score >= GOOD_MIN:
            uid = r["user_id"] or 0
            if per_user.get(uid, 0) >= MAX_PER_USER:
                continue
            per_user[uid] = per_user.get(uid, 0) + 1
            goods.append(item)
        elif score <= BAD_MAX:
            bads.append(item)

    if not goods or not bads:
        print(f"not enough data: goods={len(goods)} bads={len(bads)}")
        return

    async with httpx.AsyncClient(timeout=60.0) as client:
        for g in goods:
            g["vec"] = await _embed(client, g["context"])
        for b in bads:
            b["vec"] = await _embed(client, b["context"])

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    persona_id = data_settings.PERSONA_SPEAKER_ID
    persona_name = data_settings.PERSONA_DISPLAY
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
            mood = detect_mood(g["context"]) if data_settings.MOOD_TOKENS else None
            rec = {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Розмова в чаті:\n{g['context']}"},
                ],
                "chosen": [{"role": "assistant", "content": target_line(persona_id, persona_name, g["reply"], mood)}],
                "rejected": [{"role": "assistant", "content": target_line(persona_id, persona_name, rejected["reply"], mood)}],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} preference pairs -> {OUT_FILE} (goods {len(goods)}, bads {len(bads)})")


if __name__ == "__main__":
    asyncio.run(main())
