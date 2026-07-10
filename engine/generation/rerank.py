import math
import re

import httpx

from shared.configs import serving as settings
from shared.logger import logger

_HASHTAG = re.compile(r"#\S+")
_URL = re.compile(r"https?://\S+")


async def _embed(text: str) -> list[float] | None:
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{settings.OLLAMA_URL}/api/embeddings",
                json={"model": settings.EMBED_MODEL, "prompt": text, "keep_alive": "1h"},
            )
            resp.raise_for_status()
            return resp.json().get("embedding") or None
    except Exception as exc:
        logger.warning(f"rerank embed failed: {exc!r}")
        return None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _length_bonus(text: str) -> float:
    n = len(text)
    if n < settings.RERANK_MIN_LEN or n > settings.RERANK_MAX_LEN:
        return -0.3
    return 0.1


def _cleanliness(text: str) -> float:
    penalty = 0.0
    if _URL.search(text):
        penalty -= 0.5
    if _HASHTAG.search(text):
        penalty -= 0.2
    words = text.split()
    if words and len(set(words)) / len(words) < 0.5:
        penalty -= 0.3
    return penalty


async def pick_best(candidates: list[str], query: str) -> str:
    usable = [c for c in candidates if c.strip()]
    if not usable:
        return ""
    if len(usable) == 1:
        return usable[0]

    qv = await _embed(query) if query else None
    scored: list[tuple[float, str]] = []
    for c in usable:
        score = _length_bonus(c) + _cleanliness(c)
        if qv:
            cv = await _embed(c)
            if cv:
                score += _cosine(qv, cv)
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]
