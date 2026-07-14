import math
import re

from engine.retrieval.embed import embed
from shared.configs import serving as settings
from shared.logger import logger

_HASHTAG = re.compile(r"#\S+")
_URL = re.compile(r"https?://\S+")


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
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

    qv = await embed(query, timeout=30.0) if query else None
    scored: list[tuple[float, float, float, float, str]] = []
    for c in usable:
        lb = _length_bonus(c)
        cl = _cleanliness(c)
        sim = 0.0
        if qv:
            cv = await embed(c, timeout=30.0)
            if cv:
                sim = _cosine(qv, cv)
        scored.append((lb + cl + sim, lb, cl, sim, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    logger.debug(
        "rerank:\n"
        + "\n".join(
            f"  {'→' if i == 0 else ' '} {tot:+.3f} (len{lb:+.2f} clean{cl:+.2f} sim{sim:+.2f}) {c!r}"
            for i, (tot, lb, cl, sim, c) in enumerate(scored)
        )
    )
    return scored[0][4]
