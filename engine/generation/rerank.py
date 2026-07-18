import json
import math
import os
import re

from engine.retrieval.embed import embed
from engine.utils.text import _EMOJI_ONE
from shared.configs import serving as settings
from shared.logger import logger
from shared.vectors import cosine

_HASHTAG = re.compile(r"#\S+")
_URL = re.compile(r"https?://\S+")

FEATURES = ["good_sim", "bad_sim", "query_sim", "len", "emoji", "uniq", "url", "hashtag"]


def features(reply: str, reply_vec: list[float] | None, query_vec: list[float] | None, centroids: dict) -> list[float]:
    words = reply.split()
    uniq = len(set(words)) / len(words) if words else 0.0
    return [
        cosine(reply_vec, centroids.get("good_centroid")),
        cosine(reply_vec, centroids.get("bad_centroid")),
        cosine(reply_vec, query_vec),
        float(len(reply)),
        float(len(_EMOJI_ONE.findall(reply))),
        uniq,
        1.0 if _URL.search(reply) else 0.0,
        1.0 if _HASHTAG.search(reply) else 0.0,
    ]


def _predict(feats: list[float], model: dict) -> float:
    mean, std, w = model["mean"], model["std"], model["weights"]
    lin = model["bias"] + sum(
        wj * ((f - m) / s if s else 0.0) for wj, f, m, s in zip(w, feats, mean, std, strict=False)
    )
    lin = max(-60.0, min(60.0, lin))
    return 1.0 / (1.0 + math.exp(-lin))


_MODEL: dict | None = None


def _load_model() -> dict | None:
    global _MODEL
    if not settings.RERANK_LEARNED:
        return None
    if _MODEL is None:
        path = settings.RERANK_MODEL_FILE
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                _MODEL = json.load(f)
            logger.info(f"reranker model loaded: {path}")
        else:
            _MODEL = {}
    return _MODEL or None


def _length_bonus(text: str) -> float:
    n = len(text)
    if n < settings.RERANK_MIN_LEN:
        return -0.3
    if n > settings.RERANK_MAX_LEN:
        return settings.RERANK_LONG_PENALTY
    return 0.0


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


def _heuristic_score(reply: str, reply_vec: list[float] | None, query_vec: list[float] | None) -> float:
    return _length_bonus(reply) + _cleanliness(reply) + settings.RERANK_SIM_WEIGHT * cosine(query_vec, reply_vec)


async def pick_best(candidates: list[str], query: str) -> str:
    usable = [c for c in candidates if c.strip()]
    if not usable:
        return ""
    if len(usable) == 1:
        return usable[0]

    model = _load_model()
    qv = await embed(query, timeout=30.0) if query else None
    cvs = [await embed(c, timeout=30.0) for c in usable] if (model or qv) else [None] * len(usable)

    if model:
        def score(c: str, cv: list[float] | None) -> float:
            return _predict(features(c, cv, qv, model), model)
    else:
        def score(c: str, cv: list[float] | None) -> float:
            return _heuristic_score(c, cv, qv)

    scored = sorted(
        ((score(c, cv), c) for c, cv in zip(usable, cvs, strict=False)),
        key=lambda x: x[0],
        reverse=True,
    )
    logger.debug(
        f"rerank ({'learned' if model else 'heuristic'}):\n"
        + "\n".join(f"  {'→' if i == 0 else ' '} {s:+.3f} {c!r}" for i, (s, c) in enumerate(scored))
    )
    return scored[0][1]
