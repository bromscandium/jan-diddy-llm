import json
import math
import os
import re

from engine.retrieval.embed import embed
from engine.utils.text import _EMOJI_ONE
from shared.configs import serving as settings
from shared.logger import logger

_HASHTAG = re.compile(r"#\S+")
_URL = re.compile(r"https?://\S+")

FEATURES = ["good_sim", "bad_sim", "query_sim", "len", "emoji", "uniq", "url", "hashtag"]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def features(reply: str, reply_vec: list[float] | None, query_vec: list[float] | None, centroids: dict) -> list[float]:
    words = reply.split()
    uniq = len(set(words)) / len(words) if words else 0.0
    good_c = centroids.get("good_centroid")
    bad_c = centroids.get("bad_centroid")
    return [
        _cosine(reply_vec, good_c) if reply_vec and good_c else 0.0,
        _cosine(reply_vec, bad_c) if reply_vec and bad_c else 0.0,
        _cosine(reply_vec, query_vec) if reply_vec and query_vec else 0.0,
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


async def pick_best(candidates: list[str], query: str) -> str:
    usable = [c for c in candidates if c.strip()]
    if not usable:
        return ""
    if len(usable) == 1:
        return usable[0]

    model = _load_model()
    qv = await embed(query, timeout=30.0) if query else None

    if model:
        scored_m: list[tuple[float, list[float], str]] = []
        for c in usable:
            cv = await embed(c, timeout=30.0)
            feats = features(c, cv, qv, model)
            scored_m.append((_predict(feats, model), feats, c))
        scored_m.sort(key=lambda x: x[0], reverse=True)
        logger.debug(
            "rerank (learned):\n"
            + "\n".join(
                f"  {'→' if i == 0 else ' '} p={p:.3f} "
                + " ".join(f"{k}{v:+.2f}" for k, v in zip(FEATURES, feats, strict=False))
                + f" {c!r}"
                for i, (p, feats, c) in enumerate(scored_m)
            )
        )
        return scored_m[0][2]

    scored: list[tuple[float, float, float, float, str]] = []
    for c in usable:
        lb = _length_bonus(c)
        cl = _cleanliness(c)
        sim = 0.0
        if qv:
            cv = await embed(c, timeout=30.0)
            if cv:
                sim = settings.RERANK_SIM_WEIGHT * _cosine(qv, cv)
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
