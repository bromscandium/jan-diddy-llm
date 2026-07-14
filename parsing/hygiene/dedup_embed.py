import asyncio
import json
import math
import re

import httpx

from shared.configs import parsing
from shared.logger import logger
from shared.rendering import strip_speaker_prefix

OLLAMA_URL = parsing.OLLAMA_URL
EMBED_MODEL = parsing.EMBED_MODEL
IN_FILE = parsing.DEDUP_IN
OUT_FILE = parsing.DEDUP_OUT
SIM_THRESHOLD = parsing.DEDUP_SIM
EMBED_MAX = parsing.DEDUP_EMBED_MAX

_REPEAT = re.compile(r"(.)\1{2,}")
_NONWORD = re.compile(r"[^\w]+", re.UNICODE)


def _norm(text: str) -> str:
    reply = strip_speaker_prefix(text).lower()
    reply = _REPEAT.sub(r"\1", reply)
    return _NONWORD.sub(" ", reply).strip()


def _reply_text(sample: dict) -> str:
    for m in sample.get("messages", []):
        if m.get("role") == "assistant":
            return m["content"]
    return ""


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
    samples = []
    with open(IN_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))

    kept = []
    seen_norm: set[str] = set()
    for s in samples:
        norm = _norm(_reply_text(s))
        if norm and norm in seen_norm:
            continue
        seen_norm.add(norm)
        kept.append(s)
    n_norm = len(samples) - len(kept)

    n_embed = 0
    if EMBED_MAX and len(kept) <= EMBED_MAX:
        async with httpx.AsyncClient(timeout=60.0) as client:
            vecs = [await _embed(client, strip_speaker_prefix(_reply_text(s))) for s in kept]
        survivors, ref_vecs = [], []
        for s, v in zip(kept, vecs, strict=False):
            if v and any(_cosine(v, rv) >= SIM_THRESHOLD for rv in ref_vecs):
                n_embed += 1
                continue
            survivors.append(s)
            if v:
                ref_vecs.append(v)
        kept = survivors
    elif EMBED_MAX:
        logger.info(f"skip embedding dedup: {len(kept)} survivors > cap {EMBED_MAX}")

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for s in kept:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    logger.info(
        f"kept {len(kept)}/{len(samples)} (normalized dropped {n_norm}, embedding dropped {n_embed}) -> {OUT_FILE}"
    )


if __name__ == "__main__":
    asyncio.run(main())
