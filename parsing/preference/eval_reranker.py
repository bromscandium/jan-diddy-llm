import asyncio
import json
from collections import defaultdict

from engine.generation.rerank import _cleanliness, _length_bonus, _predict, features
from engine.retrieval.embed import embed
from shared.configs import serving
from shared.logger import logger

GRADES = "datasets/labeled/grades.jsonl"
MODEL_FILE = serving.RERANK_MODEL_FILE


def _load_sets() -> list[dict]:
    groups: dict[str, dict] = defaultdict(lambda: {"query": "", "cands": []})
    with open(GRADES, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("source") != "capture":
                continue
            base = r["key"].split("#", 1)[0]
            groups[base]["query"] = r.get("context", "")
            groups[base]["cands"].append((r["reply"], 1 if r["verdict"] == "good" else 0))
    sets = []
    for g in groups.values():
        labels = [y for _, y in g["cands"]]
        if 0 < sum(labels) < len(labels):
            sets.append(g)
    return sets


def _heuristic_scores(cands: list[str], qv, cvs) -> list[float]:
    out = []
    for c, cv in zip(cands, cvs, strict=False):
        sim = serving.RERANK_SIM_WEIGHT * _cos(qv, cv) if (qv and cv) else 0.0
        out.append(_length_bonus(c) + _cleanliness(c) + sim)
    return out


def _cos(a, b) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


async def main() -> None:
    sets = _load_sets()
    if not sets:
        logger.info("no mixed capture sets labeled yet (need sets with both good and bad)")
        return

    model = None
    try:
        with open(MODEL_FILE, encoding="utf-8") as f:
            model = json.load(f)
    except FileNotFoundError:
        logger.info(f"no learned model at {MODEL_FILE}; run train_reranker first")

    learned_hit = heur_hit = 0
    rand_exp = 0.0
    n = len(sets)

    for s in sets:
        cands = [c for c, _ in s["cands"]]
        labels = [y for _, y in s["cands"]]
        qv = await embed(s["query"], timeout=30.0) if s["query"] else None
        cvs = [await embed(c, timeout=30.0) for c in cands]

        hs = _heuristic_scores(cands, qv, cvs)
        if labels[max(range(len(cands)), key=lambda i: hs[i])]:
            heur_hit += 1

        if model:
            ms = [_predict(features(c, cv, qv, model), model) for c, cv in zip(cands, cvs, strict=False)]
            if labels[max(range(len(cands)), key=lambda i: ms[i])]:
                learned_hit += 1

        rand_exp += sum(labels) / len(labels)

    logger.info(f"within-context top-1 over {n} mixed sets (in-sample):")
    if model:
        logger.info(f"  learned  : {learned_hit / n:.3f} ({learned_hit}/{n})")
    logger.info(f"  heuristic: {heur_hit / n:.3f} ({heur_hit}/{n})")
    logger.info(f"  random   : {rand_exp / n:.3f} (expected)")


if __name__ == "__main__":
    asyncio.run(main())
