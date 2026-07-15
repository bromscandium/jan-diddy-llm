import asyncio
import json
import os

import httpx

from engine.generation.rerank import FEATURES, features
from shared.configs import parsing, serving
from shared.logger import logger
from shared.rendering import strip_speaker_prefix

GRADES = "datasets/labeled/grades.jsonl"
OUT = serving.RERANK_MODEL_FILE
_SKIP = ("Зараз", "Розмова", "—")
_TEST_EVERY = 5
_EPOCHS = 600
_LR = 0.2
_L2 = 0.01


def _last_query(context: str) -> str:
    for line in reversed(context.splitlines()):
        line = line.strip()
        if not line or line.startswith(_SKIP):
            continue
        return line.split(": ", 1)[1].strip() if ": " in line else line
    return ""


async def _embed(client: httpx.AsyncClient, text: str) -> list[float] | None:
    if not text:
        return None
    try:
        resp = await client.post(
            f"{parsing.OLLAMA_URL}/api/embeddings",
            json={"model": parsing.EMBED_MODEL, "prompt": text, "keep_alive": "1h"},
        )
        resp.raise_for_status()
        return resp.json().get("embedding") or None
    except Exception:
        return None


def _mean_vec(vecs: list[list[float]]) -> list[float] | None:
    vecs = [v for v in vecs if v]
    if not vecs:
        return None
    n = len(vecs[0])
    return [sum(v[i] for v in vecs) / len(vecs) for i in range(n)]


def _auc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels, strict=False) if y]
    neg = [s for s, y in zip(scores, labels, strict=False) if not y]
    if not pos or not neg:
        return float("nan")
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _sigmoid(x: float) -> float:
    x = max(-60.0, min(60.0, x))
    return 1.0 / (1.0 + 2.718281828459045**-x)


def _train(x_tr: list[list[float]], y_tr: list[int]) -> tuple[list[float], float]:
    d = len(x_tr[0])
    pos = sum(y_tr)
    neg = len(y_tr) - pos
    w_pos = len(y_tr) / (2 * pos) if pos else 1.0
    w_neg = len(y_tr) / (2 * neg) if neg else 1.0
    w = [0.0] * d
    b = 0.0
    for _ in range(_EPOCHS):
        gw = [0.0] * d
        gb = 0.0
        for xi, yi in zip(x_tr, y_tr, strict=False):
            p = _sigmoid(b + sum(w[j] * xi[j] for j in range(d)))
            err = (w_pos if yi else w_neg) * (p - yi)
            for j in range(d):
                gw[j] += err * xi[j]
            gb += err
        for j in range(d):
            w[j] -= _LR * (gw[j] / len(x_tr) + _L2 * w[j])
        b -= _LR * gb / len(x_tr)
    return w, b


async def main() -> None:
    rows = []
    with open(GRADES, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("verdict") not in ("good", "bad"):
                continue
            reply = strip_speaker_prefix(r["reply"])
            if not reply:
                continue
            label = 1 if r["verdict"] == "good" else 0
            rows.append({"reply": reply, "query": _last_query(r["context"]), "label": label})

    if not rows:
        logger.info("no graded rows")
        return

    async with httpx.AsyncClient(timeout=60.0) as client:
        for r in rows:
            r["rv"] = await _embed(client, r["reply"])
            r["qv"] = await _embed(client, r["query"])

    test_idx = set(range(0, len(rows), _TEST_EVERY))
    tr = [r for i, r in enumerate(rows) if i not in test_idx]
    te = [r for i, r in enumerate(rows) if i in test_idx]

    centroids = {
        "good_centroid": _mean_vec([r["rv"] for r in tr if r["label"] == 1]),
        "bad_centroid": _mean_vec([r["rv"] for r in tr if r["label"] == 0]),
    }

    def feats(r):
        return features(r["reply"], r["rv"], r["qv"], centroids)

    x_all = [feats(r) for r in tr]
    d = len(x_all[0])
    mean = [sum(x[j] for x in x_all) / len(x_all) for j in range(d)]
    std = [(sum((x[j] - mean[j]) ** 2 for x in x_all) / len(x_all)) ** 0.5 or 1.0 for j in range(d)]

    def z(x):
        return [(x[j] - mean[j]) / std[j] for j in range(d)]

    x_tr = [z(x) for x in x_all]
    y_tr = [r["label"] for r in tr]
    w, b = _train(x_tr, y_tr)

    model = {
        "features": FEATURES,
        "good_centroid": centroids["good_centroid"],
        "bad_centroid": centroids["bad_centroid"],
        "mean": mean,
        "std": std,
        "weights": w,
        "bias": b,
    }

    te_scores = [_sigmoid(b + sum(w[j] * z(feats(r))[j] for j in range(d))) for r in te]
    tr_scores = [_sigmoid(b + sum(w[j] * xi[j] for j in range(d))) for xi in x_tr]
    auc_te = _auc(te_scores, [r["label"] for r in te])
    auc_tr = _auc(tr_scores, y_tr)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False)

    weights_str = " ".join(f"{k}={v:+.2f}" for k, v in zip(FEATURES, w, strict=False))
    logger.info(
        f"reranker trained: n={len(rows)} (good={sum(r['label'] for r in rows)}) "
        f"train_auc={auc_tr:.3f} test_auc={auc_te:.3f} -> {OUT}"
    )
    logger.info(f"weights: {weights_str} bias={b:+.2f}")


if __name__ == "__main__":
    asyncio.run(main())
