import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import orjson
from tqdm import tqdm

from shared.config import settings
from shared.logger import logger
from shared.persona import SYSTEM_PROMPT

MIN_TARGET_LEN = 10
MAX_TARGET_LEN = 280
_ONLY_SYMBOLS = re.compile(r"^[\W\d_]+$")


def _keep_target(text: str) -> bool:
    t = text.strip()
    if len(t) < MIN_TARGET_LEN or len(t) > MAX_TARGET_LEN:
        return False
    if _ONLY_SYMBOLS.match(t):
        return False
    return True


def _load_clean(clean_dir: Path) -> list[dict]:
    records: dict[int, dict] = {}
    files = sorted(clean_dir.glob("*.jsonl"))
    if not files:
        return []
    for fp in files:
        logger.info(f"loading {fp.name}")
        with open(fp, "rb") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = orjson.loads(line)
                if rec.get("id") is not None:
                    records.setdefault(rec["id"], rec)
    logger.info(f"{len(records)} unique messages from {len(files)} file(s)")
    return list(records.values())


def _fmt(rec: dict) -> str:
    return f"{rec['from']}: {rec['text']}"


def _build_context(m: dict, msgs: list[dict], i: int, by_id: dict[int, dict]) -> list[dict]:
    ctx = list(msgs[max(0, i - settings.CONTEXT_WINDOW):i])
    ids = {c["id"] for c in ctx}
    rid = m.get("reply_to")
    if rid is not None and rid not in ids:
        rr = by_id.get(rid)
        if rr is not None and rr["topic"] == m["topic"] and rr["ts"] <= m["ts"]:
            ctx = [rr, *ctx]
    return ctx


def build(clean_dir: Path | None = None, out_dir: Path | None = None) -> None:
    clean_dir = clean_dir or settings.clean_dir
    out_dir = out_dir or settings.finetune_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    records = _load_clean(clean_dir)
    if not records:
        logger.warning(f"No clean records in {clean_dir}. Run the parser first.")
        return

    records.sort(key=lambda r: (r["ts"], r["id"]))
    by_id = {r["id"]: r for r in records}

    topics: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        topics[r["topic"]].append(r)

    modulo = max(2, round(1 / settings.VAL_RATIO)) if settings.VAL_RATIO > 0 else 0
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    log_path = out_dir / "clean_log.txt"

    n_train = n_val = 0
    n_dropped = n_dup = 0
    seen: set[int] = set()
    ctx_sizes: list[int] = []

    with (
        open(train_path, "wb") as tf,
        open(val_path, "wb") as vf,
        open(log_path, "w", encoding="utf-8") as lf,
    ):
        for r in records:
            lf.write(f"{_fmt(r)}\n")

        for _topic, msgs in tqdm(topics.items(), desc="topics", unit=" topic"):
            for i, m in enumerate(msgs):
                context = _build_context(m, msgs, i, by_id)
                if not context:
                    continue
                if not _keep_target(m["text"]):
                    n_dropped += 1
                    continue
                ctx_text = "\n".join(_fmt(c) for c in context)
                key = hash((ctx_text, m["text"]))
                if key in seen:
                    n_dup += 1
                    continue
                seen.add(key)
                sample = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": ctx_text},
                        {"role": "assistant", "content": m["text"]},
                    ]
                }
                line = orjson.dumps(sample) + b"\n"
                if modulo and (m["id"] % modulo == 0):
                    vf.write(line)
                    n_val += 1
                else:
                    tf.write(line)
                    n_train += 1
                ctx_sizes.append(len(context))

    total = n_train + n_val
    logger.info(f"pairs: {total} (train {n_train}, val {n_val}) across {len(topics)} topics")
    logger.info(f"filtered out: {n_dropped} short/long/symbol targets, {n_dup} duplicates")
    if ctx_sizes:
        logger.info(
            f"context size: avg {sum(ctx_sizes) / len(ctx_sizes):.1f}, "
            f"median {median(ctx_sizes)}, max {max(ctx_sizes)}"
        )
    logger.info(f"wrote {train_path}, {val_path}, {log_path}")
