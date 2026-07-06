"""Merge cleaned messages into fine-tune pairs (context -> response).

- Reads every datasets/clean/*.jsonl, dedups by message id (exports overlap).
- Groups by topic, chronological order.
- For each message (the "response"): context = the preceding CONTEXT_WINDOW
  messages in the same topic, plus the replied-to message if it falls outside
  that window. This keeps pairs within a single conversation thread.
- Writes datasets/finetune/train.jsonl (+ val.jsonl) as chat-format samples for
  unsloth, and a combined clean_log.txt for slang analysis.
"""

from collections import defaultdict
from pathlib import Path
from statistics import median

import orjson
from tqdm import tqdm

from shared.config import settings
from shared.logger import logger
from shared.persona import SYSTEM_PROMPT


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
                    records.setdefault(rec["id"], rec)  # dedup by id, keep first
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
                sample = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": "\n".join(_fmt(c) for c in context)},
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
    if ctx_sizes:
        logger.info(
            f"context size: avg {sum(ctx_sizes) / len(ctx_sizes):.1f}, "
            f"median {median(ctx_sizes)}, max {max(ctx_sizes)}"
        )
    logger.info(f"wrote {train_path}, {val_path}, {log_path}")
