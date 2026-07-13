import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import orjson
from tqdm import tqdm

from shared.configs import dataset as settings
from shared.configs import persona
from shared.lexicon import detect_mood
from shared.logger import logger
from shared.prompts import CHAT_HEADER, SYSTEM_PROMPT
from shared.rendering import gap_marker, render_line, target_line, temporal_note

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
    all_files = list(clean_dir.glob("*.jsonl"))
    if not all_files:
        return []
    latest: dict[str, tuple[int, Path]] = {}
    for fp in all_files:
        m = re.match(r"(.+)_v(\d+)\.jsonl$", fp.name)
        base, ver = (m.group(1), int(m.group(2))) if m else (fp.name, 0)
        if base not in latest or ver > latest[base][0]:
            latest[base] = (ver, fp)
    files = [fp for _v, fp in latest.values()]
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


def _build_context(m: dict, msgs: list[dict], i: int, by_id: dict[int, dict]) -> list[dict]:
    ambient = list(msgs[max(0, i - settings.CONTEXT_WINDOW):i])
    seen = {c["id"] for c in ambient}
    chain: list[dict] = []
    rid = m.get("reply_to")
    depth = 0
    while rid is not None and depth < settings.REPLY_CHAIN_DEPTH:
        rr = by_id.get(rid)
        if rr is None or rr["topic"] != m["topic"] or rr["ts"] > m["ts"]:
            break
        if rr["id"] not in seen:
            chain.append(rr)
            seen.add(rr["id"])
        rid = rr.get("reply_to")
        depth += 1
    merged = {c["id"]: c for c in ambient + chain}
    ordered = sorted(merged.values(), key=lambda c: (c["ts"], c["id"]))
    if len(ordered) > settings.CONTEXT_BUDGET_MESSAGES:
        ordered = ordered[-settings.CONTEXT_BUDGET_MESSAGES:]
    return ordered


def _render_context(context: list[dict], anchor_ts: int) -> str:
    by_id = {c["id"]: c["from"] for c in context if c.get("id") is not None}
    lines: list[str] = []
    prev_ts: int | None = None
    for c in context:
        ts = c["ts"]
        if prev_ts and ts and ts - prev_ts >= persona.GAP_THRESHOLD_MIN * 60:
            lines.append(gap_marker(ts - prev_ts))
        parent = by_id.get(c.get("reply_to"))
        lines.append(render_line(c.get("from_id"), c["from"], ts, anchor_ts, c["text"], parent))
        if ts:
            prev_ts = ts
    return "\n".join(lines)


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

    small = [t for t, ms in topics.items() if len(ms) < settings.TOPIC_MIN_MESSAGES]
    for t in small:
        del topics[t]
    if small:
        logger.info(f"dropped {len(small)} tiny topics (< {settings.TOPIC_MIN_MESSAGES} msgs): {small}")

    modulo = max(2, round(1 / settings.VAL_RATIO)) if settings.VAL_RATIO > 0 else 0
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    log_path = out_dir / "clean_log.txt"

    n_train = n_val = 0
    n_dropped = n_dup = n_media = n_nonreply = 0
    seen: set[int] = set()
    ctx_sizes: list[int] = []

    with (
        open(train_path, "wb") as tf,
        open(val_path, "wb") as vf,
        open(log_path, "w", encoding="utf-8") as lf,
    ):
        for r in records:
            lf.write(f"{r['from']}: {r['text']}\n")

        bot_id = settings.BOT_EXCLUDE_ID
        persona_id = persona.PERSONA_SPEAKER_ID
        for _topic, msgs in tqdm(topics.items(), desc="topics", unit=" topic"):
            n = len(msgs)
            i = 0
            while i < n:
                m = msgs[i]
                if m.get("is_media"):
                    n_media += 1
                    i += 1
                    continue
                if m.get("from_id") == bot_id:
                    i += 1
                    continue
                if not _keep_target(m["text"]):
                    n_dropped += 1
                    i += 1
                    continue
                prev = msgs[i - 1] if i > 0 else None
                is_reply = m.get("reply_to") is not None
                quick = (
                    prev is not None
                    and prev.get("ts")
                    and m.get("ts")
                    and 0 <= m["ts"] - prev["ts"] <= settings.REPLY_MAX_GAP_SEC
                )
                if not (is_reply or quick):
                    n_nonreply += 1
                    i += 1
                    continue
                context = _build_context(m, msgs, i, by_id)
                if not context:
                    i += 1
                    continue
                anchor = max((c["ts"] for c in context if c["ts"]), default=m["ts"])
                ctx_text = _render_context(context, anchor)
                mood = detect_mood(" ".join(c["text"] for c in context)) if persona.MOOD_TOKENS else None
                target = target_line(m.get("from_id"), m["from"], m["text"], mood=mood)
                key = hash((ctx_text, target))
                if key in seen:
                    n_dup += 1
                    i += 1
                    continue
                seen.add(key)
                note = temporal_note(anchor, persona.TEMPORAL_TZ) if persona.TEMPORAL_NOTE else ""
                user_content = f"{note}\n\n{CHAT_HEADER}\n{ctx_text}" if note else f"{CHAT_HEADER}\n{ctx_text}"
                sample = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": target},
                    ]
                }
                line = orjson.dumps(sample) + b"\n"
                if modulo and (m["id"] % modulo == 0):
                    vf.write(line)
                    n_val += 1
                else:
                    copies = settings.PERSONA_OVERSAMPLE if m.get("from_id") == persona_id else 1
                    for _ in range(copies):
                        tf.write(line)
                    n_train += copies
                ctx_sizes.append(len(context))
                i += 1

    total = n_train + n_val
    logger.info(f"pairs: {total} (train {n_train}, val {n_val}) across {len(topics)} topics")
    logger.info(
        f"filtered: {n_dropped} short/long/symbol, {n_nonreply} non-reply "
        f"(gap>{settings.REPLY_MAX_GAP_SEC}s, no reply_to), {n_dup} dup, {n_media} media"
    )
    if ctx_sizes:
        logger.info(
            f"context size: avg {sum(ctx_sizes) / len(ctx_sizes):.1f}, "
            f"median {median(ctx_sizes)}, max {max(ctx_sizes)}"
        )
    logger.info(f"wrote {train_path}, {val_path}, {log_path}")


if __name__ == "__main__":
    build()
