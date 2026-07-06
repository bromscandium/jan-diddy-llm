"""Stream a Telegram export (`result.json`) and produce cleaned messages.

Two streaming passes with ijson (the file is ~170 MB — never json.load it):
  pass 1: collect topic roots (topic_created service messages) + the reply graph
          (id -> reply_to). Only ints, so memory stays tiny.
  pass 2: clean each message, resolve its topic by walking the reply chain up to a
          topic root, write to clean/<name>.jsonl and a human-readable .log.

There is no explicit thread/topic field in the export, so topic membership is
reconstructed from the reply chain.
"""

from pathlib import Path

import ijson
import orjson
from tqdm import tqdm

from parsing.clean import clean_message
from shared.logger import logger


def _scan_graph(result_json: Path) -> tuple[dict[int, str], dict[int, int]]:
    roots: dict[int, str] = {}
    reply_map: dict[int, int] = {}
    with open(result_json, "rb") as f:
        for msg in ijson.items(f, "messages.item"):
            mid = msg.get("id")
            if mid is None:
                continue
            mid = int(mid)
            rt = msg.get("reply_to_message_id")
            if rt is not None:
                reply_map[mid] = int(rt)
            if msg.get("type") == "service" and msg.get("action") == "topic_created":
                roots[mid] = str(msg.get("title") or f"topic_{mid}")
    return roots, reply_map


def _build_resolver(roots: dict[int, str], reply_map: dict[int, int]):
    memo: dict[int, str] = {}

    def resolve(mid: int) -> str:
        path: list[int] = []
        cur: int | None = mid
        result = "General"
        while cur is not None:
            if cur in memo:
                result = memo[cur]
                break
            if cur in roots:
                result = roots[cur]
                break
            if cur in path:  # cycle guard
                break
            path.append(cur)
            cur = reply_map.get(cur)
        for node in path:
            memo[node] = result
        return result

    return resolve


def parse_export(export_dir: Path, out_jsonl: Path, out_log: Path) -> tuple[int, int]:
    result_json = export_dir / "result.json"
    if not result_json.exists():
        logger.warning(f"{result_json} not found, skipping")
        return 0, 0

    logger.info(f"[{export_dir.name}] pass 1/2: scanning topics + reply graph")
    roots, reply_map = _scan_graph(result_json)
    resolve = _build_resolver(roots, reply_map)
    logger.info(f"[{export_dir.name}] {len(roots)} topics, {len(reply_map)} replies")

    kept = total = 0
    logger.info(f"[{export_dir.name}] pass 2/2: cleaning -> {out_jsonl.name}")
    with (
        open(result_json, "rb") as f,
        open(out_jsonl, "wb") as jf,
        open(out_log, "w", encoding="utf-8") as lf,
    ):
        for msg in tqdm(ijson.items(f, "messages.item"), unit=" msg"):
            total += 1
            mid = msg.get("id")
            topic = resolve(int(mid)) if mid is not None else "General"
            rec = clean_message(msg, topic)
            if rec is None:
                continue
            jf.write(orjson.dumps(rec))
            jf.write(b"\n")
            lf.write(f"{rec['from']}: {rec['text']}\n")
            kept += 1

    logger.info(f"[{export_dir.name}] kept {kept}/{total} messages ({kept / max(total, 1):.0%})")
    return kept, total
