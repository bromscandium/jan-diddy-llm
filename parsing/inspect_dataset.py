import json
import random
import re
import sys
from collections import Counter

from shared.configs import dataset as settings
from shared.logger import logger

_HEAD = re.compile(r"^\[(user\d+)(?:\s+mood:\w+)?\]\s+([^:·↩]+)")


def _stats(lines: list[str]) -> None:
    random.seed(0)
    idx = random.sample(range(len(lines)), min(40000, len(lines)))
    n = 0
    tgt_len: list[int] = []
    authors: Counter = Counter()
    temporal = digit = 0
    for i in idx:
        msgs = json.loads(lines[i])["messages"]
        usr, tgt = msgs[1]["content"], msgs[-1]["content"]
        n += 1
        m = _HEAD.match(tgt.strip())
        if m:
            authors[m.group(2).strip()] += 1
            body = tgt.split(":", 1)[1].strip() if ":" in tgt else ""
            tgt_len.append(len(body))
            if body[:1].isdigit():
                digit += 1
        if usr.startswith("Зараз "):
            temporal += 1
    tgt_len.sort()

    def p(q: float) -> int:
        return tgt_len[int(len(tgt_len) * q)] if tgt_len else 0

    mx = tgt_len[-1] if tgt_len else 0
    logger.info(f"\n{'=' * 60}\nSTATS (sample n={n} of {len(lines)})")
    logger.info(f"target chars: p50={p(.5)} p90={p(.9)} p99={p(.99)} max={mx}")
    logger.info(f"temporal: {100 * temporal / n:.1f}%  digit-start: {100 * digit / n:.1f}%")
    logger.info("top authors: " + ", ".join(f"{a} {100 * c / n:.0f}%" for a, c in authors.most_common(6)))


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    path = settings.finetune_dir / "train.jsonl"
    lines = path.read_text().splitlines()
    for raw in random.sample(lines, min(n, len(lines))):
        msgs = json.loads(raw)["messages"]
        logger.info(f"\n{'─' * 60}")
        logger.info(msgs[1]["content"])
        logger.info(f"  ➜  {msgs[-1]['content']}")
    _stats(lines)


if __name__ == "__main__":
    main()
