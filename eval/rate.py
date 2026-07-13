import json
import os

from shared.logger import logger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "eval", "review.jsonl")


def _flush(rows: list[dict]) -> None:
    with open(PATH, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    if not os.path.exists(PATH):
        logger.error(f"no {PATH} — run python -m eval.from_dataset first")
        return
    rows = [json.loads(line) for line in open(PATH) if line.strip()]
    todo = [r for r in rows if not isinstance(r.get("rating"), int)]
    logger.info(f"{len(rows) - len(todo)} rated · {len(todo)} left")
    for n, r in enumerate(todo, 1):
        logger.info(f"--- {n}/{len(todo)} ---")
        logger.info(f"context:  {r['context'].replace(chr(10), ' | ')[-200:]}")
        logger.info(f"original: {r.get('original', '')}")
        logger.info(f"model:    {r.get('generated', '')}")
        raw = input("rating 1-5 (s=skip, q=quit)> ").strip().lower()
        if raw == "q":
            break
        if raw == "s":
            continue
        if raw in ("1", "2", "3", "4", "5"):
            r["rating"] = int(raw)
            _flush(rows)
        else:
            logger.warning("?")


if __name__ == "__main__":
    main()
