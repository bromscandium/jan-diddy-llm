import json
import sys
from pathlib import Path

from parsing.labeling.grade import _BOLD, _CYAN, _DIM, _RST, _select
from shared.configs import serving as settings

CAPTURE = Path(settings.RERANK_CAPTURE_FILE)
OUT = Path("datasets/labeled/grades.jsonl")


def _load_capture() -> list[dict]:
    if not CAPTURE.exists():
        return []
    out = []
    with CAPTURE.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("candidates"):
                out.append(r)
    return out


def _done_keys() -> set[str]:
    if not OUT.exists():
        return set()
    done = set()
    with OUT.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("source") == "capture":
                done.add(r["key"].split("#", 1)[0])
    return done


def _label_one(query: str, cands: list[str], picked: str) -> set[int] | str | None:
    sys.stdout.write(f"{_DIM}query:{_RST} {_BOLD}{query}{_RST}\n")
    for i, c in enumerate(cands):
        tag = f" {_DIM}(picked){_RST}" if c == picked else ""
        sys.stdout.write(f"  {i + 1}. {c}{tag}\n")
    good: set[int] = set()
    for i, c in enumerate(cands):
        while True:
            res = _select(f"[{i + 1}] good / bad?", ["good", "bad"])
            if res == "__cancel__":
                continue
            break
        if res in ("__quit__", None):
            return res
        if res == "good":
            good.add(i)
    return good


def _run(items: list[dict]) -> None:
    done = _done_keys()
    todo = [it for it in items if it["key"] not in done]
    sys.stdout.write(f"{_BOLD}{len(done)} labeled · {len(todo)} to go{_RST}\n")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for n, it in enumerate(todo, 1):
        cands = it["candidates"]
        query = it.get("query", "")
        picked = it.get("picked", "")
        sys.stdout.write(f"\n{_DIM}{'─' * 60}\n[{n}/{len(todo)}] {it['key']}{_RST}\n")
        res = _label_one(query, cands, picked)
        if res == "__quit__":
            break
        if res is None:
            continue
        with OUT.open("a") as f:
            for i, c in enumerate(cands):
                record = {
                    "key": f"{it['key']}#{i}",
                    "source": "capture",
                    "context": query,
                    "reply": c,
                    "verdict": "good" if i in res else "bad",
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        sys.stdout.write(f"{_CYAN}✓ {len(res)} good / {len(cands) - len(res)} bad{_RST}\n")


def main() -> None:
    items = _load_capture()
    if not items:
        sys.stdout.write(f"nothing to label (empty {CAPTURE})\n")
        return
    _run(items)


if __name__ == "__main__":
    main()
