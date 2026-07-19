import json
import re

from eval._engine import call, path
from shared.configs import evals, persona
from shared.logger import logger

_NOW = 1700000000
_BUCKET_TS = {"щойно": 30, "недавно": 1800, "давно": 43200, "дуже давно": 172800}
_SKIP = ("Зараз", "Розмова", "—")
_LINE = re.compile(
    r"^\[(user\d+)\](?:\s+mood:\w+)?\s+(?P<name>.+?)(?:\s+↩\S+)?"
    r"(?:\s+·\s+(?P<bucket>щойно|недавно|давно|дуже давно))?:\s?(?P<text>.*)$"
)


def _parse_tagged(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if not m:
            continue
        uid = int(m.group(1)[4:])
        ts = _NOW - _BUCKET_TS.get(m.group("bucket") or "щойно", 30)
        body = m.group("text").strip()
        if body:
            out.append({"username": m.group("name").strip(), "text": body, "user_id": uid, "ts": ts})
    return out


def _parse_flat(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(_SKIP) or ": " not in line:
            continue
        name, body = line.split(": ", 1)
        if body.strip():
            out.append({"username": name.strip(), "text": body.strip(), "ts": _NOW})
    return out


def _parse_context(text: str) -> list[dict]:
    return _parse_tagged(text) if persona.PERSONA_FORMAT == "tagged" else _parse_flat(text)


def main() -> None:
    lines = open(path("datasets", "finetune", "val.jsonl")).read().splitlines()
    stride = max(1, len(lines) // evals.EVAL_N)
    picked = lines[::stride][: evals.EVAL_N]
    out_path = path("eval", "data", "review.jsonl")
    out = open(out_path, "w")
    for i, raw in enumerate(picked):
        row = json.loads(raw)
        msgs = row["messages"]
        context = msgs[1]["content"]
        original = msgs[2]["content"] if len(msgs) > 2 else ""
        parsed = _parse_context(context)
        generated = call(parsed) if parsed else ""
        out.write(
            json.dumps(
                {"context": context, "original": original, "generated": generated, "rating": None},
                ensure_ascii=False,
            )
            + "\n"
        )
        logger.info(f"--- {i + 1}/{len(picked)} ---")
        logger.info(f"context:  {context.replace(chr(10), ' | ')[-160:]}")
        logger.info(f"original: {original.replace(chr(10), ' ')}")
        logger.info(f"model:    {generated.replace(chr(10), ' ')}")
    out.close()
    logger.info(f"saved -> {out_path}. Rate with: python -m eval.rate")


if __name__ == "__main__":
    main()
