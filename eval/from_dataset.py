import json
import os
import re
import urllib.error
import urllib.request

from shared.configs import evals, serving
from shared.logger import logger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = evals.ENGINE_URL + "/v1/generate-reply"

_NOW = 1700000000
_BUCKET_TS = {"щойно": 30, "недавно": 1800, "давно": 43200, "дуже давно": 172800}
_LINE = re.compile(
    r"^\[(user\d+)\](?:\s+mood:\w+)?\s+(?P<name>.+?)(?:\s+↩\S+)?"
    r"(?:\s+·\s+(?P<bucket>щойно|недавно|давно|дуже давно))?:\s?(?P<text>.*)$"
)


def _parse_context(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if not m:
            continue
        uid = int(m.group(1)[4:])
        ts = _NOW - _BUCKET_TS.get(m.group("bucket") or "щойно", 30)
        text = m.group("text").strip()
        if text:
            out.append({"username": m.group("name").strip(), "text": text, "user_id": uid, "ts": ts})
    return out


def _call(messages: list[dict]) -> str:
    payload = {"messages": messages, "mode": "spontaneous", "target": None}
    headers = {"content-type": "application/json"}
    if serving.ENGINE_SECRET:
        headers["X-Engine-Secret"] = serving.ENGINE_SECRET
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=serving.REQUEST_TIMEOUT) as resp:
            return json.loads(resp.read()).get("reply", "")
    except urllib.error.HTTPError as e:
        return f"<HTTP {e.code}>"
    except Exception as e:
        return f"<error {e!r}>"


def main() -> None:
    lines = open(os.path.join(ROOT, "datasets", "finetune", "val.jsonl")).read().splitlines()
    stride = max(1, len(lines) // evals.EVAL_N)
    picked = lines[::stride][: evals.EVAL_N]
    out_path = os.path.join(ROOT, "eval", "review.jsonl")
    out = open(out_path, "w")
    for i, raw in enumerate(picked):
        row = json.loads(raw)
        msgs = row["messages"]
        context = msgs[1]["content"]
        original = msgs[2]["content"] if len(msgs) > 2 else ""
        parsed = _parse_context(context)
        generated = _call(parsed) if parsed else ""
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
