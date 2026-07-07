import json
import os
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = os.environ.get("ENGINE_URL", "http://localhost:8000") + "/v1/generate-reply"
N = int(os.environ.get("EVAL_N", "20"))


def _secret() -> str:
    path = os.path.join(ROOT, ".env")
    if os.path.exists(path):
        for line in open(path):
            if line.startswith("ENGINE_SECRET="):
                return line.split("=", 1)[1].strip()
    return ""


def _parse_context(text: str) -> list[dict]:
    messages = []
    for line in text.splitlines():
        if ": " in line:
            name, msg = line.split(": ", 1)
            messages.append({"username": name.strip(), "text": msg.strip()})
        elif messages:
            messages[-1]["text"] += "\n" + line
    return messages


def _call(messages: list[dict]) -> str:
    payload = {"messages": messages, "mode": "spontaneous", "target": None}
    headers = {"content-type": "application/json"}
    secret = _secret()
    if secret:
        headers["X-Engine-Secret"] = secret
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read()).get("reply", "")
    except urllib.error.HTTPError as e:
        return f"<HTTP {e.code}>"
    except Exception as e:
        return f"<error {e!r}>"


def main() -> None:
    lines = open(os.path.join(ROOT, "datasets", "finetune", "val.jsonl")).read().splitlines()
    stride = max(1, len(lines) // N)
    picked = lines[::stride][:N]
    out_path = os.path.join(ROOT, "eval", "review.jsonl")
    out = open(out_path, "w")
    for i, raw in enumerate(picked):
        row = json.loads(raw)
        msgs = row["messages"]
        context = msgs[1]["content"]
        original = msgs[2]["content"] if len(msgs) > 2 else ""
        parsed = _parse_context(context)
        generated = _call(parsed) if parsed else ""
        out.write(json.dumps({"context": context, "original": original, "generated": generated, "rating": None}, ensure_ascii=False) + "\n")
        print(f"--- {i + 1}/{len(picked)} ---")
        print("КОНТЕКСТ:", context.replace("\n", " | ")[-160:])
        print("ОРИГІНАЛ :", original.replace("\n", " "))
        print("МОДЕЛЬ   :", generated.replace("\n", " "))
    out.close()
    print(f"\nзбережено -> {out_path} (постав rating 1-5 у кожному рядку)")


if __name__ == "__main__":
    main()
