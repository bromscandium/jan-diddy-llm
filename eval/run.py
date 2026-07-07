import json
import os
import urllib.request
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = os.environ.get("ENGINE_URL", "http://localhost:8000") + "/v1/generate-reply"


def _secret() -> str:
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        return ""
    for line in open(path):
        if line.startswith("ENGINE_SECRET="):
            return line.split("=", 1)[1].strip()
    return ""


def _call(case: dict) -> str:
    payload = {
        "messages": case["messages"],
        "chat_id": case.get("chat_id"),
        "mode": case.get("mode", "spontaneous"),
        "target": case.get("target"),
    }
    data = json.dumps(payload).encode()
    headers = {"content-type": "application/json"}
    secret = _secret()
    if secret:
        headers["X-Engine-Secret"] = secret
    req = urllib.request.Request(URL, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read()).get("reply", "")
    except urllib.error.HTTPError as e:
        return f"<HTTP {e.code}>"
    except Exception as e:
        return f"<error {e!r}>"


def _flags(reply: str) -> str:
    marks = []
    if "@" in reply:
        marks.append("HAS_@")
    lines = [ln for ln in reply.splitlines() if ln.strip()]
    if len(lines) > 2:
        marks.append(f"{len(lines)}_LINES")
    if not reply.strip():
        marks.append("EMPTY")
    return " ".join(marks) or "ok"


def main() -> None:
    cases = json.load(open(os.path.join(ROOT, "eval", "cases.json")))
    for case in cases:
        reply = _call(case)
        oneline = reply.replace("\n", " | ")
        print(f"[{_flags(reply):<12}] {case['name']:<20} -> {oneline}")


if __name__ == "__main__":
    main()
