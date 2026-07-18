import json
import os
import urllib.error
import urllib.request

from shared.configs import evals, serving

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = evals.ENGINE_URL + "/v1/text"


def path(*parts: str) -> str:
    return os.path.join(ROOT, *parts)


def call(
    messages: list[dict], chat_id: int | None = None, mode: str = "spontaneous", target: dict | None = None
) -> str:
    payload = {"messages": messages, "chat_id": chat_id, "mode": mode, "target": target}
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
