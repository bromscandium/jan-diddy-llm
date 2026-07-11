import json
import re
from pathlib import Path

_PATH = Path(__file__).with_name("identity.json")
_MENTION = re.compile(r"(?<!\w)@(\w+)")
_EMPTY = {"handle_to_id": {}, "id_to_display": {}}
_cache: dict | None = None


def _data() -> dict:
    global _cache
    if _cache is not None:
        return _cache
    try:
        _cache = json.loads(_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return _EMPTY
    return _cache


def resolve_handle(handle: str) -> int | None:
    return _data().get("handle_to_id", {}).get(handle.lstrip("@").lower())


def display_for(user_id: int) -> str | None:
    return _data().get("id_to_display", {}).get(str(user_id))


def mentioned_user_ids(text: str) -> list[int]:
    handle_to_id = _data().get("handle_to_id", {})
    out: list[int] = []
    for handle in _MENTION.findall(text or ""):
        uid = handle_to_id.get(handle.lower())
        if uid and uid not in out:
            out.append(uid)
    return out
