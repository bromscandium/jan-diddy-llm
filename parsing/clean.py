import re

from parsing.text import flatten_text, has_link_entity
from shared.config import settings

_URL_RE = re.compile(r"https?://", re.IGNORECASE)


def clean_message(msg: dict, topic: str) -> dict | None:
    if msg.get("type") != "message":
        return None
    if msg.get("via_bot"):
        return None

    sender = msg.get("from")
    if not sender:
        return None

    raw_text = msg.get("text", "")
    if has_link_entity(raw_text):
        return None

    text = flatten_text(raw_text).strip()
    if not text:
        return None
    if _URL_RE.search(text):
        return None
    if text.startswith("/"):
        return None
    if len(text) < settings.MIN_MESSAGE_LEN:
        return None

    mid = msg.get("id")
    reply_to = msg.get("reply_to_message_id")
    try:
        ts = int(msg.get("date_unixtime", 0))
    except (TypeError, ValueError):
        ts = 0

    return {
        "id": int(mid) if mid is not None else None,
        "topic": topic,
        "from": str(sender),
        "from_id": msg.get("from_id"),
        "ts": ts,
        "reply_to": int(reply_to) if reply_to is not None else None,
        "text": text,
    }
