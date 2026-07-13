import re

from parsing.ingest.text import flatten_text, has_link_entity
from shared.configs import dataset as settings

_URL_RE = re.compile(r"https?://", re.IGNORECASE)

_MEDIA_TYPES = {
    "animation": "[гіф]",
    "voice_message": "[голосове]",
    "video_file": "[відео]",
    "video_message": "[відео]",
    "audio_file": "[аудіо]",
    "photo": "[фото]",
}


def _media_placeholder(msg: dict) -> str | None:
    emoji = msg.get("sticker_emoji")
    if emoji is not None:
        return f"[стікер {emoji}]" if emoji else "[стікер]"
    mt = msg.get("media_type")
    if mt in _MEDIA_TYPES:
        return _MEDIA_TYPES[mt]
    if "photo" in msg:
        return "[фото]"
    return None


def clean_message(msg: dict, topic: str) -> dict | None:
    if msg.get("type") != "message":
        return None
    if msg.get("via_bot"):
        return None
    if msg.get("from_id") == settings.BOT_EXCLUDE_ID:
        return None

    sender = msg.get("from")
    if not sender:
        return None

    placeholder = _media_placeholder(msg)
    raw_text = msg.get("text", "")
    caption = flatten_text(raw_text).strip()

    if placeholder is not None:
        if caption and not has_link_entity(raw_text) and not _URL_RE.search(caption) and not caption.startswith("/"):
            text = f"{placeholder} {caption}"
        else:
            text = placeholder
        is_media = True
    else:
        if has_link_entity(raw_text):
            return None
        text = caption
        if not text:
            return None
        if _URL_RE.search(text):
            return None
        if text.startswith("/"):
            return None
        if len(text) < settings.MIN_MESSAGE_LEN:
            return None
        is_media = False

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
        "is_media": is_media,
    }
