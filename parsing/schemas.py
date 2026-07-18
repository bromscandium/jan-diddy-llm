from typing import TypedDict

RawMsg = TypedDict(
    "RawMsg",
    {
        "id": int,
        "type": str,
        "action": str,
        "title": str,
        "from": str,
        "from_id": str,
        "date_unixtime": str,
        "reply_to_message_id": int,
        "text": object,
        "media_type": str,
        "sticker_emoji": str,
        "photo": object,
        "via_bot": object,
        "user_id": int,
    },
    total=False,
)

CleanMessage = TypedDict(
    "CleanMessage",
    {
        "id": int | None,
        "topic": str,
        "from": str,
        "from_id": str | None,
        "ts": int,
        "reply_to": int | None,
        "text": str,
        "is_media": bool,
    },
)
