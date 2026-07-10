import re

_PREFIX = re.compile(r"^\[user[^\]]*\]\s*[^:\n]{0,40}:\s*")


def speaker_label(from_id: str | None, display: str) -> str:
    return f"[{from_id or 'user0'}] {display}"


def relative_time(delta_seconds: int) -> str:
    if delta_seconds < 60:
        return "щойно"
    minutes = delta_seconds // 60
    if minutes < 60:
        return f"{minutes} хв тому"
    hours = minutes // 60
    if hours < 24:
        return f"{hours} год тому"
    return f"{hours // 24} дн тому"


def gap_marker(delta_seconds: int) -> str:
    return f"— пауза {max(0, delta_seconds // 60)} хв —"


def render_line(from_id: str | None, display: str, ts: int | None, anchor_ts: int | None, text: str) -> str:
    label = speaker_label(from_id, display)
    if ts and anchor_ts:
        return f"{label} · {relative_time(max(0, anchor_ts - ts))}: {text}"
    return f"{label}: {text}"


def target_line(from_id: str | None, display: str, text: str, mood: str | None = None) -> str:
    tag = f"[{from_id or 'user0'}{f' mood:{mood}' if mood else ''}]"
    return f"{tag} {display}: {text}"


def strip_speaker_prefix(text: str) -> str:
    return _PREFIX.sub("", text, count=1).strip()
