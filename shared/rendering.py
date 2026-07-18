import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

_PREFIX = re.compile(r"^\[user[^\]]*\]\s*[^:\n]{0,40}:\s*")

with open(Path(__file__).parent / "data" / "temporal.json", encoding="utf-8") as _f:
    _T = json.load(_f)

_DOW = _T["dow"]
_MONTHS = _T["months"]


def speaker_label(from_id: str | None, display: str) -> str:
    return f"[{from_id or 'user0'}] {display}"


def relative_time(delta_seconds: int) -> str:
    return next(
        (label for t, label in _T["relative_time"]["thresholds"] if delta_seconds < t),
        _T["relative_time"]["default"],
    )


def gap_marker(delta_seconds: int) -> str:
    return _T["gap_marker"]


def render_line(
    from_id: str | None,
    display: str,
    ts: int | None,
    anchor_ts: int | None,
    text: str,
    reply_to: str | None = None,
) -> str:
    label = speaker_label(from_id, display)
    if reply_to:
        label = f"{label} ↩{reply_to}"
    if ts and anchor_ts:
        return f"{label} · {relative_time(max(0, anchor_ts - ts))}: {text}"
    return f"{label}: {text}"


def target_line(from_id: str | None, display: str, text: str, mood: str | None = None) -> str:
    tag = f"[{from_id or 'user0'}{f' mood:{mood}' if mood else ''}]"
    return f"{tag} {display}: {text}"


def strip_speaker_prefix(text: str) -> str:
    return _PREFIX.sub("", text, count=1).strip()


def time_of_day(ts: int, tz: str = "Europe/Bratislava") -> str:
    h = datetime.fromtimestamp(ts, ZoneInfo(tz)).hour
    return next((label for t, label in _T["time_of_day"]["thresholds"] if h < t), _T["time_of_day"]["default"])


def day_of_week(ts: int, tz: str = "Europe/Bratislava") -> str:
    return _DOW[datetime.fromtimestamp(ts, ZoneInfo(tz)).weekday()]


def month_name(ts: int, tz: str = "Europe/Bratislava") -> str:
    return _MONTHS[datetime.fromtimestamp(ts, ZoneInfo(tz)).month - 1]


def temporal_note(ts: int | None, tz: str = "Europe/Bratislava") -> str:
    if not ts:
        return ""
    return f"Зараз {time_of_day(ts, tz)}, {day_of_week(ts, tz)}, {month_name(ts, tz)}."
