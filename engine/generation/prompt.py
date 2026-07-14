import re

from engine.schemas import ChatMessage, ReplyTarget
from shared.configs import persona as settings
from shared.lexicon import detect_mode
from shared.prompts import (
    ADDRESSED,
    CHAT_HEADER,
    DOSSIER_LINE,
    EXAMPLES_HEADER,
    REWRITE_INSTRUCTION,
    SPONTANEOUS,
    SYSTEM_PROMPT,
)
from shared.rendering import gap_marker, render_line, temporal_note

_CONTROL = re.compile(r"<\s*/?\s*(start_of_turn|end_of_turn|bos|eos|pad|unk)\s*>", re.IGNORECASE)


def _sanitize(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", _CONTROL.sub("", text)).strip()


def build_rewrite_prompt(seed: str) -> str:
    return f"{SYSTEM_PROMPT}\n\n" + REWRITE_INSTRUCTION.format(seed=_sanitize(seed))


def _speaker(m: ChatMessage) -> tuple[str | None, str]:
    if settings.PERSONA_ACCOUNT_ID and m.user_id == settings.PERSONA_ACCOUNT_ID:
        return settings.PERSONA_SPEAKER_ID, settings.PERSONA_DISPLAY
    return (f"user{m.user_id}" if m.user_id else None), m.username


def _transcript(messages: list[ChatMessage]) -> str:
    if settings.PERSONA_FORMAT != "tagged":
        return "\n".join(f"{m.username}: {_sanitize(m.text)}" for m in messages)
    anchor = max((m.ts for m in messages if m.ts), default=None)
    by_id = {m.message_id: _speaker(m)[1] for m in messages if m.message_id}
    lines: list[str] = []
    prev: int | None = None
    for m in messages:
        if prev and m.ts and m.ts - prev >= settings.GAP_THRESHOLD_MIN * 60:
            lines.append(gap_marker(m.ts - prev))
        fid, name = _speaker(m)
        parent = by_id.get(m.reply_to) if settings.REPLY_MARKERS else None
        lines.append(render_line(fid, name, m.ts, anchor, _sanitize(m.text), parent))
        if m.ts:
            prev = m.ts
    return "\n".join(lines)


def _addressed_instruction(mode: str, target: ReplyTarget) -> str:
    tmpl = ADDRESSED.get(mode, ADDRESSED["default"])
    return tmpl.format(who=target.username, quote=f"«{_sanitize(target.text)}»")


def _spontaneous_instruction(mode: str) -> str:
    return SPONTANEOUS.get(mode, SPONTANEOUS["default"])


def build_prompt(
    messages: list[ChatMessage],
    mode: str = "spontaneous",
    target: ReplyTarget | None = None,
    examples: list[tuple[str, str]] | None = None,
    dossiers: list[tuple[str, str]] | None = None,
) -> str:
    parts = [SYSTEM_PROMPT]
    if examples:
        shots = "\n\n".join(f"{ctx}\n-> {reply}" for ctx, reply in examples)
        parts.append(f"{EXAMPLES_HEADER}\n{shots}")
    for who, notes in dossiers or []:
        parts.append(DOSSIER_LINE.format(who=who, notes=notes))
    if settings.TEMPORAL_NOTE and settings.PERSONA_FORMAT == "tagged":
        note = temporal_note(max((m.ts for m in messages if m.ts), default=None), settings.TEMPORAL_TZ)
        if note:
            parts.append(note)
    parts.append(f"{CHAT_HEADER}\n{_transcript(messages)}")
    if mode == "addressed" and target:
        parts.append(_addressed_instruction(detect_mode(target.text), target))
    else:
        last = messages[-1].text if messages else ""
        parts.append(_spontaneous_instruction(detect_mode(last)))
    return "\n\n".join(parts)
