import re

from engine.schemas import ChatMessage, ReplyTarget
from shared.configs import persona as settings
from shared.lexicon import first_match
from shared.persona import SYSTEM_PROMPT
from shared.rendering import gap_marker, render_line, temporal_note

_CONTROL = re.compile(r"<\s*/?\s*(start_of_turn|end_of_turn|bos|eos|pad|unk)\s*>", re.IGNORECASE)


def _sanitize(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", _CONTROL.sub("", text)).strip()


def build_rewrite_prompt(seed: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Ось базовий текст: «{seed}»\n\n"
        "Перепиши його своїм голосом — коротко, живіше, з характером, але суть і зміст збережи. "
        "Дай лише переписаний текст, без лапок і пояснень."
    )


def _transcript(messages: list[ChatMessage]) -> str:
    if settings.PERSONA_FORMAT != "tagged":
        return "\n".join(f"{m.username}: {_sanitize(m.text)}" for m in messages)
    anchor = max((m.ts for m in messages if m.ts), default=None)
    lines: list[str] = []
    prev: int | None = None
    for m in messages:
        if prev and m.ts and m.ts - prev >= settings.GAP_THRESHOLD_MIN * 60:
            lines.append(gap_marker(m.ts - prev))
        fid = f"user{m.user_id}" if m.user_id else None
        lines.append(render_line(fid, m.username, m.ts, anchor, _sanitize(m.text)))
        if m.ts:
            prev = m.ts
    return "\n".join(lines)


def detect_mode(text: str) -> str:
    return first_match(text, "mode", "default")


def _addressed_instruction(mode: str, target: ReplyTarget) -> str:
    who = target.username
    quote = f"«{_sanitize(target.text)}»"
    if mode == "absurd":
        return f"{who} пише тобі щось сюрне/абсурдне: {quote}. Не сприймай буквально — підіграй у тому ж абсурдному дусі, коротко й смішно."
    if mode == "opinion":
        return f"{who} питає твою думку: {quote}. Кинь свою суб'єктивну думку в характері, коротко й без води."
    if mode == "question":
        return f"{who} питає тебе: {quote}. Відповідай конкретно і по суті питання, коротко."
    if mode == "banter":
        return f"{who} тебе підколює: {quote}. Відповідай зухвало й з гумором, відшийся в характері, коротко."
    if mode == "greet":
        return f"{who} вітається: {quote}. Привітайся у відповідь коротко і в своєму стилі."
    return f"{who} звертається саме до тебе: {quote}. Дай коротку змістовну відповідь по суті."


def _spontaneous_instruction(mode: str) -> str:
    if mode == "absurd":
        return "Розмова пішла в абсурд/сюр — підіграй у тому ж дусі, коротко й смішно, не сприймай буквально."
    return "Кинь свою коротку репліку по темі останнього повідомлення. Якщо там жарт чи абсурд — підіграй, а не сприймай буквально."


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
        parts.append("Приклади вдалих реплік у цьому чаті:\n" + shots)
    for who, notes in dossiers or []:
        parts.append(f"Про {who}: {notes}")
    if settings.TEMPORAL_NOTE and settings.PERSONA_FORMAT == "tagged":
        note = temporal_note(max((m.ts for m in messages if m.ts), default=None), settings.TEMPORAL_TZ)
        if note:
            parts.append(note)
    parts.append("Розмова в чаті:\n" + _transcript(messages))
    if settings.PERSONA_FORMAT != "tagged":
        if mode == "addressed" and target:
            parts.append(_addressed_instruction(detect_mode(target.text), target))
        else:
            last = messages[-1].text if messages else ""
            parts.append(_spontaneous_instruction(detect_mode(last)))
    elif mode == "addressed" and target:
        parts.append(f"{target.username} звертається саме до тебе — відповідай на це по суті.")
    return "\n\n".join(parts)
