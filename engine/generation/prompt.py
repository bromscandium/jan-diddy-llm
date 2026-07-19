import re

from engine.schemas import ChatMessage, ReplyTarget
from shared.configs import persona as settings
from shared.lexicon import detect_mode
from shared.prompts import (
    ADDRESSED,
    CHAT_HEADER,
    DOSSIER_LINE,
    EXAMPLES_HEADER,
    GREETING,
    MEMORY_HEADER,
    MEMORY_LINE,
    OPT_OUT_HINT,
    REPLY_CONTEXT,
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


def build_greeting_prompt() -> str:
    return f"{SYSTEM_PROMPT}\n\n{GREETING}"


def _is_owner(user_id: int | None) -> bool:
    return bool(settings.PERSONA_OWNER_ID and settings.PERSONA_OWNER_LABEL and user_id == settings.PERSONA_OWNER_ID)


def _speaker(m: ChatMessage) -> tuple[str | None, str]:
    if settings.PERSONA_ACCOUNT_ID and m.user_id == settings.PERSONA_ACCOUNT_ID:
        return settings.PERSONA_SPEAKER_ID, settings.PERSONA_DISPLAY
    if _is_owner(m.user_id):
        return settings.PERSONA_OWNER_SPEAKER_ID, settings.PERSONA_OWNER_LABEL
    return (f"user{m.user_id}" if m.user_id else None), m.username


def render_flat(messages: list[ChatMessage]) -> str:
    return "\n".join(f"{_speaker(m)[1]}: {_sanitize(m.text)}" for m in messages)


def _transcript(messages: list[ChatMessage]) -> str:
    if settings.PERSONA_FORMAT != "tagged":
        return render_flat(messages)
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


def _target_message(messages: list[ChatMessage], target: ReplyTarget) -> ChatMessage | None:
    want = _sanitize(target.text)
    for m in reversed(messages):
        if _sanitize(m.text) == want and (target.user_id is None or m.user_id == target.user_id):
            return m
    return messages[-1] if messages else None


def _parent_text(messages: list[ChatMessage], target: ReplyTarget) -> str | None:
    tgt = _target_message(messages, target)
    if not tgt or not tgt.reply_to:
        return None
    by_id = {m.message_id: m for m in messages if m.message_id}
    parent = by_id.get(tgt.reply_to)
    return _sanitize(parent.text) if parent and parent.text else None


def _thread_focus(messages: list[ChatMessage], target: ReplyTarget | None) -> list[ChatMessage]:
    if not settings.CONTEXT_THREAD_FOCUS or not target:
        return messages
    tgt = _target_message(messages, target)
    if not tgt:
        return messages
    by_id = {m.message_id: m for m in messages if m.message_id}
    chain: set[int] = set()
    cur: ChatMessage | None = tgt
    while cur and cur.message_id:
        chain.add(cur.message_id)
        cur = by_id.get(cur.reply_to) if cur.reply_to else None
    tail = {id(m) for m in messages[-settings.CONTEXT_TAIL:]}
    focused = [m for m in messages if (m.message_id in chain) or (id(m) in tail)]
    return focused or messages


def _who(target: ReplyTarget) -> str:
    return settings.PERSONA_OWNER_LABEL if _is_owner(target.user_id) else target.username


def _addressed_instruction(mode: str, target: ReplyTarget, parent: str | None = None) -> str:
    tmpl = ADDRESSED.get(mode, ADDRESSED["default"])
    instr = tmpl.format(who=_who(target), quote=f"«{_sanitize(target.text)}»")
    if settings.REPLY_PARENT_HINT and parent:
        return REPLY_CONTEXT.format(parent=parent) + instr
    return instr


def _spontaneous_instruction(mode: str) -> str:
    return SPONTANEOUS.get(mode, SPONTANEOUS["default"])


def build_prompt(
    messages: list[ChatMessage],
    mode: str = "spontaneous",
    target: ReplyTarget | None = None,
    examples: list[tuple[str, str]] | None = None,
    dossiers: list[tuple[str, str]] | None = None,
    memory: list[tuple[str, str]] | None = None,
) -> str:
    parts = [SYSTEM_PROMPT]
    if examples:
        shots = "\n\n".join(f"{ctx}\n-> {reply}" for ctx, reply in examples)
        parts.append(f"{EXAMPLES_HEADER}\n{shots}")
    for who, notes in dossiers or []:
        parts.append(DOSSIER_LINE.format(who=who, notes=notes))
    if memory:
        recap = "\n".join(MEMORY_LINE.format(day=day, summary=summary) for day, summary in memory)
        parts.append(f"{MEMORY_HEADER}\n{recap}")
    if settings.TEMPORAL_NOTE:
        note = temporal_note(max((m.ts for m in messages if m.ts), default=None), settings.TEMPORAL_TZ)
        if note:
            parts.append(note)
    focused = _thread_focus(messages, target)
    parts.append(f"{CHAT_HEADER}\n{_transcript(focused)}")
    if mode == "addressed" and target:
        parent = _parent_text(messages, target)
        instruction = _addressed_instruction(detect_mode(target.text), target, parent)
    else:
        last = messages[-1].text if messages else ""
        instruction = _spontaneous_instruction(detect_mode(last))
    if settings.REPLY_OPT_OUT:
        instruction += OPT_OUT_HINT
    parts.append(instruction)
    return "\n\n".join(parts)
