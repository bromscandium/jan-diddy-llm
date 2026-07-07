from engine.schemas import ChatMessage, ReplyTarget
from shared.persona import SYSTEM_PROMPT


def _transcript(messages: list[ChatMessage]) -> str:
    return "\n".join(f"{m.username}: {m.text}" for m in messages)


def build_prompt(
    messages: list[ChatMessage],
    mode: str = "spontaneous",
    target: ReplyTarget | None = None,
    examples: list[tuple[str, str]] | None = None,
) -> str:
    parts = [SYSTEM_PROMPT]
    if examples:
        shots = "\n\n".join(f"{ctx}\n-> {reply}" for ctx, reply in examples)
        parts.append("Приклади вдалих реплік у цьому чаті:\n" + shots)
    parts.append("Розмова в чаті:\n" + _transcript(messages))
    if mode == "addressed" and target:
        parts.append(
            f"{target.username} звертається саме до тебе: «{target.text}». Кинь коротку відповідь йому, у тему."
        )
    else:
        parts.append("Кинь свою коротку репліку по темі останнього повідомлення.")
    return "\n\n".join(parts)
