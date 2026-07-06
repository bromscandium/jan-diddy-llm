from engine.schemas import ChatMessage
from shared.persona import SYSTEM_PROMPT


def build_prompt(messages: list[ChatMessage], examples: list[tuple[str, str]] | None = None) -> str:
    parts = [SYSTEM_PROMPT]
    if examples:
        shots = "\n\n".join(f"{ctx}\n-> {reply}" for ctx, reply in examples)
        parts.append("Приклади вдалих реплік у цьому чаті:\n" + shots)
    transcript = "\n".join(f"{m.username}: {m.text}" for m in messages)
    parts.append("Останні повідомлення чату. Дай ОДНУ коротку репліку у відповідь:\n" + transcript)
    return "\n\n".join(parts)
