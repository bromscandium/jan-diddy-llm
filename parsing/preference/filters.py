from shared.configs import parsing
from shared.prompts import CHAT_HEADER, SYSTEM_PROMPT

_BURST = "‖"


def clean_reply(text: str) -> str:
    return " ".join(text.replace(_BURST, " ").split()).strip()


def is_usable(reply: str) -> bool:
    return len(reply) >= parsing.PREF_MIN_REPLY_LEN


def pref_prompt(context: str, fold_system: bool = False) -> list[dict]:
    if fold_system:
        return [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{CHAT_HEADER}\n{context}"}]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{CHAT_HEADER}\n{context}"},
    ]
