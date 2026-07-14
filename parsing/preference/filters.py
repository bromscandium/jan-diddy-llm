from shared.configs import parsing

_BURST = "‖"


def clean_reply(text: str) -> str:
    return " ".join(text.replace(_BURST, " ").split()).strip()


def is_usable(reply: str) -> bool:
    return len(reply) >= parsing.PREF_MIN_REPLY_LEN
