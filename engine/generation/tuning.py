from engine.schemas import ChatMessage
from shared.configs import serving as settings
from shared.lexicon import count, matches


def pick_temperature(messages: list[ChatMessage]) -> float:
    if not messages:
        return settings.TEMPERATURE
    joined = " ".join(m.text for m in messages)
    last = messages[-1].text
    playful = count(joined, "temperature", "playful") + count(last, "temperature", "playful")
    serious = count(joined, "temperature", "serious") + count(last, "temperature", "serious")
    if matches(last, "mode", "question"):
        serious += settings.TEMP_QUESTION_WEIGHT
    cap = settings.TEMP_SIGNAL_CAP
    temp = (
        settings.TEMPERATURE
        + settings.TEMP_PLAYFUL_STEP * min(playful, cap)
        - settings.TEMP_SERIOUS_STEP * min(serious, cap)
    )
    return round(max(settings.TEMP_MIN, min(settings.TEMP_MAX, temp)), 2)
