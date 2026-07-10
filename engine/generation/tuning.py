from engine.schemas import ChatMessage
from shared.configs import serving as settings
from shared.lexicon import count, matches


def pick_temperature(messages: list[ChatMessage]) -> float:
    if not messages:
        return settings.TEMPERATURE
    joined = " ".join(m.text for m in messages)
    last = messages[-1].text
    playful = count(joined, "temperature", "playful") + count(last, "temperature", "playful")
    serious = count(joined, "temperature", "serious")
    if matches(last, "mode", "question"):
        serious += 2
    temp = settings.TEMPERATURE + 0.06 * min(playful, 4) - 0.07 * min(serious, 4)
    return round(max(settings.TEMP_MIN, min(settings.TEMP_MAX, temp)), 2)
