import re

from engine.config import settings
from engine.schemas import ChatMessage

_PLAYFUL = [
    "ахах", "хаха", "хах", "лол", "кек", "ор", "ржу", "угар", "смішн", "прикол", "жиза",
    "база", "огонь", "вогонь", "пушка", "кайф", "імба", "вайб", "сігма", "сигма", "скібіді",
    "ауф", "сюр", "мем", "хуйн", "піздєц", "пздц", "ебан", "єбан", "нахуй", "бля",
]
_PLAYFUL_EMOJI = "😂🤣💀🔥😭🫡💃🤡"
_SERIOUS = [
    "лаб", "код", "дедлайн", "іспит", "залік", "здач", "здати", "помилк", "error", "баг",
    "проєкт", "проект", "сесі", "дз", "завдання", "мудл", "moodle", "оцінк", "бал", "курс",
    "як зробити", "як здати", "чому не", "треба зробити", "питання", "розкажи", "поясни",
]
_QUESTION = re.compile(r"[?]|\b(що|як|чому|де|коли|скільки|хто|чи|шо)\b")


def _count(text: str, markers: list[str]) -> int:
    return sum(1 for m in markers if m in text)


def pick_temperature(messages: list[ChatMessage]) -> float:
    if not messages:
        return settings.TEMPERATURE
    joined = " ".join(m.text.lower() for m in messages)
    last = messages[-1].text.lower()

    playful = _count(joined, _PLAYFUL) + sum(joined.count(e) for e in _PLAYFUL_EMOJI)
    playful += _count(last, _PLAYFUL)
    serious = _count(joined, _SERIOUS)
    if _QUESTION.search(last):
        serious += 2

    temp = settings.TEMPERATURE + 0.06 * min(playful, 4) - 0.07 * min(serious, 4)
    return round(max(settings.TEMP_MIN, min(settings.TEMP_MAX, temp)), 2)
