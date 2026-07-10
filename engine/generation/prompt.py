import re

from engine.schemas import ChatMessage, ReplyTarget
from shared.persona import SYSTEM_PROMPT

_ABSURD = [
    "скібіді", "сігма", "сигма", "ауф", "риз", "based", "гачі", "griddy",
    "пеноблок", "тойлет", "туалет", "фембой", "гриб", "рофл", "сюр", "абсурд",
    "квантов", "інопланет", "нло", "рептилоїд", "матриц", "симуляц", "капібар",
    "жаб", "крокодил", "чебурашк", "гном", "ельф", "дракон", "портал",
]
_OPINION = re.compile(
    r"(як тобі|шо скажеш|що скажеш|твоя думка|як ти вважаєш|як думаєш|оціни|"
    r"тобі норм|тобі захо|подобається|згоден|згодний|а ти шо|а ти що)"
)
_QUESTION = re.compile(r"[?]|\b(що|як|чому|де|коли|скільки|хто|чи|шо|навіщо|який|яка|яке)\b")
_BANTER = [
    "лох", "лошар", "дурак", "дура", "тупий", "тупая", "тупа", "ботан", "ботяр",
    "тостер", "чмо", "даун", "гандон", "мудак", "ідіот", "кретин", "підар", "підор",
    "уйобіще", "додік", "нюфаг", "клоун", "довбойоб", "дебіл", "лузер",
]
_GREET = [
    "привіт", "прив", "хай", "хаюшки", "здоров", "дратуй", "дароу", "дарова",
    "йоу", "йо", "ку ку", "qq", "добрий ранок", "добрий вечір", "добридень",
]


_CONTROL = re.compile(r"<\s*/?\s*(start_of_turn|end_of_turn|bos|eos|pad|unk)\s*>", re.IGNORECASE)


def _sanitize(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", _CONTROL.sub("", text)).strip()


def _transcript(messages: list[ChatMessage]) -> str:
    return "\n".join(f"{m.username}: {_sanitize(m.text)}" for m in messages)


def _has(text: str, markers: list[str]) -> bool:
    return any(m in text for m in markers)


def detect_mode(text: str) -> str:
    t = text.lower()
    if _has(t, _ABSURD):
        return "absurd"
    if _OPINION.search(t):
        return "opinion"
    if _QUESTION.search(t):
        return "question"
    if _has(t, _BANTER):
        return "banter"
    if _has(t, _GREET):
        return "greet"
    return "default"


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
) -> str:
    parts = [SYSTEM_PROMPT]
    if examples:
        shots = "\n\n".join(f"{ctx}\n-> {reply}" for ctx, reply in examples)
        parts.append("Приклади вдалих реплік у цьому чаті:\n" + shots)
    parts.append("Розмова в чаті:\n" + _transcript(messages))
    if mode == "addressed" and target:
        parts.append(_addressed_instruction(detect_mode(target.text), target))
    else:
        last = messages[-1].text if messages else ""
        parts.append(_spontaneous_instruction(detect_mode(last)))
    return "\n\n".join(parts)
