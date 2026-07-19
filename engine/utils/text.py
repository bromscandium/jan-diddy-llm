import re

_SPEAKER_LINE = re.compile(r"\n[^\n:]{1,32}:\s")
_MENTION = re.compile(r"@\w*")
_HAS_ALNUM = re.compile(r"[^\W_]", re.UNICODE)
_GIBBERISH = re.compile(r"\S{25,}")
_MAX_LINES = 2
_MAX_CHARS = 220

_FENCE = re.compile(r"```[^\n`]*\n?")
_HTMLTAG = re.compile(r"</?[a-zA-Z][^>]*>")
_MARKUP = re.compile(r"\*\*|__|`+")
_TRAILING_DASH = re.compile(r"(?<=\S)\s+[-–—]\s*$")
_META = re.compile(r"^.*?\bвиконай\s+репліку\s*:\s*", re.IGNORECASE | re.DOTALL)
_LEAD_PREFIX = re.compile(r"^\s*[^\n:]{1,40}:\s+(?=\S)")

_EMOJI_BASE = (
    "\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff"
    "\U00002b00-\U00002bff\U00002190-\U000021ff\U0001f004\U0001f0cf"
)
_EMOJI_MOD = "️\U0001f3fb-\U0001f3ff⃣"
_EMOJI_UNIT = rf"[{_EMOJI_BASE}][{_EMOJI_MOD}]*(?:‍[{_EMOJI_BASE}][{_EMOJI_MOD}]*)*"
_EMOJI_ONE = re.compile(_EMOJI_UNIT)


def _strip_markup(text: str) -> str:
    text = _FENCE.sub("", text)
    text = _HTMLTAG.sub("", text)
    return _MARKUP.sub("", text)


def _strip_meta(text: str) -> str:
    return _META.sub("", text, count=1)


def _strip_lead_prefix(text: str) -> str:
    return _LEAD_PREFIX.sub("", text, count=1)


def _strip_trailing_dash(text: str) -> str:
    return _TRAILING_DASH.sub("", text)


def _strip_speaker_line(text: str) -> str:
    m = _SPEAKER_LINE.search(text)
    return text[: m.start()] if m else text


def _cut_gibberish(text: str) -> str:
    m = _GIBBERISH.search(text)
    return text[: m.start()] if m else text


def _strip_mentions(text: str) -> str:
    return _MENTION.sub("", text)


def _dedupe_chars(text: str) -> str:
    text = re.sub(r"(..)\1{3,}", r"\1\1", text)
    return re.sub(r"(.)\1{4,}", r"\1\1\1", text)


def _strip_emoji(text: str) -> str:
    return _EMOJI_ONE.sub("", text)


def _fix_punct(text: str) -> str:
    return re.sub(r"\s+([,.!?;:])", r"\1", text)


def _clean_lines(text: str) -> str:
    lines = [re.sub(r"^[\s,;:—-]+", "", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln][:_MAX_LINES]
    return "\n".join(lines)


def _collapse_spaces(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", text).strip()


_STEPS = [
    _strip_markup,
    _strip_meta,
    _strip_lead_prefix,
    _strip_speaker_line,
    _cut_gibberish,
    _strip_mentions,
    _dedupe_chars,
    _strip_emoji,
    _fix_punct,
    _clean_lines,
    _collapse_spaces,
    _strip_trailing_dash,
]


def trim_partial_word(text: str) -> str:
    text = text.rstrip()
    if not text or text[-1] in ".!?,;:…":
        return text
    i = text.rfind(" ")
    return text[:i].rstrip() if i > 0 else text


def _cap_length(text: str) -> str:
    if len(text) <= _MAX_CHARS:
        return text
    window = text[:_MAX_CHARS]
    cut = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
    if cut < 40:
        cut = window.rfind(" ")
    return window[: cut + 1 if cut > 0 else _MAX_CHARS].rstrip()


def postprocess(text: str) -> str:
    for step in _STEPS:
        text = step(text)
    if not _HAS_ALNUM.search(text):
        return ""
    return _cap_length(text)
