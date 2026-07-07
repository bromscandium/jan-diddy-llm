import re

import httpx

from engine.config import settings
from engine.generation.backends.base import Backend

_SPEAKER_LINE = re.compile(r"\n[^\n:]{1,32}:\s")
_MENTION = re.compile(r"@\w+")
_MAX_LINES = 2


def _postprocess(text: str) -> str:
    match = _SPEAKER_LINE.search(text)
    if match:
        text = text[: match.start()]
    text = _MENTION.sub("", text)
    text = re.sub(r"(..)\1{3,}", r"\1\1", text)
    text = re.sub(r"(.)\1{4,}", r"\1\1\1", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    lines = [re.sub(r"^[\s,;:—-]+", "", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln][:_MAX_LINES]
    text = "\n".join(lines)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


class OllamaBackend(Backend):
    async def generate(self, prompt: str) -> str:
        payload = {
            "model": settings.OLLAMA_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": settings.TEMPERATURE,
                "num_predict": settings.MAX_REPLY_TOKENS,
                "top_p": settings.TOP_P,
                "top_k": settings.TOP_K,
                "repeat_penalty": settings.REPEAT_PENALTY,
                "stop": ["<end_of_turn>", "<start_of_turn>"],
            },
        }
        async with httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT) as client:
            resp = await client.post(f"{settings.OLLAMA_URL}/api/chat", json=payload)
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
            return _postprocess(content)
