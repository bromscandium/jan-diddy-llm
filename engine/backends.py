import re
from abc import ABC, abstractmethod
from functools import lru_cache

import anyio
import httpx

from shared.configs import serving as settings

_SPEAKER_LINE = re.compile(r"\n[^\n:]{1,32}:\s")
_MENTION = re.compile(r"@\w*")
_HAS_ALNUM = re.compile(r"[^\W_]", re.UNICODE)
_GIBBERISH = re.compile(r"\S{25,}")
_MAX_LINES = 2
_MAX_CHARS = 110


class Backend(ABC):
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        seed: int | None = None,
        prime: str | None = None,
    ) -> str: ...


def _cap_length(text: str) -> str:
    if len(text) <= _MAX_CHARS:
        return text
    window = text[:_MAX_CHARS]
    cut = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
    if cut < 40:
        cut = window.rfind(" ")
    return window[: cut + 1 if cut > 0 else _MAX_CHARS].rstrip()


def _postprocess(text: str) -> str:
    match = _SPEAKER_LINE.search(text)
    if match:
        text = text[: match.start()]
    gib = _GIBBERISH.search(text)
    if gib:
        text = text[: gib.start()]
    text = _MENTION.sub("", text)
    text = re.sub(r"(..)\1{3,}", r"\1\1", text)
    text = re.sub(r"(.)\1{4,}", r"\1\1\1", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    lines = [re.sub(r"^[\s,;:—-]+", "", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln][:_MAX_LINES]
    text = "\n".join(lines)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    if not _HAS_ALNUM.search(text):
        return ""
    return _cap_length(text)


class OllamaBackend(Backend):
    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        seed: int | None = None,
        prime: str | None = None,
    ) -> str:
        options = {
            "temperature": settings.TEMPERATURE if temperature is None else temperature,
            "num_predict": settings.MAX_REPLY_TOKENS,
            "top_p": settings.TOP_P,
            "top_k": settings.TOP_K,
            "repeat_penalty": settings.REPEAT_PENALTY,
            "stop": ["<end_of_turn>", "<start_of_turn>"],
        }
        if seed is not None:
            options["seed"] = seed
        async with httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT) as client:
            if prime:
                raw_prompt = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n{prime}"
                resp = await client.post(
                    f"{settings.OLLAMA_URL}/api/generate",
                    json={
                        "model": settings.OLLAMA_MODEL,
                        "prompt": raw_prompt,
                        "raw": True,
                        "stream": False,
                        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
                        "options": options,
                    },
                )
                resp.raise_for_status()
                content = resp.json().get("response", "")
            else:
                resp = await client.post(
                    f"{settings.OLLAMA_URL}/api/chat",
                    json={
                        "model": settings.OLLAMA_MODEL,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
                        "options": options,
                    },
                )
                resp.raise_for_status()
                content = resp.json().get("message", {}).get("content", "")
            return _postprocess(content)


class GeminiBackend(Backend):
    def __init__(self) -> None:
        from google import genai

        self._client = genai.Client(api_key=settings.GEMINI_API_KEY)

    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        seed: int | None = None,
        prime: str | None = None,
    ) -> str:
        if prime:
            prompt = f"{prompt}\n\n{prime}"

        def _call() -> str:
            config = {"temperature": temperature} if temperature is not None else None
            resp = self._client.models.generate_content(
                model=settings.GEMINI_MODEL, contents=prompt, config=config
            )
            return resp.text or ""

        return (await anyio.to_thread.run_sync(_call)).strip()


@lru_cache(maxsize=1)
def get_backend() -> Backend:
    if settings.MODEL_BACKEND == "gemini":
        return GeminiBackend()
    return OllamaBackend()
