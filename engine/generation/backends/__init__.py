from functools import lru_cache

from engine.config import settings
from engine.generation.backends.base import Backend


@lru_cache(maxsize=1)
def get_backend() -> Backend:
    if settings.MODEL_BACKEND == "gemini":
        from engine.generation.backends.gemini import GeminiBackend

        return GeminiBackend()

    from engine.generation.backends.ollama import OllamaBackend

    return OllamaBackend()
