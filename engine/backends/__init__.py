from functools import lru_cache

from engine.backends.base import Backend
from engine.backends.gemini import GeminiBackend
from engine.backends.ollama import OllamaBackend
from shared.configs import serving as settings


@lru_cache(maxsize=1)
def get_backend() -> Backend:
    if settings.MODEL_BACKEND == "gemini":
        return GeminiBackend()
    return OllamaBackend()
