from functools import lru_cache

from engine.providers.base import Provider
from engine.providers.gemini import GeminiProvider
from engine.providers.ollama import OllamaProvider
from shared.configs import serving as settings


@lru_cache(maxsize=1)
def get_provider() -> Provider:
    if settings.MODEL_BACKEND == "gemini":
        return GeminiProvider()
    return OllamaProvider()
