import anyio

from engine.config import settings
from engine.generation.backends.base import Backend


class GeminiBackend(Backend):
    def __init__(self) -> None:
        from google import genai

        self._client = genai.Client(api_key=settings.GEMINI_API_KEY)

    async def generate(self, prompt: str) -> str:
        def _call() -> str:
            resp = self._client.models.generate_content(model=settings.GEMINI_MODEL, contents=prompt)
            return resp.text or ""

        return (await anyio.to_thread.run_sync(_call)).strip()
