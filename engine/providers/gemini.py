import anyio

from engine.providers.base import Provider
from engine.utils.text import postprocess
from shared.configs import serving as settings


class GeminiProvider(Provider):
    def __init__(self) -> None:
        from google import genai

        self._client = genai.Client(api_key=settings.GEMINI_API_KEY)

    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        seed: int | None = None,
        prime: str | None = None,
        clean: bool = True,
    ) -> str:
        if prime:
            prompt = f"{prompt}\n\n{prime}"

        def _call() -> str:
            config = {"temperature": temperature} if temperature is not None else None
            resp = self._client.models.generate_content(
                model=settings.GEMINI_MODEL, contents=prompt, config=config
            )
            return resp.text or ""

        text = (await anyio.to_thread.run_sync(_call)).strip()
        return postprocess(text) if clean else text
