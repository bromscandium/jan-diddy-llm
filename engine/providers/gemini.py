import anyio

from engine.providers.base import Provider
from engine.schemas import GenParams
from shared.configs import serving as settings


class GeminiProvider(Provider):
    def __init__(self) -> None:
        from google import genai

        self._client = genai.Client(api_key=settings.GEMINI_API_KEY)

    async def _generate(self, prompt: str, params: GenParams) -> str:
        if params.prime:
            prompt = f"{prompt}\n\n{params.prime}"

        def _call() -> str:
            config: dict = {}
            if params.temperature is not None:
                config["temperature"] = params.temperature
            if params.num_predict:
                config["max_output_tokens"] = params.num_predict
            if params.stop:
                config["stop_sequences"] = params.stop
            resp = self._client.models.generate_content(
                model=settings.GEMINI_MODEL, contents=prompt, config=config or None
            )
            return resp.text or ""

        return await anyio.to_thread.run_sync(_call)
