from engine.providers import client
from engine.providers.base import Provider
from engine.schemas import GenParams
from engine.utils.text import trim_partial_word
from shared.configs import serving as settings
from shared.logger import logger


class OllamaProvider(Provider):
    async def _generate(self, prompt: str, params: GenParams) -> str:
        options = {
            "temperature": params.temperature,
            "num_predict": params.num_predict,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "repeat_penalty": params.repeat_penalty,
            "stop": params.stop,
        }
        if params.seed is not None:
            options["seed"] = params.seed
        if params.prime:
            raw_prompt = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n{params.prime}"
            if params.seed in (None, 0):
                logger.debug(f"→ {settings.OLLAMA_MODEL} t={options['temperature']} prompt:\n{raw_prompt}")
            data = await client.generate(
                settings.OLLAMA_MODEL,
                raw_prompt,
                raw=True,
                options=options,
                keep_alive=settings.OLLAMA_KEEP_ALIVE,
                think=settings.OLLAMA_THINK,
            )
            content = data.get("response", "")
            if data.get("done_reason") == "length":
                content = trim_partial_word(content)
        else:
            data = await client.chat(
                settings.OLLAMA_MODEL,
                [{"role": "user", "content": prompt}],
                options=options,
                keep_alive=settings.OLLAMA_KEEP_ALIVE,
                think=settings.OLLAMA_THINK,
            )
            content = data.get("message", {}).get("content", "")
        logger.debug(f"← raw{f' seed={params.seed}' if params.seed is not None else ''}: {content!r}")
        return content
