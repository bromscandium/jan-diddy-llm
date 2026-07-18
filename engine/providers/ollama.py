from engine.providers import client
from engine.providers.base import Provider
from engine.utils.text import postprocess, trim_partial_word
from shared.configs import serving as settings
from shared.logger import logger


class OllamaProvider(Provider):
    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        seed: int | None = None,
        prime: str | None = None,
        clean: bool = True,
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
        if prime:
            raw_prompt = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n{prime}"
            if seed in (None, 0):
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
        logger.debug(f"← raw{f' seed={seed}' if seed is not None else ''}: {content!r}")
        return postprocess(content) if clean else content.strip()
