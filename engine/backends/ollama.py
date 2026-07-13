import httpx

from engine.backends.base import Backend
from engine.generation.postprocess import postprocess, trim_partial_word
from shared.configs import serving as settings


class OllamaBackend(Backend):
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
                data = resp.json()
                content = data.get("response", "")
                if data.get("done_reason") == "length":
                    content = trim_partial_word(content)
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
            return postprocess(content) if clean else content.strip()
