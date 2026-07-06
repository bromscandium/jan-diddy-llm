import httpx

from engine.config import settings
from engine.generation.backends.base import Backend


class OllamaBackend(Backend):
    async def generate(self, prompt: str) -> str:
        payload = {
            "model": settings.OLLAMA_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": settings.TEMPERATURE,
                "num_predict": settings.MAX_REPLY_TOKENS,
            },
        }
        async with httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT) as client:
            resp = await client.post(f"{settings.OLLAMA_URL}/api/chat", json=payload)
            resp.raise_for_status()
            return resp.json().get("message", {}).get("content", "").strip()
