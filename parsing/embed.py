import httpx

from shared.configs import parsing
from shared.logger import logger


async def embed(text: str, timeout: float = 60.0) -> list[float] | None:
    if not text:
        return None
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{parsing.OLLAMA_URL}/api/embeddings",
                json={"model": parsing.EMBED_MODEL, "prompt": text, "keep_alive": "1h"},
            )
            resp.raise_for_status()
            return resp.json().get("embedding") or None
    except (httpx.HTTPError, OSError) as exc:
        logger.warning(f"embed failed: {exc!r}")
        return None
