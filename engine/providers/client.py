import httpx

from shared.configs import serving as settings
from shared.logger import logger


async def generate(
    model: str,
    prompt: str,
    *,
    raw: bool = False,
    options: dict | None = None,
    keep_alive: str | None = None,
    images: list[str] | None = None,
    think: bool | None = None,
    timeout: float | None = None,
) -> dict:
    payload: dict = {"model": model, "prompt": prompt, "stream": False}
    if raw:
        payload["raw"] = True
    if images:
        payload["images"] = images
    if options is not None:
        payload["options"] = options
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    if think is not None:
        payload["think"] = think
    async with httpx.AsyncClient(timeout=timeout or settings.REQUEST_TIMEOUT) as client:
        resp = await client.post(f"{settings.OLLAMA_URL}/api/generate", json=payload)
        resp.raise_for_status()
        return resp.json()


async def chat(
    model: str,
    messages: list[dict],
    *,
    options: dict | None = None,
    keep_alive: str | None = None,
    think: bool | None = None,
    timeout: float | None = None,
) -> dict:
    payload: dict = {"model": model, "messages": messages, "stream": False}
    if options is not None:
        payload["options"] = options
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    if think is not None:
        payload["think"] = think
    async with httpx.AsyncClient(timeout=timeout or settings.REQUEST_TIMEOUT) as client:
        resp = await client.post(f"{settings.OLLAMA_URL}/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json()


async def embed(model: str, prompt: str, *, keep_alive: str = "1h", timeout: float = 60.0) -> list[float] | None:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{settings.OLLAMA_URL}/api/embeddings",
                json={"model": model, "prompt": prompt, "keep_alive": keep_alive},
            )
            resp.raise_for_status()
            return resp.json().get("embedding") or None
    except Exception as exc:
        logger.warning(f"embed failed: {exc!r}")
        return None


async def tags(timeout: float = 5.0) -> list[str]:
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.get(f"{settings.OLLAMA_URL}/api/tags")
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]
