import base64
import binascii

import httpx

from engine.utils.image import sanitize
from shared.configs import serving as settings
from shared.logger import logger
from shared.prompts import CAPTION_PROMPT


async def caption_image(image_b64: str) -> str | None:
    if not settings.CAPTION_ENABLED:
        return None
    try:
        raw = base64.b64decode(image_b64, validate=True)
    except (binascii.Error, ValueError):
        return None
    clean = sanitize(raw)
    if clean is None:
        return None
    payload = {
        "model": settings.VISION_MODEL,
        "prompt": CAPTION_PROMPT,
        "images": [base64.b64encode(clean).decode()],
        "stream": False,
        "keep_alive": settings.VISION_KEEP_ALIVE,
        "options": {"temperature": settings.VISION_TEMPERATURE},
    }
    try:
        async with httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT) as client:
            resp = await client.post(f"{settings.OLLAMA_URL}/api/generate", json=payload)
            resp.raise_for_status()
            return resp.json().get("response", "").strip() or None
    except Exception as exc:
        logger.warning(f"caption failed: {exc!r}")
        return None
