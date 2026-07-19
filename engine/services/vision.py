import base64
import binascii

import httpx

from engine.providers import client
from engine.utils.image import sanitize
from shared.configs import serving as settings
from shared.logger import logger
from shared.prompts import GIF_PROMPT, IMAGE_PROMPT


async def _describe(image_b64: str, prompt: str) -> str | None:
    if not settings.CAPTION_ENABLED:
        logger.debug("caption disabled")
        return None
    try:
        raw = base64.b64decode(image_b64, validate=True)
    except (binascii.Error, ValueError):
        return None
    clean = sanitize(raw)
    if clean is None:
        return None
    try:
        data = await client.generate(
            settings.VISION_MODEL,
            prompt,
            images=[base64.b64encode(clean).decode()],
            keep_alive=settings.VISION_KEEP_ALIVE,
            options={"temperature": settings.VISION_TEMPERATURE},
            think=False,
        )
        return data.get("response", "").strip() or None
    except (httpx.HTTPError, OSError) as exc:
        logger.warning(f"vision failed: {exc!r}")
        return None


async def describe_image(image_b64: str) -> str | None:
    return await _describe(image_b64, IMAGE_PROMPT)


async def describe_gif(image_b64: str) -> str | None:
    return await _describe(image_b64, GIF_PROMPT)
