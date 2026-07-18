import io

from PIL import Image, UnidentifiedImageError

from shared.configs import serving as settings

_ALLOWED = {"JPEG", "PNG", "WEBP"}
_MAX_PIXELS = 40_000_000

Image.MAX_IMAGE_PIXELS = _MAX_PIXELS


def sanitize(raw: bytes) -> bytes | None:
    if not raw or len(raw) > settings.VISION_MAX_BYTES:
        return None
    try:
        im = Image.open(io.BytesIO(raw))
        if im.format not in _ALLOWED or getattr(im, "is_animated", False):
            return None
        if im.width * im.height > _MAX_PIXELS:
            return None
        im = im.convert("RGB")
        im.thumbnail((settings.VISION_MAX_PX, settings.VISION_MAX_PX))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=85)
        return out.getvalue()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        return None
