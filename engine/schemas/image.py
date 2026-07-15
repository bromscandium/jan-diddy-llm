from pydantic import BaseModel, Field

from engine.schemas.base import MAX_IMAGE_B64


class ImageRequest(BaseModel):
    image_b64: str = Field(max_length=MAX_IMAGE_B64)


class ImageResponse(BaseModel):
    caption: str | None = None
