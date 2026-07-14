from pydantic import BaseModel, Field

_MAX_TEXT = 4000
_MAX_MESSAGES = 200
_MAX_IMAGE_B64 = 12_000_000


class ChatMessage(BaseModel):
    username: str = Field(max_length=200)
    text: str = Field(max_length=_MAX_TEXT)
    ts: int | None = None
    user_id: int | None = None
    message_id: int | None = None
    reply_to: int | None = None


class ReplyTarget(BaseModel):
    user_id: int | None = None
    username: str = Field(max_length=200)
    text: str = Field(max_length=_MAX_TEXT)


class GenerateRequest(BaseModel):
    messages: list[ChatMessage] = Field(max_length=_MAX_MESSAGES)
    chat_id: int | None = None
    thread_id: int | None = None
    mode: str = "spontaneous"
    target: ReplyTarget | None = None


class GenerateResponse(BaseModel):
    reply: str


class ReactRequest(BaseModel):
    messages: list[ChatMessage] = Field(max_length=_MAX_MESSAGES)
    chat_id: int | None = None


class ReactResponse(BaseModel):
    emoji: str | None = None


class CaptionRequest(BaseModel):
    image_b64: str = Field(max_length=_MAX_IMAGE_B64)


class CaptionResponse(BaseModel):
    caption: str | None = None
