from pydantic import BaseModel


class ChatMessage(BaseModel):
    username: str
    text: str
    ts: int | None = None
    user_id: int | None = None
    message_id: int | None = None
    reply_to: int | None = None


class ReplyTarget(BaseModel):
    user_id: int | None = None
    username: str
    text: str


class GenerateRequest(BaseModel):
    messages: list[ChatMessage]
    chat_id: int | None = None
    thread_id: int | None = None
    mode: str = "spontaneous"
    target: ReplyTarget | None = None


class GenerateResponse(BaseModel):
    reply: str


class ReactRequest(BaseModel):
    messages: list[ChatMessage]
    chat_id: int | None = None


class ReactResponse(BaseModel):
    emoji: str | None = None


class CaptionRequest(BaseModel):
    image_b64: str


class CaptionResponse(BaseModel):
    caption: str | None = None
