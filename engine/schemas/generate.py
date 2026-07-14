from pydantic import BaseModel, Field

from engine.schemas.base import MAX_MESSAGES, ChatMessage, ReplyTarget


class GenerateRequest(BaseModel):
    messages: list[ChatMessage] = Field(max_length=MAX_MESSAGES)
    chat_id: int | None = None
    thread_id: int | None = None
    mode: str = "spontaneous"
    target: ReplyTarget | None = None


class GenerateResponse(BaseModel):
    reply: str
