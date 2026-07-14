from pydantic import BaseModel, Field

from engine.schemas.base import MAX_MESSAGES, ChatMessage


class ReactRequest(BaseModel):
    messages: list[ChatMessage] = Field(max_length=MAX_MESSAGES)
    chat_id: int | None = None


class ReactResponse(BaseModel):
    emoji: str | None = None
