from pydantic import BaseModel


class ChatMessage(BaseModel):
    username: str
    text: str
    ts: int | None = None


class GenerateRequest(BaseModel):
    messages: list[ChatMessage]
    chat_id: int | None = None
    thread_id: int | None = None


class GenerateResponse(BaseModel):
    reply: str
