from pydantic import BaseModel, Field

MAX_TEXT = 4000
MAX_MESSAGES = 200
MAX_IMAGE_B64 = 12_000_000


class ChatMessage(BaseModel):
    username: str = Field(max_length=200)
    text: str = Field(max_length=MAX_TEXT)
    ts: int | None = None
    user_id: int | None = None
    message_id: int | None = None
    reply_to: int | None = None


class ReplyTarget(BaseModel):
    user_id: int | None = None
    username: str = Field(max_length=200)
    text: str = Field(max_length=MAX_TEXT)
