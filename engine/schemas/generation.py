from pydantic import BaseModel, Field


class GenParams(BaseModel):
    temperature: float | None = None
    seed: int | None = None
    prime: str | None = None
    num_predict: int = 0
    top_p: float = 1.0
    top_k: int = 0
    repeat_penalty: float = 1.0
    stop: list[str] = Field(default_factory=list)
