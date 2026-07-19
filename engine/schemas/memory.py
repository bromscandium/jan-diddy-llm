from datetime import date

from pydantic import BaseModel


class MemoryRefreshRequest(BaseModel):
    day: date | None = None
