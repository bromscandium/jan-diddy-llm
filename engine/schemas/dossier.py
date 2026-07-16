from pydantic import BaseModel, Field


class DossierRefreshRequest(BaseModel):
    user_ids: list[int] = Field(max_length=50)
