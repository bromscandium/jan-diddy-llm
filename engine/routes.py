import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, status

from engine import service
from engine.schemas import GenerateRequest, GenerateResponse
from shared.configs import serving as settings

router = APIRouter()


async def verify_secret(x_engine_secret: str | None = Header(default=None)) -> None:
    if not settings.ENGINE_SECRET:
        return
    if not x_engine_secret or not secrets.compare_digest(x_engine_secret, settings.ENGINE_SECRET):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid or missing engine secret")


@router.get("/health")
async def health() -> dict:
    return {"status": "ok", "backend": settings.MODEL_BACKEND, "model": settings.OLLAMA_MODEL}


@router.post("/v1/generate-reply", response_model=GenerateResponse, dependencies=[Depends(verify_secret)])
async def generate_reply(req: GenerateRequest) -> GenerateResponse:
    return GenerateResponse(reply=await service.generate_reply(req))
