from fastapi import APIRouter

from shared.configs import serving as settings

router = APIRouter()


@router.get("/health")
async def health() -> dict:
    return {"status": "ok", "backend": settings.MODEL_BACKEND, "model": settings.OLLAMA_MODEL}
