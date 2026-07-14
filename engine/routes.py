import base64
import binascii
import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, status

from engine.schemas import (
    CaptionRequest,
    CaptionResponse,
    GenerateRequest,
    GenerateResponse,
    ReactRequest,
    ReactResponse,
)
from engine.services import reaction, reply
from engine.services.caption import caption_image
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
    return GenerateResponse(reply=await reply.generate_reply(req))


@router.post("/v1/react", response_model=ReactResponse, dependencies=[Depends(verify_secret)])
async def react(req: ReactRequest) -> ReactResponse:
    return ReactResponse(emoji=await reaction.pick_reaction(req))


@router.post("/v1/caption", response_model=CaptionResponse, dependencies=[Depends(verify_secret)])
async def caption(req: CaptionRequest) -> CaptionResponse:
    try:
        raw = base64.b64decode(req.image_b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="invalid base64 image") from None
    return CaptionResponse(caption=await caption_image(raw))
