import asyncio
import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, status

from engine.schemas import (
    DossierRefreshRequest,
    GenerateRequest,
    GenerateResponse,
    ImageRequest,
    ImageResponse,
    ReactRequest,
    ReactResponse,
)
from engine.services import dossier, reaction, reply
from engine.services.vision import describe_gif, describe_image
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


@router.post("/v1/text", response_model=GenerateResponse, dependencies=[Depends(verify_secret)])
async def generate_reply(req: GenerateRequest) -> GenerateResponse:
    return GenerateResponse(reply=await reply.generate_reply(req))


@router.post("/v1/react", response_model=ReactResponse, dependencies=[Depends(verify_secret)])
async def react(req: ReactRequest) -> ReactResponse:
    return ReactResponse(emoji=await reaction.pick_reaction(req))


@router.post("/v1/image", response_model=ImageResponse, dependencies=[Depends(verify_secret)])
async def image(req: ImageRequest) -> ImageResponse:
    return ImageResponse(caption=await describe_image(req.image_b64))


@router.post("/v1/gif", response_model=ImageResponse, dependencies=[Depends(verify_secret)])
async def gif(req: ImageRequest) -> ImageResponse:
    return ImageResponse(caption=await describe_gif(req.image_b64))


@router.post("/v1/dossiers/refresh", dependencies=[Depends(verify_secret)])
async def dossiers_refresh(req: DossierRefreshRequest) -> dict:
    asyncio.create_task(dossier.refresh(req.user_ids))
    return {"queued": len(req.user_ids)}
