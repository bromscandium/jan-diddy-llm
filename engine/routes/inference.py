from fastapi import APIRouter, Depends

from engine.schemas import (
    GenerateRequest,
    GenerateResponse,
    ImageRequest,
    ImageResponse,
    ReactRequest,
    ReactResponse,
)
from engine.services import reaction, reply
from engine.services.vision import describe_gif, describe_image
from engine.utils.security import verify_secret

router = APIRouter(dependencies=[Depends(verify_secret)])


@router.post("/v1/text", response_model=GenerateResponse)
async def generate_reply(req: GenerateRequest) -> GenerateResponse:
    return GenerateResponse(reply=await reply.generate_reply(req))


@router.post("/v1/react", response_model=ReactResponse)
async def react(req: ReactRequest) -> ReactResponse:
    return ReactResponse(emoji=await reaction.pick_reaction(req))


@router.post("/v1/image", response_model=ImageResponse)
async def image(req: ImageRequest) -> ImageResponse:
    return ImageResponse(caption=await describe_image(req.image_b64))


@router.post("/v1/gif", response_model=ImageResponse)
async def gif(req: ImageRequest) -> ImageResponse:
    return ImageResponse(caption=await describe_gif(req.image_b64))
