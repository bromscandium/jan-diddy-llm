import asyncio

from fastapi import APIRouter, Depends

from engine.schemas import DossierRefreshRequest, MemoryRefreshRequest
from engine.services import dossier, memory
from engine.utils.security import verify_secret

router = APIRouter(dependencies=[Depends(verify_secret)])


@router.post("/v1/dossiers/refresh")
async def dossiers_refresh(req: DossierRefreshRequest) -> dict:
    asyncio.create_task(dossier.refresh(req.user_ids))
    return {"queued": len(req.user_ids)}


@router.post("/v1/memory/refresh")
async def memory_refresh(req: MemoryRefreshRequest) -> dict:
    asyncio.create_task(memory.refresh(req.day))
    return {"queued": True, "day": str(req.day) if req.day else None}
