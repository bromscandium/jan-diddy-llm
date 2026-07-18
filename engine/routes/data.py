import asyncio

from fastapi import APIRouter, Depends

from engine.schemas import DossierRefreshRequest
from engine.services import dossier
from engine.utils.security import verify_secret

router = APIRouter(dependencies=[Depends(verify_secret)])


@router.post("/v1/dossiers/refresh")
async def dossiers_refresh(req: DossierRefreshRequest) -> dict:
    asyncio.create_task(dossier.refresh(req.user_ids))
    return {"queued": len(req.user_ids)}
