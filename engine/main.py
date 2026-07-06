from contextlib import asynccontextmanager

from fastapi import FastAPI

from engine.api.routes import router
from engine.config import settings
from shared.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Persona Engine up | backend={settings.MODEL_BACKEND} model={settings.OLLAMA_MODEL}")
    yield


app = FastAPI(title="jan-diddy Persona Engine", lifespan=lifespan)
app.include_router(router)
