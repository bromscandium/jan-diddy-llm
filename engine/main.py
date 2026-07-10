from contextlib import asynccontextmanager

from fastapi import FastAPI

from engine.routes import router
from shared.configs import serving as settings
from shared.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Persona Engine up | backend={settings.MODEL_BACKEND} model={settings.OLLAMA_MODEL}")
    yield


app = FastAPI(title="jan-diddy Persona Engine", lifespan=lifespan)
app.include_router(router)
