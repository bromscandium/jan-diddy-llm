from fastapi import APIRouter

from engine.config import settings
from engine.generation.backends import get_backend
from engine.generation.prompt import build_prompt
from engine.generation.rag import fetch_examples
from engine.schemas import GenerateRequest, GenerateResponse

router = APIRouter()


@router.get("/health")
async def health() -> dict:
    return {"status": "ok", "backend": settings.MODEL_BACKEND, "model": settings.OLLAMA_MODEL}


@router.post("/v1/generate-reply", response_model=GenerateResponse)
async def generate_reply(req: GenerateRequest) -> GenerateResponse:
    messages = req.messages[-settings.MAX_CONTEXT_MESSAGES:]
    examples = await fetch_examples(req.chat_id, settings.RAG_TOP_K)
    prompt = build_prompt(messages, examples)
    reply = await get_backend().generate(prompt)
    return GenerateResponse(reply=reply)
