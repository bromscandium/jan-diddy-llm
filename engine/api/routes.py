import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, status

from engine.config import settings
from engine.generation.backends import get_backend
from engine.generation.prompt import build_prompt
from engine.generation.rag import fetch_examples
from engine.generation.rerank import pick_best
from engine.generation.tuning import pick_temperature
from engine.schemas import GenerateRequest, GenerateResponse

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
    messages = req.messages[-settings.CONTEXT_MESSAGES:]
    query = "\n".join(f"{m.username}: {m.text}" for m in messages)
    target_username = req.target.username if req.target else None
    examples = await fetch_examples(req.chat_id, settings.RAG_TOP_K, query, target_username)
    prompt = build_prompt(messages, mode=req.mode, target=req.target, examples=examples)
    temperature = pick_temperature(messages)
    backend = get_backend()

    n = max(1, settings.NUM_CANDIDATES)
    if n == 1:
        reply = await backend.generate(prompt, temperature)
    else:
        candidates = [await backend.generate(prompt, temperature, seed=i) for i in range(n)]
        query = req.target.text if req.target else (messages[-1].text if messages else "")
        reply = await pick_best(candidates, query)
    return GenerateResponse(reply=reply)
