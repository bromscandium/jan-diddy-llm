import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, status

from engine.config import settings
from engine.generation.backends import get_backend
from engine.generation.prompt import _transcript, build_prompt, build_rewrite_prompt
from engine.generation.rag import fetch_dossier, fetch_examples
from engine.generation.rerank import pick_best
from engine.generation.tuning import pick_temperature
from engine.schemas import GenerateRequest, GenerateResponse
from shared.mood import detect_mood
from shared.rendering import strip_speaker_prefix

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
    if req.mode == "rewrite":
        seed = req.messages[-1].text if req.messages else ""
        if not seed:
            return GenerateResponse(reply="")
        reply = await get_backend().generate(build_rewrite_prompt(seed), settings.TEMPERATURE)
        return GenerateResponse(reply=reply)

    messages = req.messages[-settings.CONTEXT_MESSAGES:]
    if settings.PERSONA_FORMAT == "tagged":
        query = _transcript(messages)
    else:
        query = "\n".join(f"{m.username}: {m.text}" for m in messages)
    target_username = req.target.username if req.target else None
    examples = await fetch_examples(req.chat_id, settings.RAG_TOP_K, query, target_username)
    dossier = await fetch_dossier(req.target.user_id) if req.target else None
    prompt = build_prompt(messages, mode=req.mode, target=req.target, examples=examples, dossier=dossier)
    temperature = pick_temperature(messages)
    backend = get_backend()
    prime = None
    if settings.PERSONA_FORMAT == "tagged":
        if settings.MOOD_TOKENS:
            mood = detect_mood(" ".join(m.text for m in messages))
            prime = f"[{settings.PERSONA_SPEAKER_ID} mood:{mood}] {settings.PERSONA_DISPLAY}: "
        else:
            prime = f"[{settings.PERSONA_SPEAKER_ID}] {settings.PERSONA_DISPLAY}: "

    n = max(1, settings.NUM_CANDIDATES)
    if n == 1:
        reply = await backend.generate(prompt, temperature, prime=prime)
        if prime:
            reply = strip_speaker_prefix(reply)
    else:
        candidates = [await backend.generate(prompt, temperature, seed=i, prime=prime) for i in range(n)]
        if prime:
            candidates = [strip_speaker_prefix(c) for c in candidates]
        q = req.target.text if req.target else (messages[-1].text if messages else "")
        reply = await pick_best(candidates, q)
    return GenerateResponse(reply=reply)
