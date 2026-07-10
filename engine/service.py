from engine.backends import get_backend
from engine.generation.prompt import _transcript, build_prompt, build_rewrite_prompt
from engine.generation.rerank import pick_best
from engine.generation.tuning import pick_temperature
from engine.retrieval import fetch_dossier, fetch_examples
from engine.schemas import ChatMessage, GenerateRequest
from shared.configs import persona
from shared.configs import serving as settings
from shared.mood import detect_mood
from shared.rendering import strip_speaker_prefix


def _rag_query(messages: list[ChatMessage]) -> str:
    if persona.PERSONA_FORMAT == "tagged":
        return _transcript(messages)
    return "\n".join(f"{m.username}: {m.text}" for m in messages)


def _prime(messages: list[ChatMessage]) -> str | None:
    if persona.PERSONA_FORMAT != "tagged":
        return None
    if persona.MOOD_TOKENS:
        mood = detect_mood(" ".join(m.text for m in messages))
        return f"[{persona.PERSONA_SPEAKER_ID} mood:{mood}] {persona.PERSONA_DISPLAY}: "
    return f"[{persona.PERSONA_SPEAKER_ID}] {persona.PERSONA_DISPLAY}: "


async def _rewrite(seed: str) -> str:
    if not seed:
        return ""
    return await get_backend().generate(build_rewrite_prompt(seed), settings.TEMPERATURE)


async def generate_reply(req: GenerateRequest) -> str:
    if req.mode == "rewrite":
        return await _rewrite(req.messages[-1].text if req.messages else "")

    messages = req.messages[-settings.CONTEXT_MESSAGES:]
    target_username = req.target.username if req.target else None
    examples = await fetch_examples(req.chat_id, settings.RAG_TOP_K, _rag_query(messages), target_username)
    dossier = await fetch_dossier(req.target.user_id) if req.target else None
    prompt = build_prompt(messages, mode=req.mode, target=req.target, examples=examples, dossier=dossier)
    temperature = pick_temperature(messages)
    prime = _prime(messages)
    backend = get_backend()

    n = max(1, settings.NUM_CANDIDATES)
    if n == 1:
        reply = await backend.generate(prompt, temperature, prime=prime)
        return strip_speaker_prefix(reply) if prime else reply

    candidates = [await backend.generate(prompt, temperature, seed=i, prime=prime) for i in range(n)]
    if prime:
        candidates = [strip_speaker_prefix(c) for c in candidates]
    query = req.target.text if req.target else (messages[-1].text if messages else "")
    return await pick_best(candidates, query)
