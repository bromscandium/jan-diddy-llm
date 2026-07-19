import hashlib
import json
import os
import re

from engine.generation.prompt import _transcript, build_greeting_prompt, build_prompt, build_rewrite_prompt, render_flat
from engine.generation.rerank import pick_best
from engine.generation.tuning import pick_temperature
from engine.providers import get_provider
from engine.retrieval import fetch_dossiers, fetch_examples, fetch_memory
from engine.schemas import ChatMessage, GenerateRequest, ReplyTarget
from shared.configs import persona
from shared.configs import serving as settings
from shared.identity import display_for, mentioned_user_ids
from shared.lexicon import detect_mood
from shared.logger import logger
from shared.rendering import strip_speaker_prefix

_WORD = re.compile(r"[^\w]+", re.UNICODE)
_SENT = re.compile(r"(?<=[.!?])\s+")


def _norm(s: str) -> str:
    return _WORD.sub(" ", s.lower()).strip()


def _strip_echo(reply: str, query: str) -> str:
    qtok = set(_norm(query).split())
    if len(qtok) < 3:
        return reply
    sents = _SENT.split(reply)
    i = 0
    while i < len(sents) - 1:
        stok = _norm(sents[i]).split()
        if stok and sum(t in qtok for t in stok) / len(stok) >= 0.6:
            i += 1
        else:
            break
    return " ".join(sents[i:]).strip() if i else reply


def _capture(prompt: str, query: str, candidates: list[str], picked: str) -> None:
    if not settings.RERANK_CAPTURE:
        return
    try:
        key = hashlib.sha1(("|".join([prompt, *candidates])).encode()).hexdigest()[:16]
        rec = {"key": key, "prompt": prompt, "query": query, "candidates": candidates, "picked": picked}
        path = settings.RERANK_CAPTURE_FILE
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning(f"rerank capture failed: {exc!r}")


def _rag_query(messages: list[ChatMessage]) -> str:
    return _transcript(messages) if persona.PERSONA_FORMAT == "tagged" else render_flat(messages)


def _prime(messages: list[ChatMessage]) -> str | None:
    if persona.PERSONA_FORMAT != "tagged":
        return None
    if persona.MOOD_TOKENS:
        mood = detect_mood(" ".join(m.text for m in messages))
        return f"[{persona.PERSONA_SPEAKER_ID} mood:{mood}] {persona.PERSONA_DISPLAY}:"
    return f"[{persona.PERSONA_SPEAKER_ID}] {persona.PERSONA_DISPLAY}:"


async def _rewrite(seed: str) -> str:
    if not seed:
        return ""
    return await get_provider().generate(build_rewrite_prompt(seed), settings.TEMPERATURE)


async def _greeting() -> str:
    prime = _prime([])
    reply = await get_provider().generate(build_greeting_prompt(), settings.TEMPERATURE, prime=prime)
    return strip_speaker_prefix(reply) if prime else reply


def _persona_uid() -> int | None:
    pid = persona.PERSONA_SPEAKER_ID
    return int(pid[4:]) if pid.startswith("user") and pid[4:].isdigit() else None


async def _collect_dossiers(messages: list[ChatMessage], target: ReplyTarget | None) -> list[tuple[str, str]]:
    labels: list[tuple[int, str]] = []
    seen: set[int] = set()
    pid = _persona_uid()
    if pid:
        seen.add(pid)
    if target and target.user_id and target.user_id not in seen:
        seen.add(target.user_id)
        labels.append((target.user_id, target.username))
    text = " ".join(m.text for m in messages)
    if target:
        text += " " + target.text
    for uid in mentioned_user_ids(text):
        if uid in seen:
            continue
        seen.add(uid)
        labels.append((uid, display_for(uid) or f"user{uid}"))
    notes = await fetch_dossiers([uid for uid, _ in labels])
    return [(label, notes[uid]) for uid, label in labels if uid in notes]


async def generate_reply(req: GenerateRequest) -> str:
    if req.mode == "rewrite":
        return await _rewrite(req.messages[-1].text if req.messages else "")
    if req.mode == "greeting":
        return await _greeting()

    messages = req.messages[-settings.CONTEXT_MESSAGES:]
    target_username = req.target.username if req.target else None
    examples = await fetch_examples(req.chat_id, settings.RAG_TOP_K, _rag_query(messages), target_username)
    dossiers = await _collect_dossiers(messages, req.target)
    memory = await fetch_memory(req.chat_id, req.thread_id, settings.MEMORY_DAYS)
    prompt = build_prompt(
        messages, mode=req.mode, target=req.target, examples=examples, dossiers=dossiers, memory=memory
    )
    temperature = pick_temperature(messages)
    prime = _prime(messages)
    provider = get_provider()
    query = req.target.text if req.target else (messages[-1].text if messages else "")

    n = max(1, settings.NUM_CANDIDATES)
    if n == 1:
        reply = await provider.generate(prompt, temperature, prime=prime)
        reply = strip_speaker_prefix(reply) if prime else reply
        return _strip_echo(reply, query)

    candidates = [await provider.generate(prompt, temperature, seed=i, prime=prime) for i in range(n)]
    if prime:
        candidates = [strip_speaker_prefix(c) for c in candidates]
    picked = await pick_best(candidates, query)
    _capture(f"{prompt}\n{prime}" if prime else prompt, query, candidates, picked)
    return _strip_echo(picked, query)
