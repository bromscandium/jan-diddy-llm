from engine.generation.prompt import _transcript
from engine.providers import get_provider
from engine.schemas import ReactRequest
from shared.configs import serving as settings
from shared.logger import logger
from shared.prompts import REACT_SYSTEM, REACT_USER


async def pick_reaction(req: ReactRequest) -> str | None:
    messages = req.messages[-settings.CONTEXT_MESSAGES:]
    if not messages or not settings.REACT_EMOJIS:
        logger.debug("no messages / no react emojis")
        return None
    options = " ".join(settings.REACT_EMOJIS)
    prompt = f"{REACT_SYSTEM}\n\n{REACT_USER.format(context=_transcript(messages), options=options)}"
    out = await get_provider().generate(prompt, settings.REACT_TEMPERATURE, clean=False)
    for emoji in settings.REACT_EMOJIS:
        if emoji in out:
            return emoji
    return None
