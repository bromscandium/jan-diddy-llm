from abc import ABC, abstractmethod

from engine.schemas import GenParams
from engine.utils.text import postprocess
from shared.configs import serving as settings


class Provider(ABC):
    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        seed: int | None = None,
        prime: str | None = None,
        clean: bool = True,
    ) -> str:
        params = GenParams(
            temperature=settings.TEMPERATURE if temperature is None else temperature,
            seed=seed,
            prime=prime,
            num_predict=settings.MAX_REPLY_TOKENS,
            top_p=settings.TOP_P,
            top_k=settings.TOP_K,
            repeat_penalty=settings.REPEAT_PENALTY,
            stop=["<end_of_turn>", "<start_of_turn>"],
        )
        raw = await self._generate(prompt, params)
        return postprocess(raw) if clean else raw.strip()

    @abstractmethod
    async def _generate(self, prompt: str, params: GenParams) -> str: ...
