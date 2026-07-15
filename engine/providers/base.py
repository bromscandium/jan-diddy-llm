from abc import ABC, abstractmethod


class Provider(ABC):
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        seed: int | None = None,
        prime: str | None = None,
        clean: bool = True,
    ) -> str: ...
