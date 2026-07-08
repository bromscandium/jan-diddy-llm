from abc import ABC, abstractmethod


class Backend(ABC):
    @abstractmethod
    async def generate(self, prompt: str, temperature: float | None = None) -> str: ...
