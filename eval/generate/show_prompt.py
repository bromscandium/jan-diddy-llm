import argparse
import asyncio
import json

from engine.schemas.generate import GenerateRequest
from engine.services import reply as reply_mod
from eval._engine import path
from shared.logger import logger

_CAP: dict = {}


class _Spy:
    async def generate(
        self,
        prompt: str,
        temperature: float | None = None,
        seed: int | None = None,
        prime: str | None = None,
        clean: bool = True,
    ) -> str:
        _CAP.update(prompt=prompt, prime=prime or "", temperature=temperature)
        return ""


async def _run(name: str) -> None:
    cases = json.load(open(path("eval", "data", "cases.json")))
    case = next((c for c in cases if c.get("name") == name), cases[0])
    reply_mod.get_provider = lambda: _Spy()
    await reply_mod.generate_reply(GenerateRequest.model_validate(case))

    raw = f"<start_of_turn>user\n{_CAP['prompt']}<end_of_turn>\n<start_of_turn>model\n{_CAP['prime']}"
    bar = "═" * 70
    logger.info(f"{bar}\nCASE: {case.get('name')}  mode={case.get('mode')}  temperature={_CAP['temperature']}\n{bar}")
    logger.info(raw)
    logger.info(f"{bar}\n[prime prefix that gets stripped back off]: {_CAP['prime']!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="multi_turn_context")
    args = ap.parse_args()
    asyncio.run(_run(args.case))


if __name__ == "__main__":
    main()
