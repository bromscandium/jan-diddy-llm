import argparse
import asyncio
import json
import os

from engine.schemas.generate import GenerateRequest
from engine.services import reply as reply_mod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CAP: dict = {}


class _Spy:
    async def generate(self, prompt: str, temperature: float, seed: int = 0, prime: str = "") -> str:
        _CAP.update(prompt=prompt, prime=prime, temperature=temperature)
        return ""


async def _run(name: str) -> None:
    cases = json.load(open(os.path.join(ROOT, "eval", "cases.json")))
    case = next((c for c in cases if c.get("name") == name), cases[0])
    reply_mod.get_backend = lambda: _Spy()
    await reply_mod.generate_reply(GenerateRequest.model_validate(case))

    raw = (
        f"<start_of_turn>user\n{_CAP['prompt']}<end_of_turn>\n<start_of_turn>model\n{_CAP['prime']}"
    )
    bar = "═" * 70
    print(f"{bar}\nCASE: {case.get('name')}  mode={case.get('mode')}  temperature={_CAP['temperature']}\n{bar}")
    print(raw)
    print(f"{bar}\n[prime prefix that gets stripped back off]: {_CAP['prime']!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="multi_turn_context")
    args = ap.parse_args()
    asyncio.run(_run(args.case))


if __name__ == "__main__":
    main()
