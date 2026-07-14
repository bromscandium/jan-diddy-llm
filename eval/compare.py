import argparse
import asyncio
import json
import os

from engine.schemas.generate import GenerateRequest
from engine.services.reply import generate_reply
from shared.configs import serving as settings
from shared.logger import logger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODELS = ["jan-diddy-v3", "jan-diddy-v4", "jan-diddy-v5"]


def _cases(limit: int) -> list[dict]:
    cases = json.load(open(os.path.join(ROOT, "eval", "cases.json")))
    return cases[:limit]


def _last(case: dict) -> str:
    msgs = case.get("messages", [])
    return msgs[-1]["text"] if msgs else ""


async def _run(models: list[str], limit: int) -> None:
    cases = _cases(limit)
    results: dict[str, list[str]] = {}
    for model in models:
        settings.OLLAMA_MODEL = model
        logger.info(f"generating with {model} ...")
        results[model] = [await generate_reply(GenerateRequest.model_validate(c)) for c in cases]

    for i, case in enumerate(cases):
        logger.info(f"\n=== [{case.get('name', i)}] {case.get('mode', 'spontaneous')} :: {_last(case)!r}")
        for model in models:
            logger.info(f"  {model:<14} -> {results[model][i].replace(chr(10), ' | ')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--limit", type=int, default=8)
    args = ap.parse_args()
    asyncio.run(_run(args.models, args.limit))


if __name__ == "__main__":
    main()
