import json

from eval._engine import call, path
from shared.logger import logger


def _flags(reply: str) -> str:
    marks = []
    if "@" in reply:
        marks.append("HAS_@")
    lines = [ln for ln in reply.splitlines() if ln.strip()]
    if len(lines) > 2:
        marks.append(f"{len(lines)}_LINES")
    if not reply.strip():
        marks.append("EMPTY")
    return " ".join(marks) or "ok"


def main() -> None:
    cases = json.load(open(path("eval", "data", "cases.json")))
    for case in cases:
        reply = call(
            case["messages"],
            chat_id=case.get("chat_id"),
            mode=case.get("mode", "spontaneous"),
            target=case.get("target"),
        )
        oneline = reply.replace("\n", " | ")
        logger.info(f"[{_flags(reply):<12}] {case['name']:<20} -> {oneline}")


if __name__ == "__main__":
    main()
