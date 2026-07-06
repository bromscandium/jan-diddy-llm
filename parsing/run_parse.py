"""Parse every raw export in datasets/dirty/ into datasets/clean/<name>_vN.jsonl.

Usage: poetry run python -m parsing.run_parse
"""

from pathlib import Path

from parsing.parse_export import parse_export
from shared.config import settings
from shared.logger import logger


def _next_version(clean_dir: Path, base: str) -> int:
    return len(list(clean_dir.glob(f"{base}_v*.jsonl"))) + 1


def main() -> None:
    dirty = settings.dirty_dir
    if not dirty.exists():
        logger.warning(f"{dirty} does not exist — put Telegram exports there (see README).")
        return
    settings.clean_dir.mkdir(parents=True, exist_ok=True)

    exports = [d for d in sorted(dirty.iterdir()) if d.is_dir()]
    if not exports:
        logger.warning(f"No export folders in {dirty}")
        return

    for export_dir in exports:
        base = export_dir.name
        version = _next_version(settings.clean_dir, base)
        out_jsonl = settings.clean_dir / f"{base}_v{version}.jsonl"
        out_log = settings.clean_dir / f"{base}_v{version}.log"
        parse_export(export_dir, out_jsonl, out_log)


if __name__ == "__main__":
    main()
