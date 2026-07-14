import argparse
import time
from pathlib import Path

from training.monitor import snapshot_text

LOG_DIR = Path("training")

_RED = "\x1b[31m"
_RST = "\x1b[0m"


def _pick(version: str) -> Path | None:
    logs = sorted(LOG_DIR.glob("train_*.log"), key=lambda p: p.stat().st_mtime)
    if version:
        return next((p for p in logs if f"_{version}." in p.name), None)
    return logs[-1] if logs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", "-v", default="", help="e.g. v5 (needed if multiple train_*.log)")
    ap.add_argument("--watch", "-w", type=int, metavar="SEC", help="refresh every SEC seconds in place")
    args = ap.parse_args()

    log = _pick(args.version)
    if log is None:
        print(f"{_RED}no matching training log in {LOG_DIR}/{_RST}")
        return

    if args.watch:
        try:
            while True:
                print("\x1b[2J\x1b[H" + snapshot_text(log), flush=True)
                time.sleep(args.watch)
        except KeyboardInterrupt:
            print()
        return

    print(snapshot_text(log))


if __name__ == "__main__":
    main()
