import argparse
import re
import subprocess
from pathlib import Path

from shared.configs import training as cfg
from shared.logger import logger

LOG_DIR = Path("training")
_METRIC = re.compile(r"\{'loss':[^}]*\}")
_TQDM = re.compile(r"(\d+)%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([^<]+)<([^,\]]+)")


def _logs() -> list[Path]:
    return sorted(LOG_DIR.glob("train_*.log"), key=lambda p: p.stat().st_mtime)


def _pick(version: str) -> tuple[Path | None, list[Path]]:
    logs = _logs()
    if not logs:
        return None, logs
    if version:
        for p in logs:
            if f"_{version}." in p.name:
                return p, logs
        return None, logs
    return logs[-1], logs


def _running() -> bool:
    r = subprocess.run(["pgrep", "-f", "training.run"], capture_output=True)
    return r.returncode == 0


def _checkpoints(version: str) -> tuple[int, int]:
    out = Path(f"{cfg.TRAIN_OUTPUT_ROOT}/outputs_{version}") if version else Path(cfg.sft_output)
    cps = list(out.glob("checkpoint-*")) if out.exists() else []
    steps = [int(p.name.split("-")[1]) for p in cps if p.name.split("-")[1].isdigit()]
    return len(cps), (max(steps) if steps else 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", "-v", default="", help="e.g. v4 (needed if multiple train_*.log)")
    ap.add_argument("--lines", "-n", type=int, default=15)
    ap.add_argument("--follow", "-f", action="store_true")
    args = ap.parse_args()

    log, logs = _pick(args.version)
    if log is None:
        names = [p.name for p in logs]
        logger.error(f"no matching training log in {LOG_DIR}/ (found: {names or 'none'})")
        return
    if len(logs) > 1 and not args.version:
        logger.info(f"multiple logs {[p.name for p in logs]} — select with --version vN; showing latest: {log.name}")

    if args.follow:
        subprocess.run(["tail", "-n", str(args.lines), "-F", str(log)])
        return

    text = log.read_text(errors="ignore")
    version = re.search(r"_(v\d+)\.", log.name)
    version = version.group(1) if version else ""

    logger.info(f"log: {log.name}  ·  process running: {'YES' if _running() else 'no'}")
    tqdm_last = None
    for m in _TQDM.finditer(text):
        tqdm_last = m
    if tqdm_last:
        pct, step, total, elapsed, eta = tqdm_last.groups()
        logger.info(f"progress: step {step}/{total} ({pct}%)  ·  elapsed {elapsed.strip()}  ·  eta {eta.strip()}")
    metrics = _METRIC.findall(text)
    if metrics:
        logger.info(f"latest metrics: {metrics[-1]}")
    n_cp, last_cp = _checkpoints(version)
    logger.info(f"checkpoints ({version or 'current'}): {n_cp} saved, latest step {last_cp}")

    logger.info(f"--- last {args.lines} log lines ---")
    for ln in text.splitlines()[-args.lines:]:
        logger.info(ln)


if __name__ == "__main__":
    main()
