import re
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from shared.configs import training as cfg

SAVE_STEPS = 500
LOGGING_STEPS = 20
WARMUP_STEPS = 10

_TQDM = re.compile(r"(\d+)%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([^<]+)<([^,\]]+)(?:,\s*([0-9.]+)s/it)?")
_METRIC = re.compile(
    r"'loss':\s*'?([0-9.]+)'?.*?'grad_norm':\s*'?([0-9.eE+-]+)'?"
    r".*?'learning_rate':\s*'?([0-9.eE+-]+)'?.*?'epoch':\s*'?([0-9.]+)'?"
)
_WARN = re.compile(r".*(nan|out of memory|cuda error|traceback|runtimeerror|removed \d+).*", re.IGNORECASE)


@dataclass
class Snapshot:
    version: str = ""
    pid: str | None = None
    step: int | None = None
    total: int | None = None
    pct: float | None = None
    elapsed: str | None = None
    eta: str | None = None
    eta_clock: str | None = None
    rate: float | None = None
    losses: list[float] = field(default_factory=list)
    grad: str | None = None
    lr: str | None = None
    epoch: float | None = None
    best_loss: float | None = None
    best_step: int | None = None
    vram: tuple[int, int] | None = None
    gpu_util: int | None = None
    gpu_temp: int | None = None
    gpu_power: float | None = None
    n_ckpt: int = 0
    last_ckpt: int = 0
    ckpt_bytes: int = 0
    next_save: int | None = None
    disk_free: int | None = None
    stall_sec: float | None = None
    warnings: list[str] = field(default_factory=list)
    hparams: dict = field(default_factory=dict)


def _pid() -> str | None:
    r = subprocess.run(["pgrep", "-f", "training.run"], capture_output=True, text=True)
    return r.stdout.split()[0] if r.returncode == 0 and r.stdout.strip() else None


def _gpu() -> tuple[tuple[int, int], int, int, float] | None:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        used, total, util, temp, power = (x.strip() for x in r.stdout.splitlines()[0].split(","))
        return (int(used), int(total)), int(util), int(temp), float(power)
    except Exception:
        return None


def _output_dir(version: str) -> Path:
    return Path(f"{cfg.TRAIN_OUTPUT_ROOT}/outputs_{version}") if version else Path(cfg.sft_output)


def _checkpoints(out: Path) -> tuple[int, int, int]:
    cps = list(out.glob("checkpoint-*")) if out.exists() else []
    steps = [int(p.name.split("-")[1]) for p in cps if p.name.split("-")[1].isdigit()]
    size = sum(f.stat().st_size for p in cps for f in p.rglob("*") if f.is_file())
    return len(cps), (max(steps) if steps else 0), size


def _eta_clock(eta: str) -> str | None:
    parts = [int(x) for x in eta.strip().split(":") if x.isdigit()]
    if not parts:
        return None
    secs = 0
    for p in parts:
        secs = secs * 60 + p
    try:
        return (datetime.now() + timedelta(seconds=secs)).strftime("%H:%M")
    except (ValueError, OverflowError):
        return None


def _hparams() -> dict:
    return {
        "seq": cfg.TRAIN_MAX_SEQ,
        "batch": f"{cfg.SFT_BATCH_SIZE}×{cfg.SFT_GRAD_ACCUM}",
        "eff_batch": cfg.SFT_BATCH_SIZE * cfg.SFT_GRAD_ACCUM,
        "lr": cfg.SFT_LR,
        "lora_r": cfg.TRAIN_LORA_R,
        "samples": cfg.SFT_MAX_SAMPLES,
        "epochs": cfg.SFT_EPOCHS,
    }


def collect(log: Path) -> Snapshot:
    text = log.read_text(errors="ignore")
    m = re.search(r"_(v\d+)\.", log.name)
    version = m.group(1) if m else ""
    s = Snapshot(version=version, pid=_pid(), hparams=_hparams())

    tqs = list(_TQDM.finditer(text))
    if tqs:
        pct, step, total, elapsed, eta, rate = tqs[-1].groups()
        s.pct = float(pct)
        s.step, s.total = int(step), int(total)
        s.elapsed, s.eta = elapsed.strip(), eta.strip()
        s.eta_clock = _eta_clock(eta)
        s.rate = float(rate) if rate else None
        s.next_save = SAVE_STEPS - (s.step % SAVE_STEPS) if s.step else None

    ms = _METRIC.findall(text)
    if ms:
        s.losses = [float(x[0]) for x in ms]
        _, s.grad, s.lr, epoch = ms[-1]
        s.epoch = float(epoch)
        s.best_loss = min(s.losses)
        s.best_step = (s.losses.index(s.best_loss) + 1) * LOGGING_STEPS

    gpu = _gpu()
    if gpu:
        s.vram, s.gpu_util, s.gpu_temp, s.gpu_power = gpu

    out = _output_dir(version)
    s.n_ckpt, s.last_ckpt, s.ckpt_bytes = _checkpoints(out)
    try:
        s.disk_free = shutil.disk_usage(out if out.exists() else Path(".")).free
    except OSError:
        s.disk_free = None

    try:
        s.stall_sec = datetime.now().timestamp() - log.stat().st_mtime
    except OSError:
        s.stall_sec = None

    seen: set[str] = set()
    for line in text.splitlines():
        if _WARN.match(line):
            key = line.strip()[:80]
            if key not in seen:
                seen.add(key)
                s.warnings.append(line.strip())
    s.warnings = s.warnings[-4:]
    return s
