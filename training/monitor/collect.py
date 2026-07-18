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
class Progress:
    step: int | None = None
    total: int | None = None
    pct: float | None = None
    elapsed: str | None = None
    eta: str | None = None
    eta_clock: str | None = None
    rate: float | None = None
    next_save: int | None = None


@dataclass
class Loss:
    losses: list[float] = field(default_factory=list)
    best_loss: float | None = None
    best_step: int | None = None


@dataclass
class Optim:
    grad: str | None = None
    lr: str | None = None
    epoch: float | None = None


@dataclass
class Gpu:
    vram: tuple[int, int] | None = None
    util: int | None = None
    temp: int | None = None
    power: float | None = None


@dataclass
class Ckpt:
    n: int = 0
    last: int = 0
    bytes: int = 0
    disk_free: int | None = None


@dataclass
class Health:
    stall_sec: float | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class Snapshot:
    version: str = ""
    pid: str | None = None
    hparams: dict = field(default_factory=dict)
    progress: Progress = field(default_factory=Progress)
    loss: Loss = field(default_factory=Loss)
    optim: Optim = field(default_factory=Optim)
    gpu: Gpu = field(default_factory=Gpu)
    ckpt: Ckpt = field(default_factory=Ckpt)
    health: Health = field(default_factory=Health)


def _pid() -> str | None:
    r = subprocess.run(["pgrep", "-f", "training.run"], capture_output=True, text=True)
    return r.stdout.split()[0] if r.returncode == 0 and r.stdout.strip() else None


def _gpu() -> Gpu:
    g = Gpu()
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        used, total, util, temp, power = (x.strip() for x in r.stdout.splitlines()[0].split(","))
        g.vram = (int(used), int(total))
        g.util, g.temp, g.power = int(util), int(temp), float(power)
    except Exception:
        pass
    return g


def _output_dir(version: str) -> Path:
    return Path(f"{cfg.TRAIN_OUTPUT_ROOT}/outputs_{version}") if version else Path(cfg.sft_output)


def _checkpoints(out: Path) -> Ckpt:
    c = Ckpt()
    cps = list(out.glob("checkpoint-*")) if out.exists() else []
    steps = [int(p.name.split("-")[1]) for p in cps if p.name.split("-")[1].isdigit()]
    c.n = len(cps)
    c.last = max(steps) if steps else 0
    c.bytes = sum(f.stat().st_size for p in cps for f in p.rglob("*") if f.is_file())
    try:
        c.disk_free = shutil.disk_usage(out if out.exists() else Path(".")).free
    except OSError:
        c.disk_free = None
    return c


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


def _progress(text: str) -> Progress:
    p = Progress()
    tqs = list(_TQDM.finditer(text))
    if tqs:
        pct, step, total, elapsed, eta, rate = tqs[-1].groups()
        p.pct = float(pct)
        p.step, p.total = int(step), int(total)
        p.elapsed, p.eta = elapsed.strip(), eta.strip()
        p.eta_clock = _eta_clock(eta)
        p.rate = float(rate) if rate else None
        p.next_save = SAVE_STEPS - (p.step % SAVE_STEPS) if p.step else None
    return p


def _metrics(text: str) -> tuple[Loss, Optim]:
    loss, optim = Loss(), Optim()
    ms = _METRIC.findall(text)
    if ms:
        loss.losses = [float(x[0]) for x in ms]
        _, optim.grad, optim.lr, epoch = ms[-1]
        optim.epoch = float(epoch)
        loss.best_loss = min(loss.losses)
        loss.best_step = (loss.losses.index(loss.best_loss) + 1) * LOGGING_STEPS
    return loss, optim


def _warnings(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for line in text.splitlines():
        if _WARN.match(line):
            key = line.strip()[:80]
            if key not in seen:
                seen.add(key)
                out.append(line.strip())
    return out[-4:]


def _stall(log: Path) -> float | None:
    try:
        return datetime.now().timestamp() - log.stat().st_mtime
    except OSError:
        return None


def collect(log: Path) -> Snapshot:
    text = log.read_text(errors="ignore")
    m = re.search(r"_(v\d+)\.", log.name)
    version = m.group(1) if m else ""
    loss, optim = _metrics(text)
    return Snapshot(
        version=version,
        pid=_pid(),
        hparams=_hparams(),
        progress=_progress(text),
        loss=loss,
        optim=optim,
        gpu=_gpu(),
        ckpt=_checkpoints(_output_dir(version)),
        health=Health(stall_sec=_stall(log), warnings=_warnings(text)),
    )
