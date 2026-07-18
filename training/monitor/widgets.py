from training.monitor.collect import Snapshot

DIM = "\x1b[2m"
CYAN = "\x1b[36m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
RED = "\x1b[31m"
BOLD = "\x1b[1m"
RST = "\x1b[0m"

_SPARK = "▁▂▃▄▅▆▇█"


def _bar(pct: float, width: int = 28, color: str = GREEN) -> str:
    fill = int(round(pct / 100 * width))
    return color + "█" * fill + DIM + "░" * (width - fill) + RST


def _spark(values: list[float]) -> str:
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    span = hi - lo or 1.0
    return "".join(_SPARK[min(len(_SPARK) - 1, int((v - lo) / span * (len(_SPARK) - 1)))] for v in values)


def _human_bytes(n: int) -> str:
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024:
            return f"{x:.0f}{unit}" if unit == "B" else f"{x:.1f}{unit}"
        x /= 1024
    return f"{x:.1f}PB"


def _fmt_lr(lr: str) -> str:
    try:
        return f"{float(lr):.2e}"
    except (ValueError, TypeError):
        return str(lr)


def header(s: Snapshot) -> str:
    dot = f"{GREEN}●{RST} running {DIM}(pid {s.pid}){RST}" if s.pid else f"{RED}●{RST} {DIM}not running{RST}"
    return f"{BOLD}jan-diddy · SFT {s.version or '?'}{RST}   {dot}"


def hparams(s: Snapshot) -> str | None:
    h = s.hparams
    if not h:
        return None
    return (
        f"{DIM}seq {h['seq']} · batch {h['batch']}={h['eff_batch']} · "
        f"lr {_fmt_lr(str(h['lr']))} · lora r{h['lora_r']} · {h['samples']} samples · {h['epochs']}ep{RST}"
    )


def progress(s: Snapshot) -> str | None:
    p = s.progress
    if p.pct is None:
        return f"{YELLOW}no training steps yet (loading / tokenizing){RST}"
    rate = f"{p.rate:.2f}s/it" if p.rate else "?"
    clock = f"{DIM}→ {p.eta_clock}{RST}   " if p.eta_clock else ""
    return (
        f"{DIM}progress{RST}  {_bar(p.pct)}  {BOLD}{p.pct:.0f}%{RST}  {CYAN}{p.step}{RST}/{p.total}\n"
        f"{DIM}elapsed {RST}{p.elapsed:<12}{DIM}eta {RST}{p.eta:<11}{clock}{DIM}{rate}{RST}"
    )


def loss(s: Snapshot) -> str | None:
    lo = s.loss
    if not lo.losses:
        return None
    cur, first = lo.losses[-1], lo.losses[0]
    delta = cur - first
    arrow = f"{GREEN}▼{RST}" if delta < 0 else f"{RED}▲{RST}"
    spark = _spark(lo.losses[-30:])
    out = f"{DIM}loss    {RST}{BOLD}{cur:.3f}{RST}  {arrow} {DIM}from {first:.3f} (Δ{delta:+.3f}){RST}"
    if spark:
        out += f"\n{DIM}trend   {RST}{CYAN}{spark}{RST}  {DIM}best {lo.best_loss:.3f} @ step {lo.best_step}{RST}"
    return out


def optim(s: Snapshot) -> str | None:
    o = s.optim
    if o.lr is None:
        return None
    return f"{DIM}lr {RST}{_fmt_lr(o.lr):<11}{DIM}grad {RST}{str(o.grad):<9}{DIM}epoch {RST}{o.epoch:.2f}"


def throughput(s: Snapshot) -> str | None:
    if not s.progress.rate or not s.hparams:
        return None
    eff = s.hparams["eff_batch"]
    sps = eff / s.progress.rate
    tps = sps * s.hparams["seq"]
    return f"{DIM}speed   {RST}{sps:.2f} samp/s · {DIM}~{tps / 1000:.1f}k tok/s{RST}"


def gpu(s: Snapshot) -> str | None:
    if not s.gpu.vram:
        return None
    used, total = s.gpu.vram
    pct = 100 * used / total
    col = RED if pct > 95 else YELLOW if pct > 85 else GREEN
    line = f"{DIM}gpu     {RST}{col}{used}{RST}/{total} MiB {DIM}({pct:.0f}%){RST}"
    if s.gpu.util is not None:
        line += f"  {DIM}util {RST}{s.gpu.util}%  {DIM}{s.gpu.temp}°C  {s.gpu.power:.0f}W{RST}"
    return line


def checkpoints(s: Snapshot) -> str | None:
    line = f"{DIM}ckpt    {RST}{s.ckpt.n} saved · latest step {s.ckpt.last} · {DIM}{_human_bytes(s.ckpt.bytes)}{RST}"
    extra = []
    if s.progress.next_save is not None:
        extra.append(f"next save in {s.progress.next_save}")
    if s.ckpt.disk_free is not None:
        extra.append(f"disk free {_human_bytes(s.ckpt.disk_free)}")
    if extra:
        line += f"\n{DIM}        {' · '.join(extra)}{RST}"
    return line


def health(s: Snapshot) -> str | None:
    parts = []
    if s.health.stall_sec is not None and s.pid and s.health.stall_sec > 120:
        parts.append(f"{RED}⚠ log stale {s.health.stall_sec:.0f}s — training may be stuck{RST}")
    for w in s.health.warnings:
        low = w.lower()
        col = GREEN if "removed" in low else RED
        parts.append(f"{col}⚠ {w[:100]}{RST}")
    return "\n".join(parts) if parts else None
