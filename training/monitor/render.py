from training.monitor import widgets
from training.monitor.collect import Snapshot, collect

_GROUPS = [
    [widgets.header, widgets.hparams],
    [widgets.progress],
    [widgets.loss, widgets.optim, widgets.throughput],
    [widgets.gpu],
    [widgets.checkpoints],
    [widgets.health],
]


def render(s: Snapshot) -> str:
    blocks = []
    for group in _GROUPS:
        rendered = [w(s) for w in group]
        rendered = [r for r in rendered if r]
        if rendered:
            blocks.append("\n".join(rendered))
    return "\n\n".join(blocks)


def snapshot_text(log) -> str:
    return render(collect(log))
