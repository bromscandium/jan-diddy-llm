from pathlib import Path

from shared.configs.base import BaseConfig


class DatasetSettings(BaseConfig):
    DATASET_DIR: Path = Path("datasets")
    MIN_MESSAGE_LEN: int = 2
    CONTEXT_WINDOW: int = 6
    REPLY_CHAIN_DEPTH: int = 6
    CONTEXT_BUDGET_MESSAGES: int = 12
    TOPIC_MIN_MESSAGES: int = 500
    VAL_RATIO: float = 0.02
    BOT_EXCLUDE_ID: str = "user8150451385"
    PERSONA_OVERSAMPLE: int = 3
    BURST_WINDOW_SEC: int = 90
    BURST_MAX: int = 3

    @property
    def dirty_dir(self) -> Path:
        return self.DATASET_DIR / "dirty"

    @property
    def clean_dir(self) -> Path:
        return self.DATASET_DIR / "clean"

    @property
    def finetune_dir(self) -> Path:
        return self.DATASET_DIR / "finetune"
