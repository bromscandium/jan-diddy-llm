from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DATASET_DIR: Path = Path("datasets")

    MIN_MESSAGE_LEN: int = 2

    CONTEXT_WINDOW: int = 6
    REPLY_CHAIN_DEPTH: int = 6
    CONTEXT_BUDGET_MESSAGES: int = 12
    GAP_THRESHOLD_MIN: int = 30
    PERSONA_SPEAKER_ID: str = "user768717304"
    PERSONA_DISPLAY: str = "bromscandium"
    MOOD_TOKENS: bool = True
    TOPIC_MIN_MESSAGES: int = 500
    VAL_RATIO: float = 0.02

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_nested_delimiter="__")

    @property
    def dirty_dir(self) -> Path:
        return self.DATASET_DIR / "dirty"

    @property
    def clean_dir(self) -> Path:
        return self.DATASET_DIR / "clean"

    @property
    def finetune_dir(self) -> Path:
        return self.DATASET_DIR / "finetune"


settings = Settings()
