from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Root for all data (see README). Holds dirty/, clean/ and finetune/.
    DATASET_DIR: Path = Path("datasets")

    # Cleaning
    MIN_MESSAGE_LEN: int = 2  # drop messages shorter than this (chars)

    # Fine-tune pair building
    CONTEXT_WINDOW: int = 6  # preceding in-topic messages used as context
    REPLY_CHAIN_DEPTH: int = 6  # max depth when walking reply chains
    VAL_RATIO: float = 0.02  # share of pairs held out into val.jsonl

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
