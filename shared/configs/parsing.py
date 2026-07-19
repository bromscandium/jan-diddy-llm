from shared.configs.base import BaseConfig


class ParsingSettings(BaseConfig):
    OLLAMA_URL: str = "http://localhost:11434"
    EMBED_MODEL: str = "bge-m3"
    DATABASE_URL: str | None = None
    MAX_SEQ_LENGTH: int = 2048

    JUDGE_MODEL: str = "qwen2.5:7b"
    JUDGE_LIMIT: int = 0
    JUDGE_FILE: str = "datasets/judged.jsonl"

    DOSSIER_MODEL: str = "gemma4:e4b"
    DOSSIER_MIN_MESSAGES: int = 100
    DOSSIER_RECENT: int = 60
    DOSSIER_MAX_USERS: int = 50
    DOSSIER_MAX_LEN: int = 220

    MEMORY_MODEL: str = "gemma4:e4b"
    MEMORY_DAY_LIMIT: int = 400
    MEMORY_MAX_LEN: int = 400
    MEMORY_NUM_CTX: int = 16384

    PREF_MIN_REPLY_LEN: int = 3

    ORPO_GOOD_MIN: int = 4
    ORPO_BAD_MAX: int = -1
    ORPO_MAX_PER_USER: int = 40
    ORPO_FILE: str = "datasets/orpo/train.jsonl"

    KTO_GOOD_MIN: int = 4
    KTO_BAD_MAX: int = -1
    KTO_FILE: str = "datasets/kto/train.jsonl"

    DEDUP_IN: str = "datasets/finetune/train.jsonl"
    DEDUP_OUT: str = "datasets/finetune/train.dedup.jsonl"
    DEDUP_SIM: float = 0.97
    DEDUP_EMBED_MAX: int = 0

    PPL_MODEL: str = "unsloth/gemma-3-4b-it"
    PPL_IN: str = "datasets/finetune/train.jsonl"
    PPL_OUT: str = "datasets/finetune/train.ppl.jsonl"
    PPL_DROP_PCT: float = 5.0
