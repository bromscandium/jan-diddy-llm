from shared.configs.base import BaseConfig


class ServingSettings(BaseConfig):
    MODEL_BACKEND: str = "ollama"

    OLLAMA_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "jan-diddy"
    OLLAMA_KEEP_ALIVE: str = "0"
    OLLAMA_THINK: bool | None = None

    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-flash-latest"

    DATABASE_URL: str | None = None
    RAG_ENABLED: bool = False
    RAG_TOP_K: int = 4
    RAG_MIN_SIM: float = 0.35
    RAG_MIN_SCORE: int = 3
    RAG_BACKFILL: int = 5
    EMBED_MODEL: str = "bge-m3"

    MEMORY_ENABLED: bool = False
    MEMORY_DAYS: int = 3

    MAX_CONTEXT_MESSAGES: int = 100
    CONTEXT_MESSAGES: int = 14
    MAX_REPLY_TOKENS: int = 40
    TEMPERATURE: float = 0.6
    TEMP_MIN: float = 0.45
    TEMP_MAX: float = 0.9
    TEMP_PLAYFUL_STEP: float = 0.06
    TEMP_SERIOUS_STEP: float = 0.07
    TEMP_SIGNAL_CAP: int = 4
    TEMP_QUESTION_WEIGHT: int = 2
    TOP_P: float = 0.9
    TOP_K: int = 40
    REPEAT_PENALTY: float = 1.3
    REQUEST_TIMEOUT: float = 120.0

    NUM_CANDIDATES: int = 2
    RERANK_MIN_LEN: int = 8
    RERANK_MAX_LEN: int = 90
    RERANK_LONG_PENALTY: float = -0.05
    RERANK_SIM_WEIGHT: float = 0.5
    RERANK_LEARNED: bool = False
    RERANK_MODEL_FILE: str = "datasets/reranker/model.json"
    RERANK_CAPTURE: bool = False
    RERANK_CAPTURE_FILE: str = "datasets/reranker/pending.jsonl"

    REACT_EMOJIS: list[str] = ["🔥", "👍", "👎", "❤️", "🥰", "😁", "🤔", "🤯", "😢", "💯", "🤣", "👀"]
    REACT_TEMPERATURE: float = 0.4

    CAPTION_ENABLED: bool = True
    VISION_MODEL: str = "moondream"
    VISION_MAX_PX: int = 768
    VISION_MAX_BYTES: int = 8_000_000
    VISION_KEEP_ALIVE: str = "5m"
    VISION_TEMPERATURE: float = 0.1

    ENGINE_SECRET: str | None = None
