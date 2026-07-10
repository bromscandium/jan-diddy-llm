from pydantic_settings import BaseSettings, SettingsConfigDict


class EngineSettings(BaseSettings):
    MODEL_BACKEND: str = "ollama"

    OLLAMA_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "jan-diddy"
    OLLAMA_KEEP_ALIVE: str = "0"

    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-flash-latest"

    DATABASE_URL: str | None = None
    RAG_ENABLED: bool = False
    RAG_TOP_K: int = 4
    RAG_CANDIDATES: int = 50
    RAG_MIN_SIM: float = 0.35
    RAG_MIN_SCORE: int = 3
    RAG_BACKFILL: int = 5
    EMBED_MODEL: str = "bge-m3"

    MAX_CONTEXT_MESSAGES: int = 100
    CONTEXT_MESSAGES: int = 8
    MAX_REPLY_TOKENS: int = 40
    TEMPERATURE: float = 0.6
    TEMP_MIN: float = 0.45
    TEMP_MAX: float = 0.9
    TOP_P: float = 0.9
    TOP_K: int = 40
    REPEAT_PENALTY: float = 1.3
    REQUEST_TIMEOUT: float = 120.0

    NUM_CANDIDATES: int = 2
    RERANK_MIN_LEN: int = 8
    RERANK_MAX_LEN: int = 90

    PERSONA_FORMAT: str = "flat"
    PERSONA_SPEAKER_ID: str = "user768717304"
    PERSONA_DISPLAY: str = "bromscandium"
    GAP_THRESHOLD_MIN: int = 30
    MOOD_TOKENS: bool = True

    ENGINE_SECRET: str | None = None

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = EngineSettings()
