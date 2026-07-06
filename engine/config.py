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

    MAX_CONTEXT_MESSAGES: int = 100
    MAX_REPLY_TOKENS: int = 128
    TEMPERATURE: float = 0.9
    REQUEST_TIMEOUT: float = 120.0

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = EngineSettings()
