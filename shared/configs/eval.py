from shared.configs.base import BaseConfig


class EvalSettings(BaseConfig):
    ENGINE_URL: str = "http://localhost:8000"
    EVAL_N: int = 20
    EVAL_MIN_RATING: int = 4
    EVAL_CHAT_ID: int = 0
    EVAL_MODELS: list[str] = ["gemma4:12b", "jan-diddy-v5"]
