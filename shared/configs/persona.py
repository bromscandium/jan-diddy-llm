from shared.configs.base import BaseConfig


class PersonaSettings(BaseConfig):
    PERSONA_FORMAT: str = "flat"
    PERSONA_SPEAKER_ID: str = "user0"
    PERSONA_DISPLAY: str = "persona"
    MOOD_TOKENS: bool = True
    GAP_THRESHOLD_MIN: int = 30
    TEMPORAL_NOTE: bool = True
    TEMPORAL_TZ: str = "Europe/Bratislava"
    REPLY_MARKERS: bool = True
