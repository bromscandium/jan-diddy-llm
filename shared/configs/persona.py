from shared.configs.base import BaseConfig


class PersonaSettings(BaseConfig):
    PERSONA_FORMAT: str = "flat"
    PERSONA_SPEAKER_ID: str = "user0"
    PERSONA_DISPLAY: str = "persona"
    PERSONA_ACCOUNT_ID: int = 0
    MOOD_TOKENS: bool = True
    GAP_THRESHOLD_MIN: int = 30
    TEMPORAL_NOTE: bool = True
    TEMPORAL_TZ: str = "Europe/Bratislava"
    REPLY_MARKERS: bool = True
    REPLY_PARENT_HINT: bool = False
    CONTEXT_THREAD_FOCUS: bool = False
    CONTEXT_TAIL: int = 6
    PERSONA_OWNER_ID: int = 0
    PERSONA_OWNER_LABEL: str = ""
    PERSONA_OWNER_SPEAKER_ID: str = "user0owner"
    REPLY_OPT_OUT: bool = False
