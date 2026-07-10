from shared.lexicon import first_match


def detect_mood(text: str) -> str:
    return first_match(text, "mood", "neutral")
