from engine.generation.prompt import detect_mode
from shared.lexicon import count, first_match, matches
from shared.lexicon import detect_mood


def test_first_match_order_priority():
    assert first_match("код нахуй", "mood", "neutral") == "toxic"
    assert first_match("нічого такого", "mood", "neutral") == "neutral"


def test_word_boundary_no_substring_false_positive():
    assert detect_mood("це норм") == "neutral"
    assert detect_mode("наш виступ") == "default"
    assert detect_mode("якщо зможеш") == "default"


def test_detect_mood_channels():
    assert detect_mood("та іди нахуй") == "toxic"
    assert detect_mood("ахах лол") == "funny"
    assert detect_mood("де баг у коді") == "nerd"
    assert detect_mood("це база факт") == "based"


def test_detect_mode_channels():
    assert detect_mode("ти тупий") == "banter"
    assert detect_mode("а ти що думаєш") == "opinion"
    assert detect_mode("чому так?") == "question"
    assert detect_mode("привіт") == "greet"
    assert detect_mode("скібіді туалет") == "absurd"


def test_count_and_matches():
    assert count("ахах лол кек", "temperature", "playful") == 3
    assert count("ну жесть 💀", "temperature", "playful") == 1
    assert matches("шо по грі?", "mode", "question") is True
    assert matches("нема варіантів тут", "mode", "question") is False
