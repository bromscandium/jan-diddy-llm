from shared.rendering import (
    gap_marker,
    relative_time,
    render_line,
    speaker_label,
    strip_speaker_prefix,
    target_line,
)


def test_speaker_label():
    assert speaker_label("user5", "Аня") == "[user5] Аня"
    assert speaker_label(None, "Аня") == "[user0] Аня"


def test_relative_time():
    assert relative_time(10) == "щойно"
    assert relative_time(120) == "2 хв тому"
    assert relative_time(3600) == "1 год тому"
    assert relative_time(90000) == "1 дн тому"


def test_gap_marker():
    assert gap_marker(3000) == "— пауза 50 хв —"
    assert gap_marker(-5) == "— пауза 0 хв —"


def test_render_line_with_and_without_ts():
    assert render_line("user1", "Аня", 1000, 5000, "хай") == "[user1] Аня · 1 год тому: хай"
    assert render_line("user1", "Аня", None, None, "хай") == "[user1] Аня: хай"


def test_target_line_mood():
    assert target_line("user1", "Аня", "текст", mood="funny") == "[user1 mood:funny] Аня: текст"
    assert target_line("user1", "Аня", "текст") == "[user1] Аня: текст"


def test_strip_speaker_prefix():
    assert strip_speaker_prefix("[user1] Аня: привіт всім") == "привіт всім"
    assert strip_speaker_prefix("[user1 mood:funny] Аня: ор") == "ор"


def test_strip_speaker_prefix_leaves_media_and_plain():
    assert strip_speaker_prefix("[стікер]: смішно") == "[стікер]: смішно"
    assert strip_speaker_prefix("просто текст") == "просто текст"
