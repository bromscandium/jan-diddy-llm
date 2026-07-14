from datetime import datetime
from zoneinfo import ZoneInfo

from shared.identity import mentioned_user_ids, resolve_handle
from shared.rendering import (
    day_of_week,
    gap_marker,
    relative_time,
    render_line,
    speaker_label,
    strip_speaker_prefix,
    target_line,
    temporal_note,
    time_of_day,
)


def test_speaker_label():
    assert speaker_label("user5", "Аня") == "[user5] Аня"
    assert speaker_label(None, "Аня") == "[user0] Аня"


def test_relative_time_word_buckets():
    assert relative_time(10) == "щойно"
    assert relative_time(600) == "недавно"
    assert relative_time(7200) == "давно"
    assert relative_time(200000) == "дуже давно"


def test_relative_time_has_no_digits():
    for d in (10, 600, 7200, 200000, 5, 3599, 3600, 86399, 86400):
        assert not any(ch.isdigit() for ch in relative_time(d))


def test_gap_marker():
    assert gap_marker(3000) == "— велика пауза —"
    assert gap_marker(-5) == "— велика пауза —"


def test_render_line_with_and_without_ts():
    assert render_line("user1", "Аня", 1000, 5000, "хай") == "[user1] Аня · давно: хай"
    assert render_line("user1", "Аня", None, None, "хай") == "[user1] Аня: хай"


def test_render_line_reply_marker():
    assert render_line("user2", "Боб", 1000, 5000, "ок", reply_to="Аня") == "[user2] Боб ↩Аня · давно: ок"
    assert render_line("user2", "Боб", None, None, "ок", reply_to="Аня") == "[user2] Боб ↩Аня: ок"


def test_target_line_mood():
    assert target_line("user1", "Аня", "текст", mood="funny") == "[user1 mood:funny] Аня: текст"
    assert target_line("user1", "Аня", "текст") == "[user1] Аня: текст"


def test_strip_speaker_prefix():
    assert strip_speaker_prefix("[user1] Аня: привіт всім") == "привіт всім"
    assert strip_speaker_prefix("[user1 mood:funny] Аня: ор") == "ор"


def test_strip_speaker_prefix_leaves_media_and_plain():
    assert strip_speaker_prefix("[стікер]: смішно") == "[стікер]: смішно"
    assert strip_speaker_prefix("просто текст") == "просто текст"


def test_time_of_day_dst():
    night = int(datetime(2026, 7, 1, 3, 0, tzinfo=ZoneInfo("Europe/Bratislava")).timestamp())
    noon = int(datetime(2026, 1, 15, 13, 0, tzinfo=ZoneInfo("Europe/Bratislava")).timestamp())
    assert time_of_day(night) == "ніч"
    assert time_of_day(noon) == "день"


def test_day_of_week():
    thu = int(datetime(2026, 1, 15, 13, 0, tzinfo=ZoneInfo("Europe/Bratislava")).timestamp())
    assert day_of_week(thu) == "четвер"


def test_temporal_note():
    noon = int(datetime(2026, 1, 15, 13, 0, tzinfo=ZoneInfo("Europe/Bratislava")).timestamp())
    assert temporal_note(noon) == "Зараз день, четвер, січень."
    assert temporal_note(0) == ""
    assert temporal_note(None) == ""


def test_mentions_no_match_is_empty():
    assert mentioned_user_ids("просто текст без згадок") == []
    assert mentioned_user_ids("") == []
    assert resolve_handle("@definitely_not_a_real_handle_xyz") is None
