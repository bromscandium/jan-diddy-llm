from engine.generation import prompt as P
from engine.schemas import ChatMessage
from parsing.sft import build_finetune as BF

CONTEXT = [
    {"ts": 1000, "from_id": "user1", "from": "Аня", "text": "привіт"},
    {"ts": 2000, "from_id": "user2", "from": "Боб", "text": "як діла"},
    {"ts": 5000, "from_id": "user1", "from": "Аня", "text": "нормас"},
]
EXPECTED = (
    "[user1] Аня · 1 год тому: привіт\n"
    "[user2] Боб · 50 хв тому: як діла\n"
    "— пауза 50 хв —\n"
    "[user1] Аня · щойно: нормас"
)


def test_build_finetune_render_matches_expected():
    anchor = max(c["ts"] for c in CONTEXT)
    assert BF._render_context(CONTEXT, anchor) == EXPECTED


def test_engine_transcript_matches_build(monkeypatch):
    monkeypatch.setattr(P.settings, "PERSONA_FORMAT", "tagged")
    msgs = [
        ChatMessage(username=c["from"], text=c["text"], ts=c["ts"], user_id=int(c["from_id"][4:]))
        for c in CONTEXT
    ]
    anchor = max(c["ts"] for c in CONTEXT)
    assert P._transcript(msgs) == BF._render_context(CONTEXT, anchor) == EXPECTED
