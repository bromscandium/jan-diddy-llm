from engine.generation import prompt as P
from engine.schemas import ChatMessage
from parsing.sft import build_finetune as BF

CONTEXT = [
    {"ts": 1000, "from_id": "user1", "from": "Аня", "text": "привіт"},
    {"ts": 2000, "from_id": "user2", "from": "Боб", "text": "як діла"},
    {"ts": 5000, "from_id": "user1", "from": "Аня", "text": "нормас"},
]
EXPECTED = (
    "[user1] Аня · давно: привіт\n"
    "[user2] Боб · недавно: як діла\n"
    "— велика пауза —\n"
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


CHAIN = [
    {"id": 10, "ts": 1000, "from_id": "user1", "from": "Аня", "text": "питання", "reply_to": None},
    {"id": 11, "ts": 2000, "from_id": "user2", "from": "Боб", "text": "відповідь", "reply_to": 10},
]


def test_chain_marker_parity(monkeypatch):
    monkeypatch.setattr(P.settings, "PERSONA_FORMAT", "tagged")
    anchor = max(c["ts"] for c in CHAIN)
    bf = BF._render_context(CHAIN, anchor)
    msgs = [
        ChatMessage(
            username=c["from"], text=c["text"], ts=c["ts"],
            user_id=int(c["from_id"][4:]), message_id=c["id"], reply_to=c["reply_to"],
        )
        for c in CHAIN
    ]
    assert "↩Аня" in bf
    assert P._transcript(msgs) == bf
