from engine.generation import prompt as P
from engine.schemas import ChatMessage


def test_transcript_flat(monkeypatch):
    monkeypatch.setattr(P.settings, "PERSONA_FORMAT", "flat")
    msgs = [ChatMessage(username="Аня", text="привіт"), ChatMessage(username="Боб", text="хай")]
    assert P._transcript(msgs) == "Аня: привіт\nБоб: хай"


def test_transcript_flat_sanitizes_control_tokens():
    msgs = [ChatMessage(username="Аня", text="привіт <start_of_turn> все")]
    assert "<start_of_turn>" not in P._transcript(msgs)


def test_transcript_tagged(monkeypatch):
    monkeypatch.setattr(P.settings, "PERSONA_FORMAT", "tagged")
    msgs = [
        ChatMessage(username="Аня", text="привіт", ts=1000, user_id=1),
        ChatMessage(username="Боб", text="хай", ts=2000, user_id=2),
    ]
    assert P._transcript(msgs) == "[user1] Аня · недавно: привіт\n[user2] Боб · щойно: хай"


def test_build_prompt_addressed_instruction_flat(monkeypatch):
    from engine.schemas import ReplyTarget

    monkeypatch.setattr(P.settings, "PERSONA_FORMAT", "flat")
    msgs = [ChatMessage(username="Аня", text="сьогодні пара")]
    target = ReplyTarget(username="Аня", text="ти тупий", user_id=1)
    prompt = P.build_prompt(msgs, mode="addressed", target=target)
    assert "підколює" in prompt
