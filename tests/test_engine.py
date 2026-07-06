from fastapi.testclient import TestClient

from engine.generation.prompt import build_prompt
from engine.main import app
from engine.schemas import ChatMessage

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_build_prompt_contains_transcript_and_persona():
    msgs = [ChatMessage(username="Вадим", text="привіт"), ChatMessage(username="Боб", text="як діла")]
    prompt = build_prompt(msgs)
    assert "Вадим: привіт" in prompt
    assert "Боб: як діла" in prompt
    assert "геймер" in prompt


def test_generate_reply(monkeypatch):
    class FakeBackend:
        async def generate(self, prompt: str) -> str:
            return "норм"

    monkeypatch.setattr("engine.api.routes.get_backend", lambda: FakeBackend())
    resp = client.post("/v1/generate-reply", json={"messages": [{"username": "a", "text": "шо як"}]})
    assert resp.status_code == 200
    assert resp.json()["reply"] == "норм"
