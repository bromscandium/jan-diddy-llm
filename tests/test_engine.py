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
    assert "Ян Дідді" in prompt


def test_generate_reply(monkeypatch):
    class FakeProvider:
        async def generate(self, prompt, temperature=None, seed=None, prime=None):
            return "норм"

    monkeypatch.setattr("engine.services.reply.get_provider", lambda: FakeProvider())
    monkeypatch.setattr("engine.services.reply.settings.NUM_CANDIDATES", 1)
    monkeypatch.setattr("engine.utils.security.settings.ENGINE_SECRET", "")
    resp = client.post("/v1/text", json={"messages": [{"username": "a", "text": "шо як"}]})
    assert resp.status_code == 200
    assert resp.json()["reply"] == "норм"


def test_sanitize_image():
    import io

    from PIL import Image

    from engine.utils.image import sanitize

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, "PNG")
    assert sanitize(buf.getvalue()) is not None
    assert sanitize(b"not an image") is None
    assert sanitize(b"") is None
