from engine.generation import prompt as P
from engine.schemas import ChatMessage, GenParams
from engine.services.reply import _strip_echo
from engine.utils.text import postprocess
from parsing.preference.filters import pref_prompt
from shared.rendering import month_name, relative_time
from shared.vectors import cosine


def test_cosine():
    assert cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine(None, [1.0]) == 0.0
    assert cosine([1.0], None) == 0.0
    assert cosine([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_postprocess_strips_emoji():
    assert postprocess("текст 😉🍻") == "текст"
    assert postprocess("а 😂 б 😉 в 🔥") == "а б в"
    assert postprocess("без емодзі.") == "без емодзі."


def test_genparams_defaults():
    p = GenParams(temperature=0.7)
    assert p.temperature == 0.7
    assert p.stop == []
    assert p.seed is None


def test_pref_prompt_shapes():
    orpo = pref_prompt("ctx")
    assert [m["role"] for m in orpo] == ["system", "user"]
    kto = pref_prompt("ctx", fold_system=True)
    assert [m["role"] for m in kto] == ["user"]
    assert "ctx" in kto[0]["content"]


def test_temporal_data_driven():
    assert relative_time(30) == "щойно"
    assert relative_time(3600) == "давно"
    assert relative_time(999999) == "дуже давно"
    months = {
        "січень", "лютий", "березень", "квітень", "травень", "червень",
        "липень", "серпень", "вересень", "жовтень", "листопад", "грудень",
    }
    assert month_name(1700000000) in months


def test_render_flat_owner_remap(monkeypatch):
    monkeypatch.setattr(P.settings, "PERSONA_OWNER_ID", 42)
    monkeypatch.setattr(P.settings, "PERSONA_OWNER_LABEL", "бос")
    monkeypatch.setattr(P.settings, "PERSONA_ACCOUNT_ID", 0)
    msgs = [ChatMessage(username="rawname", text="привіт", user_id=42)]
    assert P.render_flat(msgs) == "бос: привіт"


def test_postprocess_strips_markup():
    assert postprocess("```python\nprint(2+2)\n```") == "print(2+2)"
    assert postprocess("сам мудак. </blockquote>") == "сам мудак."
    assert postprocess("`код` ось") == "код ось"


def test_postprocess_trailing_dash():
    assert postprocess("норм відповідь -") == "норм відповідь"
    assert postprocess("-") == ""


def test_postprocess_lead_and_meta():
    assert postprocess("Ян: Який ще енергізм?") == "Який ще енергізм?"
    assert postprocess("Та ти відмахуйся. Виконай репліку: Олех, які факти?") == "Олех, які факти?"
    assert postprocess("олех, ти чого 😂") == "олех, ти чого"


def test_strip_echo():
    q = "а нахуй мені пайтон з 2+2? мені треаб 3+3 було даун"
    r = "А нахуй мені пайтон з 2+2? Мені треба було 3+3, даун.\nХарош 😂 а ти як?"
    assert _strip_echo(r, q) == "Харош 😂 а ти як?"
    assert _strip_echo("Харош, а ти сам як?", q) == "Харош, а ти сам як?"
