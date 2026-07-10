from parsing.sft import build_finetune as BF


def test_render_context_no_gap_on_zero_ts():
    ctx = [
        {"ts": 0, "from_id": "user1", "from": "Аня", "text": "a"},
        {"ts": 100000, "from_id": "user2", "from": "Боб", "text": "b"},
    ]
    out = BF._render_context(ctx, anchor_ts=100000)
    assert "пауза" not in out


def test_build_context_reply_chain_pulls_root_outside_window():
    msgs = [
        {"id": 1, "ts": 10, "topic": "T", "from_id": "user1", "from": "A", "text": "root", "reply_to": None},
        {"id": 2, "ts": 20, "topic": "T", "from_id": "user2", "from": "B", "text": "m2", "reply_to": None},
        {"id": 3, "ts": 30, "topic": "T", "from_id": "user3", "from": "C", "text": "m3", "reply_to": None},
        {"id": 4, "ts": 40, "topic": "T", "from_id": "user4", "from": "D", "text": "m4", "reply_to": None},
        {"id": 5, "ts": 50, "topic": "T", "from_id": "user5", "from": "E", "text": "m5", "reply_to": None},
        {"id": 6, "ts": 60, "topic": "T", "from_id": "user6", "from": "F", "text": "m6", "reply_to": None},
        {"id": 7, "ts": 70, "topic": "T", "from_id": "user7", "from": "G", "text": "m7", "reply_to": None},
        {"id": 8, "ts": 80, "topic": "T", "from_id": "user1", "from": "A", "text": "leaf", "reply_to": 1},
    ]
    by_id = {m["id"]: m for m in msgs}
    i = len(msgs) - 1
    ids = [c["id"] for c in BF._build_context(msgs[i], msgs, i, by_id)]
    assert 1 in ids
    assert ids == sorted(ids)
