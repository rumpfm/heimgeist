"""The chat window: every saved checkpoint of every project, and its answers written token by token."""

import json

from test_data import app  # noqa: F401  (a fixture)
from test_finetune import base_project  # noqa: F401  (a fixture)


def _ask(client, ck, **kw):
    body = {"run": ck["run"], "version": ck["version"], "messages": [{"role": "user", "content": "the cat"}],
            "max_tokens": 12, "seed": 3, **kw}
    r = client.post("/api/chat", json=body)
    return r, [json.loads(line) for line in r.text.splitlines()] if r.status_code == 200 else []


def test_chat_with_any_checkpoint(app, base_project):  # noqa: F811
    client, _ = app
    cks = client.get("/api/chat/checkpoints").json()
    assert cks and {c["run"] for c in cks} == {base_project}  # the checkpoints saved while it trained
    ck = cks[0]
    assert ck["params"] > 0 and ck["context"] and ck["label"]
    assert ck["project_name"] and ck["phase"] == "pretraining" and not ck["conversation"]

    r, items = _ask(client, ck, mode="complete")
    assert r.status_code == 200 and items[0]["start"] and items[-1]["done"]
    text = "".join(i.get("text", "") for i in items)
    assert items[-1]["tokens"] <= 12 and (text or items[-1]["tokens"] == 0)
    _, again = _ask(client, ck, mode="complete")
    assert "".join(i.get("text", "") for i in again) == text  # the same seed gives the same answer

    _, greedy = _ask(client, ck, mode="complete", sampling="greedy", seed=None)
    _, greedy2 = _ask(client, ck, mode="complete", sampling="greedy", seed=None)
    assert greedy == greedy2 or [i for i in greedy if "text" in i] == [i for i in greedy2 if "text" in i]

    # Conversations are written as in training; earlier turns go with the question.
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
               {"role": "user", "content": "the dog"}]
    r, items = _ask(client, ck, mode="chat", sampling="top_k", top_k=5, messages=history)
    assert r.status_code == 200 and items[-1]["done"]

    assert _ask(client, ck, messages=[{"role": "assistant", "content": "x"}])[0].status_code == 400
    assert _ask(client, {**ck, "version": "0099"})[0].status_code == 400
    assert _ask(client, ck, temperature=9)[0].status_code == 422
