"""Questions and answers as one record: how they become tokens, and which tokens the model learns from.

A conversation record holds a question (field ``user``) and its answer (field ``assistant``). Heimgeist writes it
as one sequence, with the markers as token ids of their own, so no text can ever produce them:

    <|user|> question <|end|> <|assistant|> answer <|end|>

A conversation with several turns also holds them all (field ``messages``, alternating user and assistant, see
``normalize_messages``); ``user`` and ``assistant`` are then its first turn. Its turns follow each other:

    <|user|> q1 <|end|> <|assistant|> a1 <|end|> <|user|> q2 <|end|> <|assistant|> a2 <|end|>

The model reads every token, but it is trained and scored only on the answers and the <|end|> after each: it
learns to answer and to stop, not to make up questions. To ask a trained model, Heimgeist writes the conversation
so far the same way up to <|assistant|> and lets the model write until it produces <|end|>.

A mask marks the tokens that count: 1 for a token the model learns to predict, 0 for one it only reads. Plain
text records count in full.
"""

from __future__ import annotations

import json
from typing import Any

from heimgeist.core.tokenizers.model import ASSISTANT, END, USER, Tokenizer

QUESTION, ANSWER = "user", "assistant"  # field names of a conversation record
MESSAGES = "messages"  # all turns of a conversation with several: [{"role": "user"|"assistant", "content": …}]
ROLES = {"user": QUESTION, "human": QUESTION, "assistant": ANSWER, "gpt": ANSWER, "model": ANSWER, "bot": ANSWER,
         "system": "system"}
NO_MARKERS = ("The data holds questions and answers, but the tokenizer has no conversation markers: it was made "
              "before Heimgeist had them. Learn a new tokenizer, or prepare the data as plain texts.")
JOIN = "\n"  # between question and answer where a record is used as one text (tokenizer, statistics, search)


def is_conversation(record: dict[str, Any]) -> bool:
    return QUESTION in record and ANSWER in record


def turns(record: dict[str, Any]) -> list[tuple[str, str]]:
    """(question, answer) of every turn of a conversation record."""
    msgs = record.get(MESSAGES)
    if msgs:
        return [(q["content"], a["content"]) for q, a in zip(msgs[0::2], msgs[1::2], strict=False)]
    return [(record[QUESTION], record[ANSWER])]


def normalize_messages(value: Any) -> list[dict[str, str]] | None:
    """A list of messages as a conversation: alternating user and assistant, starting with the user and ending
    with an answer. Accepts the usual spellings ({"role", "content"}, or {"from", "value"} with human / gpt). A
    system message goes in front of the first question; messages of the same role in a row are joined; a first
    answer without a question and a last question without an answer are left out. None if no question with an
    answer remains."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if not isinstance(value, list):
        return None
    out: list[dict[str, str]] = []
    system: list[str] = []
    for m in value:
        if not isinstance(m, dict):
            return None
        role = ROLES.get(str(m.get("role", m.get("from", ""))).strip().lower())
        content = m.get("content", m.get("value"))
        if role is None or not isinstance(content, str):
            return None
        content = content.strip()
        if not content:
            continue
        if role == "system":
            system.append(content)
            continue
        if not out and role == ANSWER:
            continue
        if not out and system:
            content = "\n\n".join([*system, content])
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    if out and out[-1]["role"] == QUESTION:
        out.pop()
    return out or None


def message_uses(value: Any) -> list[str | None] | None:
    """What ``normalize_messages`` makes of each message of a list: "read" (a question, or a system message in
    front of the first question: the model reads it), "learned" (an answer: the model learns to write it) or None
    (left out: empty, an answer before any question, a system message after the first question, or anything after
    the last answer). None if the list is not a conversation at all."""
    if normalize_messages(value) is None:
        return None
    if isinstance(value, str):
        value = json.loads(value)
    uses: list[str | None] = []
    asked = False
    for m in value:
        role = ROLES.get(str(m.get("role", m.get("from", ""))).strip().lower())
        content = m.get("content", m.get("value"))
        if not content.strip():
            uses.append(None)
        elif role == "system":
            uses.append(None if asked else "read")
        elif role == QUESTION:
            asked = True
            uses.append("read")
        else:
            uses.append("learned" if asked else None)
    last = max(i for i, u in enumerate(uses) if u == "learned")
    return [u if i <= last else None for i, u in enumerate(uses)]


def messages_text(messages: list[dict[str, str]]) -> str:
    """A conversation as one plain text, as ``as_text`` writes a single turn."""
    return JOIN.join(m["content"] for m in messages)


def as_text(question: str, answer: str) -> str:
    """A conversation as one plain text: what the tokenizer learns from and what statistics count."""
    return f"{question}{JOIN}{answer}"


def supports(tok: Tokenizer) -> bool:
    """Whether the tokenizer has the conversation markers (tokenizers made before them do not)."""
    return all(m in tok.ids for m in (USER, ASSISTANT, END))


def question_ids(tok: Tokenizer, question: str) -> list[int]:
    """A question as the model saw questions in training, ending where its answer begins."""
    return [tok.ids[USER], *tok.encode(question), tok.ids[END], tok.ids[ASSISTANT]]


def encode_record(tok: Tokenizer, record: dict[str, Any], field: str = "text") -> tuple[list[int], list[int]]:
    """A record's tokens and its mask. A conversation counts only its answers and the <|end|> that closes each."""
    if not is_conversation(record):
        ids = tok.encode(record[field])
        return ids, [1] * len(ids)
    ids: list[int] = []
    mask: list[int] = []
    for question, answer in turns(record):
        q = question_ids(tok, question)
        a = [*tok.encode(answer), tok.ids[END]]
        ids += q + a
        mask += [0] * len(q) + [1] * len(a)
    return ids, mask


def conversation_ids(tok: Tokenizer, history: list[tuple[str, str]], question: str) -> list[int]:
    """Earlier turns and a new question, as the model saw conversations in training, ending where the answer to
    the new question begins."""
    ids: list[int] = []
    for q, a in history:
        ids += [*question_ids(tok, q), *tok.encode(a), tok.ids[END]]
    return ids + question_ids(tok, question)


def fit_conversation(tok: Tokenizer, history: list[tuple[str, str]], question: str, budget: int
                     ) -> tuple[list[int], int]:
    """``conversation_ids`` for as many of the latest turns as fit into ``budget`` tokens, and how many of the
    earliest turns were left out. The new question is always kept."""
    for dropped in range(len(history) + 1):
        ids = conversation_ids(tok, history[dropped:], question)
        if len(ids) <= budget:
            return ids, dropped
    return ids, len(history)


def parse_history(raw: str | list | None) -> list[tuple[str, str]]:
    """Earlier turns sent with a question: a JSON list of [question, answer] pairs."""
    if not raw:
        return []
    value = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(value, list) or not all(isinstance(t, list | tuple) and len(t) == 2 and
                                              all(isinstance(x, str) for x in t) for t in value):
        raise ValueError("The earlier turns must be a list of [question, answer] pairs.")
    return [(q, a) for q, a in value]


def learned_chars(record: dict[str, Any], field: str = "text") -> int:
    """Characters of the part the model learns: the answers of a conversation, else the whole text."""
    return sum(len(a) for _, a in turns(record)) if is_conversation(record) else len(record[field])
