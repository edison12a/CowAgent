"""Email triage is deterministic: fixed thresholds, bounded cards, silent runs.

The MCP and Telegram edges are faked; every test owns a temp workspace.
"""

import json
from datetime import datetime

import pytest

from agent.tools.cards import email_triage_cards as triage


FIXED_NOW = datetime(2026, 12, 1, 9, 30, 0)


def message(message_id, sender="ana@example.com", subject="Invoice",
            snippet="Please pay the invoice"):
    return {
        "message_id": message_id,
        "from": sender,
        "subject": subject,
        "snippet": snippet,
        "date": "Tue, 1 Dec 2026 09:00:00 -0500",
    }


class FakeMCP:
    """Records calls and answers mail_recent / evaluate_task_urgency."""

    def __init__(self, messages=None, scores=None, default_score=2,
                 mail_result=None, urgency_failure=False):
        self.messages = messages or []
        self.scores = scores or {}
        self.default_score = default_score
        self.mail_result = mail_result
        self.urgency_failure = urgency_failure
        self.calls = []

    def __call__(self, name, args):
        self.calls.append((name, dict(args)))
        if name == "mail_recent":
            if self.mail_result is not None:
                return self.mail_result
            return True, {"ok": True, "messages": list(self.messages)}, ""
        if name == "evaluate_task_urgency":
            if self.urgency_failure:
                return False, None, "urgency model unreachable"
            key = args.get("text", "")
            for marker, score in self.scores.items():
                if marker in key:
                    return True, {"ok": True, "score": score, "reason": "test"}, ""
            return True, {"ok": True, "score": self.default_score, "reason": "test"}, ""
        if name == "task_add":
            return True, {"ok": True, "task_id": 1}, ""
        if name == "mail_mark_read_auto":
            return True, {"ok": True, "marked_read": True}, ""
        if name == "mail_suggested_read_add":
            return True, {"ok": True}, ""
        return True, {"ok": True}, ""

    def names(self):
        return [name for name, _ in self.calls]

    def calls_for(self, name):
        return [args for called, args in self.calls if called == name]


class FakeCards:
    def __init__(self):
        self.sent = []

    def __call__(self, **kwargs):
        self.sent.append(kwargs)
        return {"ok": True, "message_id": len(self.sent)}


@pytest.fixture
def now(monkeypatch):
    monkeypatch.setattr(triage, "_now", lambda: FIXED_NOW)
    return FIXED_NOW


def install(monkeypatch, mcp, cards=None):
    monkeypatch.setattr(triage, "call_tool", mcp)
    cards = cards or FakeCards()
    monkeypatch.setattr(triage, "send_card", cards)
    return cards


def make_tool(tmp_path):
    return triage.EmailTriageCards(workspace_root=str(tmp_path))


def log_records(tmp_path, day="2026-12-01"):
    path = tmp_path / "logs" / "daily" / f"{day}.log"
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def state(tmp_path):
    path = tmp_path / "system" / "email_triage_cards.json"
    return json.loads(path.read_text())


def test_zero_emails_is_silent_and_logged(tmp_path, monkeypatch, now):
    mcp = FakeMCP(messages=[])
    cards = install(monkeypatch, mcp)

    result = make_tool(tmp_path).execute({})

    assert result.status == "success"
    assert result.result == ""
    assert cards.sent == []
    assert mcp.calls_for("mail_recent") == [{"minutes": 60, "limit": 50}]
    records = log_records(tmp_path)
    assert len(records) == 1
    assert records[0]["task"] == "email_triage"
    assert records[0]["counts"]["checked"] == 0
    assert not (tmp_path / "system" / "email_triage_cards.json").exists()


def test_low_score_marks_read_without_a_card(tmp_path, monkeypatch, now):
    mcp = FakeMCP(messages=[message("m-1")], scores={"Invoice": 2})
    cards = install(monkeypatch, mcp)

    result = make_tool(tmp_path).execute({})

    assert result.status == "success"
    assert result.result == ""
    assert mcp.calls_for("mail_mark_read_auto") == [{"message_id": "m-1"}]
    assert mcp.calls_for("mail_suggested_read_add") == []
    assert mcp.calls_for("task_add") == []
    assert cards.sent == []
    counts = log_records(tmp_path)[0]["counts"]
    assert counts["checked"] == 1
    assert counts["read"] == 1
    assert counts["skipped_cards"] == 0


def test_suggested_general_and_urgent_actions_and_cards(tmp_path, monkeypatch, now):
    messages = [
        message("m-4", sender="sam@example.com", subject="FYI", snippet="Read later"),
        message("m-6", sender="kim@example.com", subject="Report", snippet="Due soon"),
        message("m-8", sender="lee@example.com", subject="Outage", snippet="Now"),
    ]
    mcp = FakeMCP(messages=messages, scores={"FYI": 4, "Report": 6, "Outage": 8})
    cards = install(monkeypatch, mcp)

    result = make_tool(tmp_path).execute({})

    assert result.status == "success"
    assert result.result == ""
    assert mcp.calls_for("mail_suggested_read_add") == [{
        "message_id": "m-4",
        "from": "sam@example.com",
        "subject": "FYI",
        "snippet": "Read later",
        "score": 4,
    }]
    tasks = mcp.calls_for("task_add")
    assert len(tasks) == 2
    assert tasks[0] == {
        "title": "Report",
        "description": "kim@example.com: Due soon",
        "due_at": "2026-12-01",
        "urgency_score": 6,
        "dedupe": True,
    }
    assert tasks[1]["priority"] == "urgent"
    assert tasks[1]["title"] == "Outage"
    assert tasks[1]["urgency_score"] == 8

    assert len(cards.sent) == 3
    assert [card["rows"][0][0]["verb"] for card in cards.sent] == [
        "mail_open", "mail_open", "mail_open"
    ]
    assert "score 4" in cards.sent[0]["text"]
    assert "score 8" in cards.sent[2]["text"]
    assert mcp.calls_for("evaluate_task_urgency")[0]["text"] == "FYI\nRead later"
    assert mcp.calls_for("evaluate_task_urgency")[0]["kind"] == "email"
    rows = cards.sent[2]["rows"][0]
    assert [button["verb"] for button in rows] == ["mail_open", "mail_read", "mail_task"]
    assert rows[0]["target"] == "m-8"
    assert rows[2]["payload"] == {
        "title": "Outage",
        "from": "lee@example.com",
        "subject": "Outage",
        "snippet": "Now",
    }

    counts = log_records(tmp_path)[0]["counts"]
    assert counts == {
        "checked": 3, "read": 0, "suggested": 1, "general": 1, "urgent": 1,
        "errors": 0, "skipped_cards": 0,
    }


def test_urgency_failure_leaves_the_message_untouched(tmp_path, monkeypatch, now):
    mcp = FakeMCP(messages=[message("m-1")], urgency_failure=True)
    cards = install(monkeypatch, mcp)

    result = make_tool(tmp_path).execute({})

    assert result.status == "success"
    assert result.result == ""
    assert mcp.names() == ["mail_recent", "evaluate_task_urgency"]
    assert cards.sent == []
    counts = log_records(tmp_path)[0]["counts"]
    assert counts["checked"] == 1
    assert counts["errors"] == 1
    assert counts["read"] == 0


def test_default_daily_cap_is_six_across_runs(tmp_path, monkeypatch, now):
    messages = [message(f"m-{i}") for i in range(10)]
    mcp = FakeMCP(messages=messages, default_score=6)
    cards = install(monkeypatch, mcp)
    tool = make_tool(tmp_path)

    assert tool.execute({}).status == "success"
    assert len(cards.sent) == 4          # max_cards default
    assert tool.execute({}).status == "success"
    assert len(cards.sent) == 6          # two left in the default daily budget
    assert tool.execute({}).status == "success"
    assert len(cards.sent) == 6
    assert state(tmp_path)["days"] == {"2026-12-01": 6}
    assert len(mcp.calls_for("task_add")) == 30


def test_max_cards_caps_sends_but_not_actions(tmp_path, monkeypatch, now):
    messages = [message(f"m-{i}") for i in range(5)]
    mcp = FakeMCP(messages=messages, default_score=6)
    cards = install(monkeypatch, mcp)

    result = make_tool(tmp_path).execute({"max_cards": 2})

    assert result.status == "success"
    assert len(cards.sent) == 2
    assert len(mcp.calls_for("task_add")) == 5
    counts = log_records(tmp_path)[0]["counts"]
    assert counts["general"] == 5
    assert counts["skipped_cards"] == 3
    assert state(tmp_path)["days"] == {"2026-12-01": 2}


def test_daily_cap_spans_runs_and_resets_next_day(tmp_path, monkeypatch, now):
    messages = [message(f"m-{i}") for i in range(5)]
    mcp = FakeMCP(messages=messages, default_score=6)
    cards = install(monkeypatch, mcp)
    tool = make_tool(tmp_path)

    first = tool.execute({"max_cards": 5, "max_cards_per_day": 3})
    assert first.status == "success"
    assert len(cards.sent) == 3
    assert state(tmp_path)["days"] == {"2026-12-01": 3}

    second = tool.execute({"max_cards": 5, "max_cards_per_day": 3})
    assert second.status == "success"
    assert len(cards.sent) == 3
    assert len(mcp.calls_for("task_add")) == 10
    second_counts = log_records(tmp_path)[-1]["counts"]
    assert second_counts["general"] == 5
    assert second_counts["skipped_cards"] == 5

    # A new local day starts a fresh budget without touching the old file.
    next_day = datetime(2026, 12, 2, 7, 0, 0)
    monkeypatch.setattr(triage, "_now", lambda: next_day)
    third = tool.execute({"max_cards": 5, "max_cards_per_day": 3})
    assert third.status == "success"
    assert len(cards.sent) == 6
    assert state(tmp_path)["days"] == {"2026-12-01": 3, "2026-12-02": 3}
    assert log_records(tmp_path, "2026-12-02")[0]["counts"]["skipped_cards"] == 2


@pytest.mark.parametrize("mail_result", [
    (True, {"ok": True, "messages": "not a list"}, ""),
    (True, None, ""),
    (False, None, "mailbox unavailable"),
])
def test_malformed_or_unavailable_mail_fails_cleanly(
        tmp_path, monkeypatch, now, mail_result):
    mcp = FakeMCP(mail_result=mail_result)
    cards = install(monkeypatch, mcp)

    result = make_tool(tmp_path).execute({})

    assert result.status == "error"
    assert "mail" in str(result.result).lower()
    assert cards.sent == []
    assert mcp.names() == ["mail_recent"]
    counts = log_records(tmp_path)[0]["counts"]
    assert counts["checked"] == 0
    assert counts["errors"] == 1
    assert not (tmp_path / "system" / "email_triage_cards.json").exists()
