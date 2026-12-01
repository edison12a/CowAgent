"""Agenda cards: one numbered card for the overdue list, or silence."""

import json
from datetime import datetime
from unittest.mock import patch

import pytest

from agent.tools.base_tool import ToolResult
from agent.tools.cards import agenda_cards as mod
from agent.tools.cards.agenda_cards import AgendaCards


class FakeTool:
    def __init__(self, payload=None, fail_with=""):
        self.payload = payload or {"ok": True, "tasks": []}
        self.fail_with = fail_with
        self.calls = []

    def execute_tool(self, args):
        self.calls.append(args)
        if self.fail_with:
            return ToolResult.fail(self.fail_with)
        return ToolResult.success(json.dumps(self.payload))


class FakeManager:
    def __init__(self, tool):
        self.tool = tool
        self.requested = []

    def create_tool(self, name):
        self.requested.append(name)
        return self.tool


class FakeSender:
    def __init__(self):
        self.calls = []
        self.response = {"ok": True, "message_id": 1}

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


@pytest.fixture
def sender(monkeypatch):
    fake = FakeSender()
    monkeypatch.setattr(mod, "send_card", fake)
    return fake


@pytest.fixture
def clock(monkeypatch):
    moment = datetime(2026, 12, 1, 9, 0)
    monkeypatch.setattr(mod, "_now", lambda: moment)
    return moment


def task(task_id, title="Task", due="2026-11-30", days=1):
    return {
        "id": task_id,
        "title": title,
        "due_at": due,
        "priority": "medium",
        "status": "todo",
        "days_overdue": days,
    }


def run(tool, args=None):
    manager = FakeManager(tool)
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        result = AgendaCards().execute(args or {})
    return result, manager


def test_empty_feed_sends_nothing(sender, clock):
    tool = FakeTool({"ok": True, "tasks": []})

    result, _ = run(tool)

    assert result.status == "success"
    assert result.result == ""
    assert sender.calls == []


def test_one_task_card_has_numbered_buttons(sender, clock):
    tool = FakeTool({"ok": True, "tasks": [task(7, "Fix boiler")]})

    result, manager = run(tool)

    assert result.status == "success"
    assert result.result == ""
    assert manager.requested == ["tasks_overdue"]
    assert tool.calls == [{"limit": 25}]
    assert len(sender.calls) == 1

    card = sender.calls[0]
    assert card["task_id"] == "agenda_cards"
    assert card["text"] == (
        "Daily agenda — Tuesday Dec 01\n"
        "1 overdue · top 1 below\n"
        "\n"
        "1. #7 Fix boiler — due 2026-11-30 (1d)\n"
        "\n"
        "Buttons: ✓ done · ⏰ snooze 1h · → tomorrow"
    )
    assert card["rows"] == [[
        {"text": "✓ 1", "verb": "task_done", "target": "7"},
        {"text": "⏰ 1", "verb": "task_snooze", "target": "7"},
        {"text": "→ 1", "verb": "task_tomorrow", "target": "7"},
    ]]


def test_chat_override_reaches_the_sender(sender, clock):
    tool = FakeTool({"ok": True, "tasks": [task(1)]})

    run(tool, {"chat_id": 4242})

    assert sender.calls[0]["chat_id"] == 4242


def test_many_tasks_show_five_rows_and_count_everything(sender, clock):
    tasks = [task(i, f"Task {i}", days=i) for i in range(1, 8)]
    tool = FakeTool({"ok": True, "tasks": tasks})

    result, _ = run(tool)

    assert result.status == "success"
    assert len(sender.calls) == 1
    card = sender.calls[0]
    assert "7 overdue · top 5 below" in card["text"]
    assert "5. #5 Task 5 — due 2026-11-30 (5d)" in card["text"]
    assert "#6" not in card["text"]
    assert len(card["rows"]) == 5
    assert [row[0]["target"] for row in card["rows"]] == ["1", "2", "3", "4", "5"]
    assert [row[0]["text"] for row in card["rows"]] == ["✓ 1", "✓ 2", "✓ 3", "✓ 4", "✓ 5"]
    assert [row[1]["text"] for row in card["rows"]] == ["⏰ 1", "⏰ 2", "⏰ 3", "⏰ 4", "⏰ 5"]
    assert [row[2]["text"] for row in card["rows"]] == ["→ 1", "→ 2", "→ 3", "→ 4", "→ 5"]


def test_limit_narrows_the_card_but_not_the_count(sender, clock):
    tool = FakeTool({"ok": True, "tasks": [task(1), task(2), task(3)]})

    result, _ = run(tool, {"limit": 2})

    assert result.status == "success"
    card = sender.calls[0]
    assert "3 overdue · top 2 below" in card["text"]
    assert "2. #2 Task — due 2026-11-30 (1d)" in card["text"]
    assert "#3" not in card["text"]
    assert len(card["rows"]) == 2


def test_limit_above_the_schema_max_stays_at_five_rows(sender, clock):
    tool = FakeTool({"ok": True, "tasks": [task(i) for i in range(1, 8)]})

    run(tool, {"limit": 99})

    assert len(sender.calls[0]["rows"]) == 5
    assert "top 5 below" in sender.calls[0]["text"]


def test_days_fall_back_to_the_due_date(sender, clock):
    item = task(4, "Old chore", due="2026-11-29")
    item.pop("days_overdue")
    tool = FakeTool({"ok": True, "tasks": [item]})

    run(tool)

    assert "1. #4 Old chore — due 2026-11-29 (2d)" in sender.calls[0]["text"]


def test_missing_mcp_tool_is_a_visible_failure(sender, clock):
    manager = FakeManager(None)
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        result = AgendaCards().execute({})

    assert result.status == "error"
    assert result.result == "Overdue tasks are unavailable."
    assert sender.calls == []


def test_rejected_mcp_call_is_a_visible_failure(sender, clock):
    tool = FakeTool(fail_with="bridge offline")

    result, _ = run(tool)

    assert result.status == "error"
    assert result.result == "Overdue tasks are unavailable."
    assert sender.calls == []


def test_send_failure_is_reported(sender, clock):
    tool = FakeTool({"ok": True, "tasks": [task(1)]})
    sender.response = {"ok": False, "error": "chat not found"}

    result, _ = run(tool)

    assert result.status == "error"
    assert "Agenda card not sent" in result.result
    assert "chat not found" in result.result
