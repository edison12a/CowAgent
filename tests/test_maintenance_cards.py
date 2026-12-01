"""Maintenance cards: dedupe, daily flood guard, and deterministic buttons."""

import json
from datetime import datetime
from unittest.mock import patch

import pytest

from agent.tools.base_tool import ToolResult
from agent.tools.cards import maintenance_cards as mod
from agent.tools.cards.maintenance_cards import MaintenanceCards


class FakeTool:
    def __init__(self, payload=None, fail_with=""):
        self.payload = payload or {"ok": True, "questions": []}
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


class Clock:
    def __init__(self, moment):
        self.moment = moment

    def __call__(self):
        return self.moment


def question(question_id, ref_id=None):
    return {
        "id": question_id,
        "question": f"Question {question_id}?",
        "kind": "followup",
        "ref_type": "task" if ref_id else None,
        "ref_id": ref_id,
        "asked_at": "2026-11-30 08:00:00",
    }


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "conf", lambda: {"agent_workspace": str(tmp_path)})
    return tmp_path


@pytest.fixture
def sender(monkeypatch):
    fake = FakeSender()
    monkeypatch.setattr(mod, "send_card", fake)
    return fake


@pytest.fixture
def clock(monkeypatch):
    fake = Clock(datetime(2026, 12, 1, 9, 0))
    monkeypatch.setattr(mod, "_now", fake)
    return fake


def run(tool, args=None):
    manager = FakeManager(tool)
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        result = MaintenanceCards().execute(args or {})
    return result, manager


def targets(sender):
    return [call["rows"][0][0]["target"] for call in sender.calls]


def test_sends_one_answerable_card_per_question(sender, clock, workspace):
    tool = FakeTool({"ok": True, "questions": [
        question(1, ref_id=41), question(2), question(3),
    ]})

    result, manager = run(tool)

    assert result.status == "success"
    assert result.result == ""
    assert manager.requested == ["questions_open"]
    assert tool.calls == [{"limit": 20}]
    assert len(sender.calls) == 3

    first = sender.calls[0]
    assert first["task_id"] == "maintenance_cards"
    assert first["text"] == (
        "Maintenance — needs your answer\n"
        "#1 Question 1?\n"
        "asked 2026-11-30 08:00:00 · task #41"
    )
    assert first["rows"] == [[
        {"text": "✓ Done", "verb": "question_done", "target": "1"},
        {"text": "Tomorrow", "verb": "question_soon", "target": "1"},
        {"text": "Not a task", "verb": "question_dismiss", "target": "1"},
    ]]

    # No reference means no "task #N" suffix.
    assert "task #" not in sender.calls[1]["text"]
    assert sender.calls[1]["text"].endswith("asked 2026-11-30 08:00:00")
    assert targets(sender) == ["1", "2", "3"]


def test_chat_override_reaches_the_sender(sender, clock, workspace):
    tool = FakeTool({"ok": True, "questions": [question(1)]})

    run(tool, {"chat_id": 4242})

    assert sender.calls[0]["chat_id"] == 4242


def test_long_question_is_clipped(sender, clock, workspace):
    item = question(9)
    item["question"] = "word " * 300
    tool = FakeTool({"ok": True, "questions": [item]})

    run(tool)

    body = sender.calls[0]["text"].splitlines()[1]
    assert body.startswith("#9 word word")
    assert len(body) == len("#9 ") + 200


def test_second_run_inside_repeat_window_sends_nothing(sender, clock, workspace):
    tool = FakeTool({"ok": True, "questions": [question(1), question(2), question(3)]})

    first, _ = run(tool)
    clock.moment = datetime(2026, 12, 1, 10, 0)
    second, _ = run(tool)

    assert first.status == second.status == "success"
    assert second.result == ""
    assert len(sender.calls) == 3


def test_repeat_window_expiry_sends_the_questions_again(sender, clock, workspace):
    tool = FakeTool({"ok": True, "questions": [question(1), question(2), question(3)]})

    run(tool)
    clock.moment = datetime(2026, 12, 4, 10, 0)  # 73 hours later
    run(tool)

    assert len(sender.calls) == 6


def test_empty_feed_is_a_silent_success(sender, clock, workspace):
    tool = FakeTool({"ok": True, "questions": []})

    result, _ = run(tool)

    assert result.status == "success"
    assert result.result == ""
    assert sender.calls == []
    assert not (workspace / "system" / "maintenance_cards.json").exists()


def test_missing_mcp_tool_is_a_visible_failure(sender, clock, workspace):
    manager = FakeManager(None)
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        result = MaintenanceCards().execute({})

    assert result.status == "error"
    assert result.result == "Maintenance questions are unavailable."
    assert sender.calls == []


def test_rejected_mcp_call_is_a_visible_failure(sender, clock, workspace):
    tool = FakeTool(fail_with="bridge offline")

    result, _ = run(tool)

    assert result.status == "error"
    assert result.result == "Maintenance questions are unavailable."
    assert sender.calls == []


def test_state_file_records_sends_and_leaves_no_temp_files(sender, clock, workspace):
    tool = FakeTool({"ok": True, "questions": [question(1), question(2), question(3)]})

    run(tool)

    system = workspace / "system"
    state = json.loads((system / "maintenance_cards.json").read_text(encoding="utf-8"))
    assert state["days"] == {"2026-12-01": 3}
    assert sorted(state["sent"]) == ["1", "2", "3"]
    assert state["sent"]["1"] == "2026-12-01T09:00:00"
    assert sorted(path.name for path in system.iterdir()) == ["maintenance_cards.json"]


def test_daily_cap_spans_runs_on_the_same_date(sender, clock, workspace):
    tool = FakeTool({"ok": True, "questions": [question(i) for i in range(1, 7)]})
    args = {"limit": 5, "repeat_hours": 1, "max_per_day": 3}

    run(tool, args)
    clock.moment = datetime(2026, 12, 1, 12, 0)
    second, _ = run(tool, args)

    assert second.status == "success"
    assert second.result == ""
    assert len(sender.calls) == 3
    assert targets(sender) == ["1", "2", "3"]


def test_daily_cap_resets_the_next_day(sender, clock, workspace):
    tool = FakeTool({"ok": True, "questions": [question(i) for i in range(1, 7)]})
    args = {"limit": 5, "repeat_hours": 1, "max_per_day": 3}

    run(tool, args)
    clock.moment = datetime(2026, 12, 2, 9, 0)
    run(tool, args)

    assert len(sender.calls) == 6
    assert targets(sender) == ["1", "2", "3", "1", "2", "3"]


def test_question_over_the_cap_waits_for_another_day(sender, clock, workspace):
    tool = FakeTool({"ok": True, "questions": [question(1), question(2), question(3)]})
    args = {"limit": 3, "repeat_hours": 72, "max_per_day": 1}

    run(tool, args)
    assert targets(sender) == ["1"]

    clock.moment = datetime(2026, 12, 2, 9, 0)
    run(tool, args)

    # #1 is still inside its repeat window, so the next unsent question goes.
    assert targets(sender) == ["1", "2"]


def test_send_failure_is_short_and_the_question_is_retried(sender, clock, workspace):
    tool = FakeTool({"ok": True, "questions": [question(1)]})
    sender.response = {"ok": False, "error": "chat not found"}

    failed, _ = run(tool)

    assert failed.status == "error"
    assert "Maintenance card not sent" in failed.result
    assert "chat not found" in failed.result
    assert len(sender.calls) == 1
    assert not (workspace / "system" / "maintenance_cards.json").exists()

    sender.response = {"ok": True, "message_id": 2}
    retried, _ = run(tool)

    assert retried.status == "success"
    assert len(sender.calls) == 2
