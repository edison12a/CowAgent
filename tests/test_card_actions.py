"""Verb dispatch: every tap maps to one existing tool call, never to a guess."""

import json
from unittest.mock import patch

from agent.tools.base_tool import ToolResult
from agent.tools.cards import actions as card_actions


class FakeTool:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def execute_tool(self, args):
        self.calls.append(args)
        response = self.responses.pop(0) if self.responses else {"ok": True}
        return ToolResult.success(json.dumps(response))


class FakeManager:
    def __init__(self, tools):
        self.tools = tools
        self.requested = []

    def create_tool(self, name):
        self.requested.append(name)
        return self.tools.get(name)


def row(verb, target="", payload=""):
    return {"token": "A" * 24, "verb": verb, "target": target, "payload": payload,
            "label": "Button", "card_text": "Card", "task_id": "", "chat_id": 1,
            "message_id": 2, "state": "running"}


def test_task_done_calls_task_update():
    tool = FakeTool([{"ok": True}])
    manager = FakeManager({"task_update": tool})
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        ok, outcome, _ = card_actions.run_action(row("task_done", "42"))

    assert ok is True
    assert outcome == "Task #42 closed"
    assert tool.calls == [{"task_id": 42, "status": "done"}]


def test_unknown_verb_is_refused_without_calling_anything():
    manager = FakeManager({})
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        ok, outcome, _ = card_actions.run_action(row("drop_tables", "1"))

    assert ok is False
    assert outcome == "Unknown action."
    assert manager.requested == []


def test_missing_id_is_refused_before_the_tool():
    manager = FakeManager({})
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        ok, outcome, _ = card_actions.run_action(row("task_done", ""))

    assert ok is False
    assert "id" in outcome
    assert manager.requested == []


def test_missing_tool_is_reported_not_guessed():
    manager = FakeManager({})
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        ok, outcome, _ = card_actions.run_action(row("question_done", "5"))

    assert ok is False
    assert outcome == "question_resolve is not available"


def test_mail_archive_stages_then_confirms():
    tool = FakeTool([
        {"ok": True, "staged": True, "confirmation_id": "c1"},
        {"ok": True},
    ])
    manager = FakeManager({"mail_archive": tool})
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        ok, outcome, _ = card_actions.run_action(row("mail_archive", "m-1"))

    assert ok is True
    assert outcome == "Archived"
    assert tool.calls == [
        {"message_id": "m-1"},
        {"message_id": "m-1", "confirmation_id": "c1"},
    ]


def test_mail_archive_stops_when_staging_fails():
    tool = FakeTool([{"ok": False, "error": "mailbox unavailable"}])
    manager = FakeManager({"mail_archive": tool})
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        ok, outcome, _ = card_actions.run_action(row("mail_archive", "m-1"))

    assert ok is False
    assert outcome == "mailbox unavailable"
    assert len(tool.calls) == 1


def test_mail_task_uses_the_payload_and_dedupes():
    tool = FakeTool([{"ok": True, "data": {"task_id": 7}}])
    manager = FakeManager({"task_add": tool})
    payload = json.dumps({"title": "Reply to Ana", "from": "ana@example.com"})
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        ok, outcome, extra = card_actions.run_action(row("mail_task", "m-1", payload))

    assert ok is True
    assert outcome == "Task #7 added"
    assert extra == {"ok": True, "data": {"task_id": 7}}
    call = tool.calls[0]
    assert call["title"] == "Reply to Ana"
    assert call["dedupe"] is True


def test_approval_uses_the_cli_with_the_owner_actor():
    with patch.object(
        card_actions, "_run_approval", return_value=(True, {"ok": True}, "")
    ) as run:
        ok, outcome, _ = card_actions.run_action(row("approval_approve", "12"))

    assert ok is True
    assert outcome == "Approved"
    run.assert_called_once_with("approve", 12)


def test_approval_command_binds_the_telegram_actor(tmp_path):
    (tmp_path / "venv" / "bin").mkdir(parents=True)
    (tmp_path / "venv" / "bin" / "python").write_text("")
    (tmp_path / "approval_service.py").write_text("")
    completed = type("Done", (), {
        "returncode": 0, "stdout": '{"ok": true}', "stderr": "",
    })()

    with patch.object(card_actions, "KARUNGI_DIR", tmp_path), \
         patch.object(card_actions, "conf",
                      lambda: {"telegram_allowed_user_ids": [777]}), \
         patch.object(card_actions.subprocess, "run", return_value=completed) as run:
        ok, _, _ = card_actions._run_approval("reject", 12)

    assert ok is True
    command = run.call_args.args[0]
    assert command[2:] == ["reject", "12", "--actor", "telegram:777", "--json"]
    assert command[0].endswith("venv/bin/python")
    assert command[1].endswith("approval_service.py")
    assert run.call_args.kwargs["cwd"] == str(tmp_path)


def test_tool_refusal_is_a_failure():
    tool = FakeTool([{"ok": False, "error": "task not found"}])
    manager = FakeManager({"task_update": tool})
    with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        ok, outcome, _ = card_actions.run_action(row("task_done", "42"))

    assert ok is False
    assert outcome == "task not found"
