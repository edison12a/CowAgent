"""Regression tests for silent scheduled agent tasks."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.tools.scheduler.integration import _execute_agent_task
from agent.tools.scheduler.scheduler_tool import SchedulerTool


class _Context(dict):
    kwargs = {}


class _TaskStore:
    def __init__(self):
        self.added = []

    def add_task(self, task):
        self.added.append(task)


class _AgentBridge:
    def __init__(self, content="maintenance complete"):
        self.content = content
        self.calls = []

    def agent_reply(self, task_description, **kwargs):
        self.calls.append((task_description, kwargs))
        return SimpleNamespace(content=self.content)


class TestSchedulerSilentMode(unittest.TestCase):
    def _task(self, **action):
        return {
            "id": "task-1",
            "action": {
                "type": "agent_task",
                "task_description": "triage the inbox",
                "receiver": "user-1",
                "is_group": False,
                "channel_type": "web",
                **action,
            },
        }

    def test_schema_exposes_silent_for_agent_tasks(self):
        silent = SchedulerTool.params["properties"]["silent"]

        self.assertEqual(silent["type"], "boolean")
        self.assertFalse(silent["default"])

    def test_create_persists_silent_on_agent_task(self):
        tool = SchedulerTool({"channel_type": "web"})
        store = _TaskStore()
        tool.task_store = store
        tool.current_context = _Context(
            receiver="user-1",
            session_id="session-1",
            isgroup=False,
        )

        result = tool.execute(
            {
                "action": "create",
                "name": "refresh token",
                "ai_task": "refresh the token",
                "schedule_type": "interval",
                "schedule_value": "3000",
                "silent": True,
            }
        )

        self.assertEqual(result.status, "success")
        self.assertEqual(len(store.added), 1)
        self.assertIs(store.added[0]["action"]["silent"], True)

    def test_silent_agent_task_executes_without_delivery(self):
        bridge = _AgentBridge()
        task = {
            "id": "task-1",
            "action": {
                "type": "agent_task",
                "task_description": "rotate logs",
                "receiver": "user-1",
                "is_group": False,
                "channel_type": "web",
                "silent": True,
            },
        }

        with patch("channel.channel_factory.create_channel") as create_channel:
            result = _execute_agent_task(task, bridge)

        self.assertTrue(result)
        self.assertEqual(len(bridge.calls), 1)
        create_channel.assert_not_called()

    def test_present_silent_marker_suppresses_delivery(self):
        bridge = _AgentBridge("0 checked, nothing urgent\n[[NO_NOTIFY]]")
        task = self._task(silent_marker="[[NO_NOTIFY]]")

        with patch(
            "agent.tools.scheduler.integration._resolve_delivery_channel"
        ) as resolve, patch(
            "agent.tools.scheduler.integration._deliver_result", return_value=True
        ) as deliver:
            result = _execute_agent_task(task, bridge)

        self.assertTrue(result)
        deliver.assert_not_called()
        resolve.assert_not_called()
        self.assertEqual(len(bridge.calls), 1)

    def test_absent_silent_marker_delivers_once(self):
        sentinel = object()
        bridge = _AgentBridge("3 urgent emails")
        task = self._task(silent_marker="[[NO_NOTIFY]]")

        with patch(
            "agent.tools.scheduler.integration._resolve_delivery_channel",
            return_value=sentinel,
        ) as resolve, patch(
            "agent.tools.scheduler.integration._deliver_result", return_value=True
        ) as deliver:
            result = _execute_agent_task(task, bridge)

        self.assertTrue(result)
        resolve.assert_called_once()
        deliver.assert_called_once()
        self.assertIs(deliver.call_args.args[0], sentinel)
        self.assertEqual(deliver.call_args.args[1].content, "3 urgent emails")

    def test_empty_or_non_string_silent_marker_is_ignored(self):
        for marker in ("", None, 0, False, ["[[NO_NOTIFY]]"], {"token": "[[NO_NOTIFY]]"}):
            with self.subTest(marker=marker):
                sentinel = object()
                bridge = _AgentBridge("report [[NO_NOTIFY]]")
                task = self._task(silent_marker=marker)

                with patch(
                    "agent.tools.scheduler.integration._resolve_delivery_channel",
                    return_value=sentinel,
                ), patch(
                    "agent.tools.scheduler.integration._deliver_result",
                    return_value=True,
                ) as deliver:
                    result = _execute_agent_task(task, bridge)

                self.assertTrue(result)
                deliver.assert_called_once()

    def test_marker_only_in_stored_task_delivers_normally(self):
        sentinel = object()
        bridge = _AgentBridge("3 urgent emails")
        task = self._task(
            task_description=(
                "triage the inbox; append [[NO_NOTIFY]] only when there is "
                "nothing to report"
            ),
            silent_marker="[[NO_NOTIFY]]",
        )

        with patch(
            "agent.tools.scheduler.integration._resolve_delivery_channel",
            return_value=sentinel,
        ), patch(
            "agent.tools.scheduler.integration._deliver_result", return_value=True
        ) as deliver:
            result = _execute_agent_task(task, bridge)

        self.assertTrue(result)
        deliver.assert_called_once()
        self.assertIs(deliver.call_args.args[0], sentinel)
        self.assertEqual(deliver.call_args.args[1].content, "3 urgent emails")


if __name__ == "__main__":
    unittest.main()
