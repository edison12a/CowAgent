"""Regression: a scheduled tool_call loads built-in tools if none are ready.

The scheduler can fire before any agent turn has initialized the workspace
ToolManager, so create_tool() returns None on a cold process. _execute_tool_call
must load tools once and retry instead of reporting "Tool not found".
"""

import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.tools.scheduler.integration import _execute_tool_call


class _Tool:
    def execute(self, params):
        self.params = params

        class _Result:
            result = ""

        return _Result()


class _Manager:
    def __init__(self):
        self.loaded = False
        self.tool = _Tool()

    def create_tool(self, name):
        return self.tool if self.loaded else None

    def load_tools(self):
        self.loaded = True


class TestSchedulerToolCallLoad(unittest.TestCase):
    def test_cold_manager_is_loaded_before_giving_up(self):
        manager = _Manager()
        task = {
            "id": "cards-1",
            "action": {
                "type": "tool_call",
                "call_name": "agenda_cards",
                "call_params": {"limit": 3},
                "receiver": "7470543849",
                "channel_type": "telegram",
            },
        }

        with patch("agent.tools.tool_manager.ToolManager", return_value=manager):
            ok = _execute_tool_call(task, agent_bridge=None, agent_id="default")

        self.assertTrue(ok)
        self.assertTrue(manager.loaded)
        self.assertEqual(manager.tool.params, {"limit": 3})

    def test_unknown_tool_after_load_returns_without_crashing(self):
        class _Empty(_Manager):
            def create_tool(self, name):
                return None

        task = {
            "id": "cards-2",
            "action": {
                "type": "tool_call",
                "call_name": "missing_tool",
                "call_params": {},
                "receiver": "7470543849",
                "channel_type": "telegram",
            },
        }

        with patch("agent.tools.tool_manager.ToolManager", return_value=_Empty()):
            ok = _execute_tool_call(task, agent_bridge=None, agent_id="default")

        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
