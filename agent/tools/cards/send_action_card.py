"""Send a Telegram card with inline action buttons.

A scheduled task or an agent turn composes the text; the buttons are
deterministic definitions, not prose the model invents ids for. Each action
button becomes a registry token server-side, so the button itself carries no
task id, mail id or approval id -- only ``v1:<token>``.
"""

from typing import Any, Dict, Optional

from agent.tools.base_tool import BaseTool, ToolResult
from channel.telegram.telegram_actions import (
    owner_bot_token,
    owner_chat_id,
    send_card,
)
from common.log import logger


class SendActionCard(BaseTool):
    """Send one Telegram message whose buttons run registered actions."""

    name: str = "send_action_card"
    description: str = (
        "Send a Telegram card with inline buttons. Use it when the owner should "
        "pick an action instead of typing a reply (a task's Done/Snooze, an "
        "email's Mark read/Add task, an approval's Approve/Reject). Buttons are "
        "fixed on the button row after sending; a tap edits the same message. "
        "Only works when Telegram is configured."
    )

    params: dict = {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "Card body, plain text, under 2000 characters.",
            },
            "buttons": {
                "type": "array",
                "description": (
                    "Rows of buttons, at most 8 per row and 100 in total. An "
                    "action button names a verb; a URL button names a url."
                ),
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "verb": {
                                "type": "string",
                                "description": (
                                    "task_done, task_snooze, task_tomorrow, "
                                    "question_done, question_dismiss, "
                                    "question_soon, mail_read, mail_archive, "
                                    "mail_task, approval_approve, "
                                    "approval_reject, noop"
                                ),
                            },
                            "target": {
                                "type": "string",
                                "description": "Task, message or approval id, as text.",
                            },
                            "payload": {
                                "type": "object",
                                "description": "Optional extra fields for the verb "
                                               "(title, from, subject, due_at).",
                            },
                            "url": {"type": "string"},
                        },
                        "required": ["text"],
                    },
                },
            },
            "task_id": {
                "type": "string",
                "description": "Scheduled task id this card belongs to, if any.",
            },
            "chat_id": {
                "type": "integer",
                "description": "Override the owner chat. Defaults to the owner's private chat.",
            },
        },
        "required": ["text"],
    }

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}

    def is_available(self) -> bool:
        return bool(owner_bot_token()) and owner_chat_id() is not None

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        text = str(args.get("text") or "").strip()
        if not text:
            return ToolResult.fail("Error: text parameter is required")
        rows = args.get("buttons") or []
        if not isinstance(rows, list):
            return ToolResult.fail("Error: buttons must be an array of rows")

        try:
            result = send_card(
                chat_id=args.get("chat_id"),
                text=text,
                rows=rows,
                task_id=str(args.get("task_id") or ""),
            )
        except Exception as exc:
            # The failure text may name the shape problem; never a token.
            logger.warning(f"[send_action_card] send failed: {type(exc).__name__}")
            return ToolResult.fail(f"Error: card not sent ({type(exc).__name__})")

        if not result.get("ok"):
            return ToolResult.fail(f"Error: card not sent: {result.get('error') or 'unknown error'}")
        return ToolResult.success("Card sent.", ext_data={"message_id": result.get("message_id", 0)})
