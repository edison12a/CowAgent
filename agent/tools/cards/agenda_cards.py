"""One deterministic Telegram card for the day's overdue tasks.

The card is a fixed rendering of ``tasks_overdue``: a count, the oldest few
tasks with their due date and days overdue, and one row of numbered buttons per
task. Numbering is what binds a button to its line -- the labels are short, and
the target is the task id, so tapping ``✓ 2`` completes the second task listed.

The tool sends its own card and returns an empty success, so a scheduled run
adds no second message on top of it.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

from agent.tools.base_tool import BaseTool, ToolResult
from channel.telegram.telegram_actions import send_card
from common.log import logger


TASK_ID = "agenda_cards"
_FETCH_LIMIT = 25
_MAX_ROWS = 5
_MAX_TITLE = 120
_LEGEND = "Buttons: ✓ done · ⏰ snooze 1h · → tomorrow"

# Spelled out rather than through strftime: the card is English everywhere,
# and the process locale must not change what a fixed card looks like.
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
             "Saturday", "Sunday")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _now() -> datetime:
    """The clock the agenda is dated with; tests replace this."""
    return datetime.now()


def _clip(value: Any, limit: int) -> str:
    """Collapse whitespace and cut to ``limit`` characters."""
    return " ".join(str(value or "").split())[:limit]


def _positive_int(value: Any) -> Optional[int]:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number > 0 else None


def _int_arg(value: Any, default: int, low: int, high: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(low, min(high, number))


def _overdue_tasks() -> Optional[List[Any]]:
    """Read overdue tasks, or None when the MCP tool is unusable."""
    try:
        from agent.tools.tool_manager import ToolManager

        tool = ToolManager().create_tool("tasks_overdue")
    except Exception as exc:
        logger.warning(f"[agenda_cards] tasks_overdue unavailable: {type(exc).__name__}")
        return None
    if tool is None:
        return None

    try:
        runner = getattr(tool, "execute_tool", None) or tool.execute
        result = runner({"limit": _FETCH_LIMIT})
    except Exception as exc:
        logger.warning(f"[agenda_cards] tasks_overdue failed: {type(exc).__name__}")
        return None

    if getattr(result, "status", "") != "success":
        return None
    raw = getattr(result, "result", None)
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("ok") is False:
        return None
    tasks = data.get("tasks")
    return tasks if isinstance(tasks, list) else []


def _due_date(value: Any) -> str:
    """``YYYY-MM-DD`` when the stored value has one, else the clipped value."""
    text = _clip(value, 40)
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        return text[:10]
    return text


def _days_overdue(task: dict, due: str, today: date) -> int:
    raw = task.get("days_overdue")
    if raw is None:
        number = None
    else:
        try:
            number = int(raw)
        except (TypeError, ValueError, OverflowError):
            number = None
    if number is not None and number >= 0:
        return number
    if due:
        try:
            return max(0, (today - date.fromisoformat(due)).days)
        except ValueError:
            pass
    return 0


def _shown(tasks: List[Any], limit: int) -> List[Tuple[int, dict]]:
    """The listed tasks: the first ``limit`` with a usable id, in feed order."""
    shown: List[Tuple[int, dict]] = []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        task_id = _positive_int(task.get("id"))
        if task_id is None:
            continue
        shown.append((task_id, task))
        if len(shown) >= limit:
            break
    return shown


def _card_text(tasks: List[Any], shown: List[Tuple[int, dict]],
               now: datetime) -> str:
    lines = [
        f"Daily agenda — {_WEEKDAYS[now.weekday()]} "
        f"{_MONTHS[now.month - 1]} {now.day:02d}",
        f"{len(tasks)} overdue · top {len(shown)} below",
        "",
    ]
    for number, (task_id, task) in enumerate(shown, 1):
        title = _clip(task.get("title"), _MAX_TITLE) or f"Task #{task_id}"
        due = _due_date(task.get("due_at"))
        days = _days_overdue(task, due, now.date())
        lines.append(
            f"{number}. #{task_id} {title} — due {due or 'unknown'} ({days}d)"
        )
    lines.extend(["", _LEGEND])
    return "\n".join(lines)


def _rows(shown: List[Tuple[int, dict]]) -> List[List[dict]]:
    rows = []
    for number, (task_id, _) in enumerate(shown, 1):
        rows.append([
            {"text": f"✓ {number}", "verb": "task_done", "target": str(task_id)},
            {"text": f"⏰ {number}", "verb": "task_snooze", "target": str(task_id)},
            {"text": f"→ {number}", "verb": "task_tomorrow", "target": str(task_id)},
        ])
    return rows


class AgendaCards(BaseTool):
    """Send one numbered overview card of the tasks that are past due."""

    name: str = "agenda_cards"
    description = (
        "Send one Telegram daily agenda card listing the oldest overdue tasks, "
        "with one numbered row of Done / Snooze 1h / Tomorrow buttons per task. "
        "Sends nothing when no tasks are overdue. Returns nothing on success."
    )

    params: dict = {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Tasks listed on the card (1-5, default 5).",
                "minimum": 1,
                "maximum": 5,
                "default": 5,
            },
            "chat_id": {
                "type": "integer",
                "description": "Override the owner chat. Defaults to the owner's private chat.",
            },
        },
        "required": [],
    }

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        limit = _int_arg(args.get("limit"), 5, 1, _MAX_ROWS)
        tasks = _overdue_tasks()
        if tasks is None:
            return ToolResult.fail("Overdue tasks are unavailable.")
        if not tasks:
            return ToolResult.success("")

        shown = _shown(tasks, limit)
        if not shown:
            return ToolResult.success("")

        now = _now()
        try:
            result = send_card(
                chat_id=args.get("chat_id"),
                text=_card_text(tasks, shown, now),
                rows=_rows(shown),
                task_id=TASK_ID,
            )
        except Exception as exc:
            logger.warning(f"[agenda_cards] send failed: {type(exc).__name__}")
            return ToolResult.fail(f"Agenda card not sent ({type(exc).__name__}).")

        if not isinstance(result, dict) or not result.get("ok"):
            error = _clip(
                result.get("error") if isinstance(result, dict) else "",
                200,
            )
            logger.warning(f"[agenda_cards] send rejected: {error or 'unknown error'}")
            return ToolResult.fail(f"Agenda card not sent: {error or 'unknown error'}")
        return ToolResult.success("")
