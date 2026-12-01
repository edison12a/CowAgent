"""Scheduled Telegram cards for questions that are still waiting on an answer.

Each open question becomes one card with the three resolutions the action
registry knows: done, ask again tomorrow, or dismiss as not-a-task. The card
text is built here, not by the model, so the id in the text and the id on the
button are always the same.

Two independent guards keep a large backlog from turning into a flood:

* ``repeat_hours`` remembers when a question's card last went out and skips it
  until the window expires.
* ``max_per_day`` caps how many cards all runs together may send on one local
  date. Questions it leaves over are not marked sent, so a later day's budget
  picks them up.

The small JSON state file lives under ``<agent_workspace>/system``: ``sent``
maps a question id to the ISO time its last card went out, ``days`` counts the
cards sent per local date. It is written temp-file-then-replace so a crash
cannot leave a half-written document behind.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.tools.base_tool import BaseTool, ToolResult
from channel.telegram.telegram_actions import send_card
from common.atomic_write import write_json_atomic
from common.log import logger
from config import conf


TASK_ID = "maintenance_cards"
_STATE_FILE = "maintenance_cards.json"

_MAX_QUESTION = 200
_MAX_DATE = 40
_MAX_ERROR = 200

# (label, verb) in the order the row shows them.
_ACTIONS: Tuple[Tuple[str, str], ...] = (
    ("✓ Done", "question_done"),
    ("Tomorrow", "question_soon"),
    ("Not a task", "question_dismiss"),
)


def _now() -> datetime:
    """The clock the cards are stamped with; tests replace this."""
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


def _state_path() -> Path:
    root = Path(str(conf().get("agent_workspace") or "~/cow")).expanduser()
    return root / "system" / _STATE_FILE


def _empty_state() -> dict:
    return {"version": 1, "sent": {}, "days": {}}


def _load_state(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _empty_state()
    if not isinstance(raw, dict):
        return _empty_state()
    sent = raw.get("sent")
    days = raw.get("days")
    return {
        "version": 1,
        "sent": sent if isinstance(sent, dict) else {},
        "days": days if isinstance(days, dict) else {},
    }


def _cards_today(state: dict, today: str) -> int:
    try:
        count = int(state["days"].get(today, 0))
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(0, count)


def _recently_sent(state: dict, question_id: int, now: datetime,
                   repeat_hours: int) -> bool:
    raw = state["sent"].get(str(question_id))
    if not isinstance(raw, str):
        return False
    try:
        sent_at = datetime.fromisoformat(raw)
    except ValueError:
        return False
    return now - sent_at < timedelta(hours=repeat_hours)


def _questions(limit: int) -> Optional[List[Any]]:
    """Read the oldest open questions, or None when the MCP tool is unusable."""
    try:
        from agent.tools.tool_manager import ToolManager

        tool = ToolManager().create_tool("questions_open")
    except Exception as exc:
        logger.warning(f"[maintenance_cards] questions_open unavailable: {type(exc).__name__}")
        return None
    if tool is None:
        return None

    try:
        runner = getattr(tool, "execute_tool", None) or tool.execute
        result = runner({"limit": limit})
    except Exception as exc:
        logger.warning(f"[maintenance_cards] questions_open failed: {type(exc).__name__}")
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
    questions = data.get("questions")
    return questions if isinstance(questions, list) else []


def _card_text(question: dict) -> str:
    """The deterministic body for one question card."""
    question_id = _positive_int(question.get("id"))
    body = _clip(question.get("question"), _MAX_QUESTION) or "Question"
    asked = _clip(question.get("asked_at"), _MAX_DATE) or "unknown"
    text = (
        "Maintenance — needs your answer\n"
        f"#{question_id} {body}\n"
        f"asked {asked}"
    )
    ref_id = (_positive_int(question.get("ref_id"))
              if question.get("ref_type") == "task" else None)
    if ref_id is not None:
        text += f" · task #{ref_id}"
    return text


def _rows(question_id: int) -> List[List[dict]]:
    return [[
        {"text": label, "verb": verb, "target": str(question_id)}
        for label, verb in _ACTIONS
    ]]


class MaintenanceCards(BaseTool):
    """Send one answerable card per due open question, rate-limited per day."""

    name: str = "maintenance_cards"
    description = (
        "Send Telegram answer cards for the oldest open maintenance questions. "
        "Each card asks one question with Done / Tomorrow / Not a task buttons. "
        "A question already sent within repeat_hours is skipped, and no more "
        "than max_per_day cards are sent on one local date across all runs. "
        "Returns nothing on success; failures are reported so they stay visible."
    )

    params: dict = {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Questions to consider this run (1-5, default 3).",
                "minimum": 1,
                "maximum": 5,
                "default": 3,
            },
            "repeat_hours": {
                "type": "integer",
                "description": (
                    "Do not re-send a question whose card went out within this "
                    "many hours (1-720, default 72)."
                ),
                "minimum": 1,
                "maximum": 720,
                "default": 72,
            },
            "max_per_day": {
                "type": "integer",
                "description": (
                    "Maximum cards sent per local date across all runs "
                    "(1-10, default 3). Questions over the cap wait for a "
                    "later day."
                ),
                "minimum": 1,
                "maximum": 10,
                "default": 3,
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
        limit = _int_arg(args.get("limit"), 3, 1, 5)
        repeat_hours = _int_arg(args.get("repeat_hours"), 72, 1, 720)
        max_per_day = _int_arg(args.get("max_per_day"), 3, 1, 10)
        chat_id = args.get("chat_id")

        now = _now()
        today = now.date().isoformat()
        path = _state_path()
        state = _load_state(path)

        remaining = max_per_day - _cards_today(state, today)
        if remaining <= 0:
            logger.info("[maintenance_cards] daily card budget already spent")
            return ToolResult.success("")

        # Fetch a wider window than we will send: the oldest questions may
        # already be carded, and newer backlog items should still surface.
        questions = _questions(20)
        if questions is None:
            return ToolResult.fail("Maintenance questions are unavailable.")

        sent = 0
        failure = ""
        budget = min(remaining, limit)
        for question in questions:
            if sent >= budget:
                break
            if not isinstance(question, dict):
                continue
            question_id = _positive_int(question.get("id"))
            if question_id is None:
                continue
            if _recently_sent(state, question_id, now, repeat_hours):
                continue

            try:
                result = send_card(
                    chat_id=chat_id,
                    text=_card_text(question),
                    rows=_rows(question_id),
                    task_id=TASK_ID,
                )
            except Exception as exc:
                logger.warning(f"[maintenance_cards] send failed: {type(exc).__name__}")
                failure = f"Maintenance card not sent ({type(exc).__name__})."
                break

            if not isinstance(result, dict) or not result.get("ok"):
                error = _clip(
                    result.get("error") if isinstance(result, dict) else "",
                    _MAX_ERROR,
                )
                logger.warning(
                    f"[maintenance_cards] send rejected: {error or 'unknown error'}"
                )
                failure = f"Maintenance card not sent: {error or 'unknown error'}"
                break

            state["sent"][str(question_id)] = now.isoformat(timespec="seconds")
            state["days"][today] = _cards_today(state, today) + 1
            sent += 1

        if sent:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json_atomic(path, state)
            except OSError as exc:
                logger.warning(
                    f"[maintenance_cards] could not save state: {type(exc).__name__}"
                )
                return ToolResult.fail(
                    "Maintenance cards were sent, but the sent state could not be saved."
                )

        if failure:
            return ToolResult.fail(failure)
        return ToolResult.success("")
