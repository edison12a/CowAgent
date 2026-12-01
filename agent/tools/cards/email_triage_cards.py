"""Deterministic email triage: score unread mail, act, and card the owner.

The hourly email job used to be a model prompt. A small model re-read the same
mail every hour, occasionally forgot to dedupe tasks or marked a message read
after a failed score, and its summary was another message in the chat. This
tool does the same job with fixed thresholds:

* score below 3 -> mark read
* 3 to below 5 -> add to the suggested-read list
* 5 to below 7 -> add a task due today
* 7 and above -> the same task, priority urgent

Messages scoring 3 or more get one Telegram card each, with Open / Mark read /
Add task buttons whose targets are the real message id. Cards are capped per
run and per local day, so a mailbox that stays unread cannot repost the same
batch every hour. Everything else is silent: the cards are the message, and a
run that found nothing returns an empty result.

The MCP transport is the module-level ``call_tool(name, args)`` seam, and the
Telegram transport is ``send_card``. Tests monkeypatch both; neither is called
until ``execute`` runs.
"""

from __future__ import annotations

import contextlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from agent.tools.base_tool import BaseTool, ToolResult
from channel.telegram.telegram_actions import send_card
from common.log import logger

try:  # POSIX only; Windows falls back to the atomic replace alone.
    import fcntl
except ImportError:  # pragma: no cover - exercised on Windows only
    fcntl = None

STATE_FILE = "email_triage_cards.json"
DAILY_LOG_TASK = "email_triage"
CARD_SNIPPET_LIMIT = 140


def _now() -> datetime:
    """Local wall clock. A seam so tests can cross midnight without waiting."""
    return datetime.now()


def call_tool(name: str, args: Dict[str, Any]):
    """Call one tool and normalise its result to ``(ok, data, error)``.

    This is the injectable MCP seam. ``ToolResult.result`` is JSON text for MCP
    tools, so the normaliser parses it; a parsed ``ok: false`` is a failure even
    though the transport succeeded.
    """
    from agent.tools.cards.actions import _call_tool

    return _call_tool(name, args)


def _call_safely(name: str, args: Dict[str, Any]):
    """``call_tool`` with a transport exception folded into a failed result."""
    try:
        return call_tool(name, args)
    except Exception as exc:
        logger.warning(
            "[email_triage_cards] %s failed: %s", name, type(exc).__name__
        )
        return False, None, type(exc).__name__


def _clip(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


def _bounded(params: Dict[str, Any], name: str, default: int,
             low: int, high: int) -> int:
    value = (params or {}).get(name, default)
    if isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(low, min(number, high))


def _optional_chat_id(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _read_days(state_path: Path) -> dict:
    """The per-date card counts already reserved in this workspace."""
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    days = data.get("days")
    if not isinstance(days, dict):
        return {}
    clean = {}
    for key, value in days.items():
        try:
            count = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if isinstance(key, str) and count > 0:
            clean[key] = count
    return clean


def _sent_on(days: dict, today: str) -> int:
    try:
        return max(0, int(days.get(today, 0)))
    except (TypeError, ValueError, OverflowError):
        return 0


def _write_days(state_path: Path, days: dict, today: str, sent: int) -> None:
    from common.atomic_write import write_json_atomic

    merged = dict(days)
    merged[today] = int(sent)
    # A year of dates is still a tiny file, but only recent budgets matter.
    for stale in sorted(merged)[:-31]:
        merged.pop(stale, None)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        state_path, {"version": 1, "days": merged}, indent=2
    )
    try:
        os.chmod(state_path, 0o600)
    except OSError:
        pass


@contextlib.contextmanager
def _cards_lock(state_path: Path):
    """A stable lock inode beside the state file.

    The state file is replaced atomically, so locking it directly would let a
    process that opens the new inode proceed while the old holder still runs.
    The lock file is never unlinked.
    """
    state_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_path.with_suffix(".lock")
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def _reserve_cards(state_path: Path, today: str, wanted: int, cap: int) -> int:
    """Reserve up to ``wanted`` cards against today's budget, before sending.

    Reserving first means two overlapping runs cannot both see the same last
    slot. A crash after reserving loses a slot rather than exceeding the cap.
    """
    if wanted <= 0:
        return 0
    with _cards_lock(state_path):
        days = _read_days(state_path)
        sent = _sent_on(days, today)
        allowed = min(wanted, max(0, int(cap) - sent))
        if allowed:
            _write_days(state_path, days, today, sent + allowed)
        return allowed


def _append_daily_log(workspace: Path, now: datetime, counts: Dict[str, int]) -> None:
    """Append one JSONL record with a single O_APPEND write."""
    directory = workspace / "logs" / "daily"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (now.strftime("%Y-%m-%d") + ".log")
    record = {
        "ts": now.isoformat(timespec="seconds"),
        "task": DAILY_LOG_TASK,
        "counts": counts,
        "summary": (
            "Email triage: {checked} checked, {read} marked read, "
            "{suggested} suggested-read, {general} general tasks added, "
            "{urgent} urgent tasks added.".format(**counts)
        ),
    }
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    data = line.encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        written = os.write(fd, data)
        if written != len(data):
            logger.warning(
                "[email_triage_cards] short daily log append: %s of %s bytes",
                written, len(data),
            )
    finally:
        os.close(fd)


def _log_safely(workspace: Path, now: datetime, counts: Dict[str, int]) -> None:
    """A log that cannot write must not turn a completed triage into a failure."""
    try:
        _append_daily_log(workspace, now, counts)
    except OSError as exc:
        logger.warning("[email_triage_cards] daily log write failed: %s", exc)


def _card_text(candidate: Dict[str, Any]) -> str:
    snippet = _clip(candidate.get("snippet"), CARD_SNIPPET_LIMIT)
    return (
        f"📧 {candidate['sender']} — {candidate['subject']}\n"
        f"\"{snippet}\" · score {candidate['score']}"
    )


def _card_rows(candidate: Dict[str, Any]) -> list:
    message_id = candidate["message_id"]
    subject = candidate["subject"]
    return [[
        {"text": "Open", "verb": "mail_open", "target": message_id},
        {"text": "Mark read", "verb": "mail_read", "target": message_id},
        {
            "text": "Add task",
            "verb": "mail_task",
            "target": message_id,
            "payload": {
                "title": subject,
                "from": candidate["sender"],
                "subject": subject,
                "snippet": candidate["snippet"],
            },
        },
    ]]


class EmailTriageCards(BaseTool):
    """Triage unread mail by urgency and send one action card per message."""

    name: str = "email_triage_cards"
    description: str = (
        "Triage unread email deterministically. Reads recent mail, scores each "
        "message's urgency, marks low-urgency mail read, files medium-urgency "
        "mail to the suggested-read list, adds tasks for high-urgency mail, "
        "and sends one action card per notable email. Silent when there is "
        "nothing to report; cards are capped per run and per day."
    )

    params: dict = {
        "type": "object",
        "properties": {
            "minutes": {
                "type": "integer",
                "minimum": 1,
                "maximum": 1440,
                "default": 60,
                "description": "Only consider unread mail from the last N minutes.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "default": 50,
                "description": "Maximum messages to score in one run.",
            },
            "max_cards": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "default": 4,
                "description": "Maximum cards this run.",
            },
            "max_cards_per_day": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "default": 6,
                "description": (
                    "Maximum cards sent for one local day across all runs; "
                    "extra eligible messages are still triaged but not carded."
                ),
            },
            "chat_id": {
                "type": "integer",
                "description": "Override the owner chat. Defaults to the owner's private chat.",
            },
        },
        "required": [],
    }

    def __init__(self, config: Optional[dict] = None,
                 workspace_root: Optional[str] = None):
        self.config = config or {}
        self.workspace_root = workspace_root

    def _workspace(self) -> Path:
        if self.workspace_root:
            return Path(self.workspace_root).expanduser()
        try:
            from common.state_dir import state_root

            return Path(state_root())
        except Exception:
            # Scheduled tool_call actions run before routing; if the Agent
            # registry is unavailable, the configured workspace still names
            # the right home for state and daily logs.
            from config import conf

            return Path(str(conf().get("agent_workspace") or "~/cow")).expanduser()

    def _score(self, subject: str, snippet: str):
        """Return ``(score, reason)`` or ``None`` when scoring failed."""
        text = f"{subject}\n{snippet}"
        ok, data, error = _call_safely(
            "evaluate_task_urgency", {"kind": "email", "text": text[:4000]}
        )
        if not ok or not isinstance(data, dict):
            logger.warning(
                "[email_triage_cards] urgency scoring failed: %s", error or "no data"
            )
            return None
        try:
            score = int(data.get("score"))
        except (TypeError, ValueError, OverflowError):
            logger.warning("[email_triage_cards] urgency score was not an integer")
            return None
        if not 1 <= score <= 10:
            logger.warning("[email_triage_cards] urgency score out of range: %s", score)
            return None
        return score, str(data.get("reason") or "")

    def execute(self, params: Dict[str, Any]) -> ToolResult:
        if not isinstance(params, dict):
            params = {}
        minutes = _bounded(params, "minutes", 60, 1, 1440)
        limit = _bounded(params, "limit", 50, 1, 100)
        max_cards = _bounded(params, "max_cards", 4, 1, 10)
        max_cards_per_day = _bounded(params, "max_cards_per_day", 6, 1, 50)
        chat_id = _optional_chat_id(params.get("chat_id"))

        workspace = self._workspace()
        now = _now()
        today = now.strftime("%Y-%m-%d")

        counts = {
            "checked": 0,
            "read": 0,
            "suggested": 0,
            "general": 0,
            "urgent": 0,
            "errors": 0,
            "skipped_cards": 0,
        }

        ok, data, error = _call_safely(
            "mail_recent", {"minutes": minutes, "limit": limit}
        )
        if not ok:
            logger.warning(
                "[email_triage_cards] mail unavailable: %s", error or "unknown error"
            )
            counts["errors"] += 1
            _log_safely(workspace, now, counts)
            return ToolResult.fail("Email triage: mail could not be read.")
        messages = data.get("messages") if isinstance(data, dict) else None
        if not isinstance(messages, list):
            logger.warning("[email_triage_cards] mail result had no messages list")
            counts["errors"] += 1
            _log_safely(workspace, now, counts)
            return ToolResult.fail("Email triage: mail returned an unexpected result.")

        candidates = []
        for message in messages[:limit]:
            counts["checked"] += 1
            if not isinstance(message, dict):
                counts["errors"] += 1
                continue

            message_id = str(message.get("message_id") or "").strip()
            if not message_id:
                counts["errors"] += 1
                continue

            sender = _clip(message.get("from"), 120) or "unknown sender"
            subject = _clip(message.get("subject"), 200) or "(no subject)"
            snippet = _clip(message.get("snippet"), 1000)

            scored = self._score(subject, snippet)
            if scored is None:
                # Leave the message exactly as it was: not read, not filed.
                counts["errors"] += 1
                continue
            score, _reason = scored

            if score < 3:
                acted, _, _ = _call_safely(
                    "mail_mark_read_auto", {"message_id": message_id}
                )
                if acted:
                    counts["read"] += 1
                else:
                    counts["errors"] += 1
                continue

            if score < 5:
                acted, _, _ = _call_safely("mail_suggested_read_add", {
                    "message_id": message_id,
                    "from": sender,
                    "subject": subject,
                    "snippet": snippet[:200],
                    "score": score,
                })
                if acted:
                    counts["suggested"] += 1
                else:
                    counts["errors"] += 1
            else:
                task = {
                    "title": subject,
                    "description": f"{sender}: {snippet}",
                    "due_at": today,
                    "urgency_score": score,
                    "dedupe": True,
                }
                if score >= 7:
                    task["priority"] = "urgent"
                acted, _, _ = _call_safely("task_add", task)
                if acted:
                    counts["urgent" if score >= 7 else "general"] += 1
                else:
                    counts["errors"] += 1

            candidates.append({
                "message_id": message_id,
                "sender": sender,
                "subject": subject,
                "snippet": snippet,
                "score": score,
            })

        if candidates:
            wanted = min(len(candidates), max_cards)
            try:
                allowed = _reserve_cards(
                    workspace / "system" / STATE_FILE,
                    today,
                    wanted,
                    max_cards_per_day,
                )
            except Exception as exc:
                logger.warning(
                    "[email_triage_cards] could not reserve daily cards: %s",
                    type(exc).__name__,
                )
                allowed = 0
                counts["errors"] += 1

            to_send = candidates[:allowed]
            counts["skipped_cards"] = len(candidates) - len(to_send)
            for candidate in to_send:
                try:
                    result = send_card(
                        chat_id=chat_id,
                        text=_card_text(candidate),
                        rows=_card_rows(candidate),
                        task_id=self.name,
                    )
                except Exception as exc:
                    logger.warning(
                        "[email_triage_cards] card send failed: %s",
                        type(exc).__name__,
                    )
                    counts["errors"] += 1
                    continue
                if not isinstance(result, dict) or not result.get("ok"):
                    logger.warning(
                        "[email_triage_cards] card not sent: %s",
                        (result or {}).get("error") if isinstance(result, dict)
                        else "no result",
                    )
                    counts["errors"] += 1

        _log_safely(workspace, now, counts)
        return ToolResult.success("", ext_data={"counts": counts})
