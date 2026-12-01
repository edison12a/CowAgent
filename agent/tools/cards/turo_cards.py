"""Post one Send/Discard card per pending Turo guest reply draft.

Scheduled replacement for the hourly "N drafts awaiting approval" count. Each
run lets the Turo triage tool create or refresh drafts, then reads the pending
``turo_message`` approvals and posts a card for each one that has not been
carded in the last 24 hours. A tap on Send or Discard goes through the same
approval CLI that every other approval card uses (``agent.tools.cards.actions``);
this module never sends anything to a guest itself.

Silence is the normal outcome: no pending drafts, no cards sent, empty result.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from agent.tools.base_tool import BaseTool, ToolResult
from agent.tools.cards.actions import (
    APPROVAL_TIMEOUT_SECONDS,
    KARUNGI_DIR,
    _call_tool,
    _maybe_json,
)
from channel.telegram.telegram_actions import owner_bot_token, owner_chat_id, send_card
from common.atomic_write import write_json_atomic
from common.log import logger

APPROVAL_STATE_DIR = Path(
    os.environ.get("KARUNGI_APPROVAL_STATE_DIR", "~/.karungi-approvals")
).expanduser()

KIND_TURO_MESSAGE = "turo_message"
DEDUPE_WINDOW = timedelta(hours=24)
DEDUPE_RETAIN = timedelta(days=7)
_MAX_CARDS_DEFAULT = 3
_MAX_CARDS_LIMIT = 10
_BODY_LIMIT = 280
_LABEL_LIMIT = 80
_URL_KEYS = ("thread_url", "guest_thread_url", "conversation_url", "guest_url", "url")


def _clip(text: Any, limit: int) -> str:
    return " ".join(str(text or "").split())[:limit]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(value: Any) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _run_approval_cli(argv: list[str]):
    """Run one approval CLI command and normalise to ``(ok, data, error)``."""
    python = KARUNGI_DIR / "venv" / "bin" / "python"
    script = KARUNGI_DIR / "approval_service.py"
    if not python.exists() or not script.exists():
        return False, None, "Approval service is unavailable."
    command = [str(python), str(script), *argv]
    try:
        completed = subprocess.run(
            command,
            cwd=str(KARUNGI_DIR),
            capture_output=True,
            text=True,
            timeout=APPROVAL_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return False, None, "Approval service timed out."
    except OSError:
        return False, None, "Approval service could not be started."

    data = _maybe_json(completed.stdout or "")
    if completed.returncode != 0:
        detail = ""
        if isinstance(data, dict):
            detail = _clip(data.get("error") or data.get("message") or "", 160)
        logger.warning(f"[TuroCards] approval CLI failed: rc={completed.returncode}")
        return False, data, detail or f"Approval service failed ({completed.returncode})."
    if isinstance(data, dict) and data.get("ok") is False:
        return False, data, _clip(data.get("error") or data.get("message") or "", 160)
    return True, data, ""


class TuroCards(BaseTool):
    """Draft Turo replies and card each one for a Send/Discard decision."""

    name: str = "turo_cards"
    description: str = (
        "Draft replies to unread Turo guest messages and send one Telegram card "
        "per pending draft with Send and Discard buttons. Cards are deduplicated "
        "for 24 hours, so running it hourly does not repeat the same draft. "
        "Stays silent when there is nothing new. It never sends anything to a guest."
    )

    params: dict = {
        "type": "object",
        "properties": {
            "max_cards": {
                "type": "integer",
                "description": "Maximum draft cards to send this run (default 3, max 10).",
            },
            "task_id": {
                "type": "string",
                "description": "Scheduled task id this card belongs to, if any.",
            },
        },
    }

    def __init__(
        self,
        config: Optional[dict] = None,
        *,
        call_tool=None,
        run_cli=None,
        send=None,
        now=None,
        workspace=None,
    ):
        self.config = config or {}
        self._call = call_tool or _call_tool
        self._cli = run_cli or _run_approval_cli
        self._send = send or send_card
        self._now = now or _utcnow
        if workspace:
            self.cwd = str(workspace)

    def is_available(self) -> bool:
        return bool(owner_bot_token()) and owner_chat_id() is not None

    # ------------------------------------------------------------ execution

    def execute(self, args: dict) -> ToolResult:
        stats = {
            "drafts": 0,
            "pending": 0,
            "shown": 0,
            "cards": 0,
            "skipped_recent": 0,
            "errors": 0,
            "unread": 0,
        }
        try:
            return self._execute(args or {}, stats)
        except Exception as exc:
            # Never let an unexpected shape turn into a traceback on a schedule.
            logger.warning(f"[TuroCards] failed: {type(exc).__name__}")
            stats["errors"] += 1
            return ToolResult.fail("Turo cards failed.")
        finally:
            self._record(stats)

    def _execute(self, args: dict, stats: dict) -> ToolResult:
        max_cards = self._max_cards(args.get("max_cards"))
        task_id = str(args.get("task_id") or "")

        # Drafts first: the triage tool refreshes the queue this run reads.
        ok, drafts, error = self._call("turo_reply_draft", {"limit": 5})
        if not ok:
            logger.warning(f"[TuroCards] draft tool failed: {error or 'unknown'}")
            stats["errors"] += 1
            return ToolResult.fail(f"Turo drafting failed: {_clip(error or 'unknown error', 160)}")
        stats["drafts"] = self._int_field(drafts, "enqueued")

        # Context counts only; a failure here must not block the cards.
        ok, messages, error = self._call("turo_guest_messages", {"limit": 10})
        if not ok:
            logger.warning(f"[TuroCards] guest messages failed: {error or 'unknown'}")
            stats["errors"] += 1
            unread = 0
        else:
            unread = self._int_field(messages, "count")
        stats["unread"] = unread

        ok, listing, error = self._cli(
            ["list", "--json", "--state-dir", str(APPROVAL_STATE_DIR)]
        )
        if not ok:
            logger.warning(f"[TuroCards] approval list failed: {error or 'unknown'}")
            stats["errors"] += 1
            return ToolResult.fail("Turo approvals are unavailable.")

        rows = listing.get("approvals") if isinstance(listing, dict) else None
        if not isinstance(rows, list):
            rows = []
        pending = [
            row for row in rows
            if isinstance(row, dict)
            and row.get("kind") == KIND_TURO_MESSAGE
            and row.get("status") == "pending"
        ]
        stats["pending"] = len(pending)

        now = self._now()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        now = now.astimezone(timezone.utc)

        state = self._load_state()
        eligible = []
        for row in pending:
            approval_id = self._approval_id(row)
            if approval_id is None:
                stats["errors"] += 1
                continue
            carded_at = _parse_iso(state.get(str(approval_id)))
            if carded_at is not None and now - carded_at < DEDUPE_WINDOW:
                stats["skipped_recent"] += 1
                continue
            eligible.append(approval_id)

        selected = eligible[:max_cards]
        stats["shown"] = len(selected)
        for approval_id in selected:
            ok, preview, error = self._cli(
                ["preview", str(approval_id), "--json", "--state-dir",
                 str(APPROVAL_STATE_DIR)]
            )
            approval = preview.get("approval") if isinstance(preview, dict) else None
            if not ok or not isinstance(approval, dict):
                logger.warning(f"[TuroCards] preview {approval_id} skipped: {error or 'no payload'}")
                stats["errors"] += 1
                continue
            preview_id = self._approval_id(approval)
            if preview_id is not None and preview_id != approval_id:
                logger.warning(f"[TuroCards] preview id mismatch for {approval_id}")
                stats["errors"] += 1
                continue
            if approval.get("kind") not in (None, KIND_TURO_MESSAGE) or \
                    approval.get("status") not in (None, "pending"):
                # Decided between list and preview; a card now would only fail.
                logger.info(f"[TuroCards] approval {approval_id} is no longer pending")
                continue

            text = self._card_text(approval)
            rows_out = self._card_rows(approval_id, approval)
            try:
                result = self._send(
                    chat_id=None, text=text, rows=rows_out, task_id=task_id
                )
            except Exception as exc:
                logger.warning(f"[TuroCards] card {approval_id} not sent: {type(exc).__name__}")
                stats["errors"] += 1
                continue
            if not isinstance(result, dict) or not result.get("ok"):
                detail = result.get("error") if isinstance(result, dict) else ""
                logger.warning(f"[TuroCards] card {approval_id} not sent: {_clip(detail, 120)}")
                stats["errors"] += 1
                continue

            state[str(approval_id)] = now.isoformat(timespec="seconds")
            self._save_state(state, now)
            stats["cards"] += 1

        return ToolResult.success("")

    # ---------------------------------------------------------------- cards

    @staticmethod
    def _max_cards(value: Any) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            return _MAX_CARDS_DEFAULT
        return max(1, min(number, _MAX_CARDS_LIMIT))

    @staticmethod
    def _int_field(data: Any, key: str) -> int:
        if not isinstance(data, dict):
            return 0
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            return 0
        return value

    @staticmethod
    def _approval_id(record: dict) -> Optional[int]:
        value = record.get("id") if isinstance(record, dict) else None
        if isinstance(value, bool) or value is None:
            return None
        try:
            number = int(value)
        except (TypeError, ValueError):
            return None
        return number if number > 0 else None

    @staticmethod
    def _card_text(approval: dict) -> str:
        guest = _clip(approval.get("guest"), _LABEL_LIMIT)
        vehicle = _clip(approval.get("vehicle"), _LABEL_LIMIT)
        body = _clip(approval.get("body"), _BODY_LIMIT)
        reservation = approval.get("reservation_id")
        has_reservation = (
            reservation not in (None, "") and not isinstance(reservation, bool)
        )
        if guest and vehicle:
            header = f"Turo draft — {guest} · {vehicle}"
        elif guest:
            header = f"Turo draft — {guest}"
        elif has_reservation:
            header = f"Turo draft — reservation {reservation}"
        else:
            header = "Turo draft — guest message"
        lines = [header, f'"{body}"']
        if has_reservation:
            line = f"Reservation {reservation}"
            trip_status = _clip(approval.get("trip_status"), 40)
            if trip_status:
                line += f" · {trip_status}"
            start = _clip(approval.get("trip_start"), 10)
            end = _clip(approval.get("trip_end"), 10)
            if start and end:
                line += f" · {start}–{end}"
            lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def _thread_url(approval: dict) -> str:
        for key in _URL_KEYS:
            value = approval.get(key)
            if isinstance(value, str) and value.strip().lower().startswith(
                ("http://", "https://")
            ):
                return value.strip()
        thread_ref = approval.get("thread_ref")
        if isinstance(thread_ref, str) and thread_ref.strip().lower().startswith(
            ("http://", "https://")
        ):
            return thread_ref.strip()
        recipient_ref = approval.get("recipient_ref")
        if isinstance(recipient_ref, str) and recipient_ref.strip().lower().startswith(
            ("http://", "https://")
        ):
            return recipient_ref.strip()
        return ""

    @classmethod
    def _card_rows(cls, approval_id: int, approval: dict) -> list:
        target = str(approval_id)
        row = [
            {"text": "Send", "verb": "approval_approve", "target": target},
            {"text": "Discard", "verb": "approval_reject", "target": target,
             "payload": {"reason": "discarded from Telegram"}},
        ]
        url = cls._thread_url(approval)
        if url:
            row.append({"text": "Open thread", "url": url})
        return [row]

    # --------------------------------------------------------------- state

    def _workspace(self) -> Path:
        if self.cwd:
            return Path(self.cwd)
        # Scheduled tool_call actions do not set ``cwd``; the default agent's
        # workspace is still the right home for state and daily logs.
        try:
            from common.state_dir import state_root
            return Path(state_root())
        except Exception:
            return Path(os.getcwd())

    def _state_path(self) -> Path:
        return self._workspace() / "system" / "turo_cards.json"

    def _load_state(self) -> dict:
        path = self._state_path()
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return {}
        try:
            data = json.loads(raw)
        except ValueError:
            logger.warning("[TuroCards] dedupe state is unreadable; starting fresh")
            return {}
        if not isinstance(data, dict):
            return {}
        return {
            str(key): value for key, value in data.items()
            if self._approval_id({"id": key}) is not None and isinstance(value, str)
        }

    def _save_state(self, state: dict, now: datetime) -> None:
        cutoff = now - DEDUPE_RETAIN
        kept = {}
        for key, value in state.items():
            moment = _parse_iso(value)
            if moment is not None and moment >= cutoff:
                kept[key] = value
        path = self._state_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(path, kept, indent=2)
            os.chmod(path, 0o600)
        except OSError as exc:
            logger.warning(f"[TuroCards] dedupe state not saved: {type(exc).__name__}")

    # ---------------------------------------------------------------- log

    def _record(self, stats: dict) -> None:
        logger.info(
            f"[TuroCards] drafts={stats.get('drafts', 0)} "
            f"pending={stats.get('pending', 0)} shown={stats.get('shown', 0)} "
            f"cards={stats.get('cards', 0)} "
            f"skipped_recent={stats.get('skipped_recent', 0)} "
            f"errors={stats.get('errors', 0)} unread={stats.get('unread', 0)}"
        )
        try:
            stamp = self._now()
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            stamp = stamp.astimezone(timezone.utc)
            entry = {
                "task": "turo_cards",
                "at": stamp.isoformat(timespec="seconds"),
                **stats,
            }
            path = (self._workspace() / "logs" / "daily"
                    / f"{stamp.date().isoformat()}.log")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, sort_keys=True) + "\n")
        except Exception as exc:
            logger.debug(f"[TuroCards] daily log skipped: {type(exc).__name__}")
