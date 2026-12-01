"""Execute the verb behind a Telegram card button.

The callback handler owns the Telegram side; this module owns the meaning of a
tap. Each verb maps to exactly one existing tool call (MCP for tasks, mail and
questions; the approval CLI for approvals), so a button can never do more than
the tool it names. Ids always come from the registry row -- never from the
button, which only carried an opaque token -- and an unknown verb is refused
rather than guessed at.

``run_action`` returns ``(ok, outcome, extra)``. ``outcome`` is written into
the edited card ("Selected: <outcome> ✓"), so it is short, human and never
contains a token. It never raises: the handler must be able to finish the
registry row even when the tool layer explodes.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from common.atomic_write import write_json_atomic
from common.log import logger
from config import conf

# The approval queue's only public interface is its CLI; it is deliberately not
# exposed over MCP. Overridable so tests never spawn the real service.
KARUNGI_DIR = Path(os.environ.get("KARUNGI_AI_DIR", "/Users/black/projects/karungiAI"))
APPROVAL_TIMEOUT_SECONDS = 60

_ID_RE = re.compile(r"^[0-9]{1,18}$")
_MAIL_ID_RE = re.compile(r"^[^\s\x00-\x1f]{1,200}$")
_MAX_OUTCOME = 200


def _clip(text: Any, limit: int = _MAX_OUTCOME) -> str:
    value = " ".join(str(text or "").split())
    return value[:limit]


def _payload_dict(row: dict) -> dict:
    raw = row.get("payload") or ""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip().startswith("{"):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def _maybe_json(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if not text.startswith(("{", "[")):
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _call_tool(name: str, args: dict):
    """Call one tool and normalise its result to ``(ok, data, error)``.

    ``ToolResult.result`` is JSON text for MCP tools and plain text for local
    ones; both are accepted. A parsed ``ok: false`` is a failure even though
    the transport succeeded.
    """
    from agent.tools.tool_manager import ToolManager

    tool = ToolManager().create_tool(name)
    if tool is None:
        return False, None, f"{name} is not available"
    runner = getattr(tool, "execute_tool", None) or tool.execute
    result = runner(dict(args))
    status = getattr(result, "status", "")
    raw = getattr(result, "result", None)
    if status != "success":
        data = _maybe_json(raw)
        if isinstance(data, dict):
            return False, data, _clip(data.get("error") or data.get("reply") or status)
        return False, None, _clip(raw or status or "tool failed")

    data = _maybe_json(raw)
    if isinstance(data, dict) and data.get("ok") is False:
        return False, data, _clip(data.get("error") or data.get("reply") or "tool refused")
    return True, data, ""


def _find_task_id(data: Any) -> Optional[int]:
    if not isinstance(data, dict):
        return None
    candidates = [data.get("task_id"), (data.get("task") or {}).get("task_id")
                  if isinstance(data.get("task"), dict) else None,
                  (data.get("data") or {}).get("task_id")
                  if isinstance(data.get("data"), dict) else None]
    for value in candidates:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    return None


def _require_id(row: dict, noun: str) -> int:
    target = str(row.get("target") or "").strip()
    if not _ID_RE.fullmatch(target) or int(target) <= 0:
        raise ValueError(f"{noun} id is missing")
    return int(target)


def _require_mail_id(row: dict) -> str:
    target = str(row.get("target") or "").strip()
    if not _MAIL_ID_RE.fullmatch(target):
        raise ValueError("message id is missing")
    return target


def _now() -> datetime:
    return datetime.now()


def _fmt(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M")


def _tomorrow_nine() -> datetime:
    return (_now() + timedelta(days=1)).replace(
        hour=9, minute=0, second=0, microsecond=0
    )


def _owner_uid() -> str:
    allowed = conf().get("telegram_allowed_user_ids") or []
    if isinstance(allowed, list) and allowed:
        return str(allowed[0])
    return "unknown"


def _run_approval(verb: str, approval_id: int) -> tuple:
    python = KARUNGI_DIR / "venv" / "bin" / "python"
    script = KARUNGI_DIR / "approval_service.py"
    if not python.exists() or not script.exists():
        return False, None, "Approval service is unavailable."
    command = [
        str(python), str(script), verb, str(approval_id),
        "--actor", f"telegram:{_owner_uid()}", "--json",
    ]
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
            detail = _clip(data.get("error") or data.get("message") or "")
        logger.warning(
            f"[CardAction] approval {verb} failed: rc={completed.returncode}"
        )
        return False, data, detail or f"Approval service failed ({completed.returncode})."
    if isinstance(data, dict) and data.get("ok") is False:
        return False, data, _clip(data.get("error") or data.get("message") or "Approval refused.")
    return True, data, ""


# ---------------------------------------------------------------- verbs


def _task_done(row: dict):
    task_id = _require_id(row, "task")
    ok, data, error = _call_tool("task_update", {"task_id": task_id, "status": "done"})
    return ok, f"Task #{task_id} closed", data, error


def _task_snooze(row: dict):
    task_id = _require_id(row, "task")
    due = _fmt(_now() + timedelta(hours=1))
    ok, data, error = _call_tool("task_update", {"task_id": task_id, "due_at": due})
    return ok, "Snoozed 1 hour", data, error


def _task_tomorrow(row: dict):
    task_id = _require_id(row, "task")
    due = _fmt(_tomorrow_nine())
    ok, data, error = _call_tool("task_update", {"task_id": task_id, "due_at": due})
    return ok, "Moved to tomorrow 09:00", data, error


def _question(row: dict, resolution: str, outcome: str):
    question_id = _require_id(row, "question")
    args = {"question_id": question_id, "resolution": resolution}
    if resolution == "reschedule":
        args["due_at"] = _payload_dict(row).get("due_at") or _fmt(_tomorrow_nine())
    ok, data, error = _call_tool("question_resolve", args)
    return ok, outcome, data, error


def _mail_read(row: dict):
    message_id = _require_mail_id(row)
    ok, data, error = _call_tool("mail_mark_read_auto", {"message_id": message_id})
    return ok, "Marked read", data, error


def _mail_archive(row: dict):
    message_id = _require_mail_id(row)
    ok, data, error = _call_tool("mail_archive", {"message_id": message_id})
    if not ok:
        return False, "", data, error
    confirmation = (data or {}).get("confirmation_id") if isinstance(data, dict) else None
    if not confirmation:
        return False, "", data, "Archive was not confirmed."
    ok, confirmed, error = _call_tool(
        "mail_archive", {"message_id": message_id, "confirmation_id": confirmation}
    )
    return ok, "Archived", confirmed, error


def _mail_task(row: dict):
    message_id = _require_mail_id(row)
    payload = _payload_dict(row)
    title = _clip(payload.get("title") or payload.get("subject")
                  or "Follow up on email", 200)
    description = _clip(
        " ".join(part for part in (
            payload.get("from") or "",
            payload.get("subject") or "",
            f"message {message_id}",
        ) if part),
        1000,
    )
    args = {"title": title, "description": description, "dedupe": True}
    ok, data, error = _call_tool("task_add", args)
    if not ok:
        return False, "", data, error
    task_id = _find_task_id(data)
    outcome = f"Task #{task_id} added" if task_id else "Task added"
    return True, outcome, data, ""


def _workspace() -> Path:
    root = str(conf().get("agent_workspace") or "~/cow")
    return Path(root).expanduser()


def _hidden_path() -> Path:
    return _workspace() / "system" / "digest_hidden.json"


def _load_hidden(path: Path) -> dict:
    """Read the hidden-key file, tolerating a missing or damaged one."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}

    listed = raw.get("keys")
    keys = list(listed) if isinstance(listed, list) else []
    previous = raw.get("hidden")
    if isinstance(previous, dict):
        keys.extend(previous.keys())

    merged = []
    for key in keys:
        text = str(key or "").strip()
        if text and text not in merged:
            merged.append(text)
    return {"version": 1, "keys": merged}


def _save_listing(row: dict):
    """Turn a listing into one deduped follow-up task."""
    payload = _payload_dict(row)
    url = str(payload.get("url") or row.get("target") or "").strip()
    raw_title = payload.get("title") or payload.get("name") or url or "listing"
    title = _clip(f"Follow up: {raw_title}", 200)
    price = _clip(payload.get("price"), 40)
    source = _clip(payload.get("source"), 40)
    description = _clip(
        " · ".join(part for part in (source, price, url) if part), 1000
    )
    args = {"title": title, "description": description, "dedupe": True}
    ok, data, error = _call_tool("task_add", args)
    if not ok:
        return False, "", data, error
    task_id = _find_task_id(data)
    outcome = f"Saved as task #{task_id}" if task_id else "Saved as task"
    return True, outcome, data, ""


def _hide_listing(row: dict):
    """Merge one stable listing key into the hidden list, atomically."""
    payload = _payload_dict(row)
    key = str(
        payload.get("key") or payload.get("url") or row.get("target") or ""
    ).strip()
    if not key:
        raise ValueError("listing key is missing")
    if len(key) > 2000:
        raise ValueError("listing key is too long")

    path = _hidden_path()
    data = _load_hidden(path)
    if key not in data["keys"]:
        data["keys"].append(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, data)
    # write_json_atomic keeps an existing file's mode; a new file follows the
    # umask, so pin the hidden list private either way.
    os.chmod(path, 0o600)
    return True, "Hidden", {"key": key}, ""


def _mail_open(row: dict):
    message_id = _require_mail_id(row)
    ok, data, error = _call_tool("mail_thread", {"message_id": message_id})
    if not ok:
        return False, "", data, error
    body = ""
    if isinstance(data, dict):
        body = str(data.get("reply") or data.get("body") or data.get("text") or "")
    if not body.strip():
        return False, "", None, "Email body is unavailable."
    return True, "Opened", {"append_text": body[:3200]}, ""


def _approval(row: dict, verb: str, outcome: str):
    approval_id = _require_id(row, "approval")
    ok, data, error = _run_approval(verb, approval_id)
    return ok, outcome, data, error


def run_action(row: dict) -> tuple:
    """Run one stored action. Returns ``(ok: bool, outcome: str, extra)``."""
    if not isinstance(row, Mapping):
        return False, "Invalid action.", None
    row = dict(row)
    verb = str(row.get("verb") or "")
    try:
        if verb == "task_done":
            ok, outcome, data, error = _task_done(row)
        elif verb == "task_snooze":
            ok, outcome, data, error = _task_snooze(row)
        elif verb == "task_tomorrow":
            ok, outcome, data, error = _task_tomorrow(row)
        elif verb == "question_done":
            ok, outcome, data, error = _question(row, "done", "Question answered")
        elif verb == "question_dismiss":
            ok, outcome, data, error = _question(row, "dismiss", "Question dismissed")
        elif verb == "question_soon":
            ok, outcome, data, error = _question(
                row, "reschedule", "Question rescheduled"
            )
        elif verb == "mail_read":
            ok, outcome, data, error = _mail_read(row)
        elif verb == "mail_open":
            ok, outcome, data, error = _mail_open(row)
        elif verb == "mail_archive":
            ok, outcome, data, error = _mail_archive(row)
        elif verb == "mail_task":
            ok, outcome, data, error = _mail_task(row)
        elif verb == "save_listing":
            ok, outcome, data, error = _save_listing(row)
        elif verb == "hide_listing":
            ok, outcome, data, error = _hide_listing(row)
        elif verb == "approval_approve":
            ok, outcome, data, error = _approval(row, "approve", "Approved")
        elif verb == "approval_reject":
            ok, outcome, data, error = _approval(row, "reject", "Rejected")
        elif verb == "noop":
            return True, "Noted", None
        else:
            logger.warning(f"[CardAction] unknown verb refused: {verb[:40]!r}")
            return False, "Unknown action.", None
    except ValueError as exc:
        return False, _clip(exc) or "Action is incomplete.", None
    except Exception as exc:
        logger.warning(f"[CardAction] {verb[:40]} failed: {type(exc).__name__}")
        return False, "Action failed.", None

    if ok:
        extra = data if isinstance(data, dict) else None
        return True, _clip(outcome), extra
    return False, _clip(error) or "Action failed.", data if isinstance(data, dict) else None
