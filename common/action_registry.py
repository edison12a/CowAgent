"""Durable, single-use tokens behind Telegram card buttons.

A card button carries a short opaque token in ``callback_data``; everything the
action needs -- chat, message, verb, target, the text the card showed -- lives
in this registry. That keeps ids and message text out of Telegram's callback
payload (which is visible to the client and capped at 64 bytes) and lets the
handler re-check the target after a restart.

Execution is single-use by construction. ``begin_action`` runs under
``BEGIN IMMEDIATE`` and moves ``open`` to ``running``; a second tap -- or a
second process -- sees ``running`` and is refused. A row that expired is marked
``stale`` and refused. ``finish_action`` records the outcome and keeps the row
for audit; ``reset_action`` reopens a *failed* row so a Retry button can reuse
the same token without ever reopening a successful one.

The database is private state: ``~/.karungi-actions/actions.db`` in a 0700
directory, file 0600, WAL journal. Every function opens its own connection and
closes it before returning; no connection is shared across threads, and none is
cached at module level. This module is standard library only -- no Telegram,
no network, no config.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import stat
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

# Points at the database file, not its directory. Tests set this to a temp
# path; the default never moves once a card has been sent.
DB_ENV = "KARUNGI_ACTIONS_DB"

DEFAULT_TTL_SECONDS = 7 * 24 * 60 * 60

STATES = ("open", "running", "done", "failed", "stale")

MAX_TARGET_CHARS = 512
MAX_PAYLOAD_CHARS = 4096
MAX_LABEL_CHARS = 120
MAX_CARD_TEXT_CHARS = 4096

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{20,64}$")
_VERB_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS actions (
    token       TEXT PRIMARY KEY,
    chat_id     INTEGER NOT NULL DEFAULT 0,
    message_id  INTEGER NOT NULL DEFAULT 0,
    task_id     TEXT NOT NULL DEFAULT '',
    verb        TEXT NOT NULL,
    target      TEXT NOT NULL DEFAULT '',
    payload     TEXT NOT NULL DEFAULT '',
    label       TEXT NOT NULL DEFAULT '',
    card_text   TEXT NOT NULL DEFAULT '',
    state       TEXT NOT NULL DEFAULT 'open'
                CHECK (state IN ('open','running','done','failed','stale')),
    created_at  INTEGER NOT NULL,
    expires_at  INTEGER NOT NULL,
    result      TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS actions_state_expiry ON actions(state, expires_at);
"""


class ActionRegistryError(Exception):
    """A caller-safe registry failure; the message never contains a token."""


def db_path() -> Path:
    override = os.environ.get(DB_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".karungi-actions" / "actions.db"


def _ensure_private_dir(path: Path) -> None:
    if path.is_symlink():
        raise ActionRegistryError("Action state directory must not be a symlink.")
    if path.exists():
        try:
            info = path.stat()
        except OSError:
            raise ActionRegistryError("Action state directory is unreadable.") from None
        if not stat.S_ISDIR(info.st_mode):
            raise ActionRegistryError("Action state directory is not a directory.")
    else:
        try:
            path.mkdir(parents=True, mode=0o700)
        except OSError:
            raise ActionRegistryError("Could not create the action state directory.") from None
    try:
        os.chmod(path, 0o700)
    except OSError:
        raise ActionRegistryError("Could not secure the action state directory.") from None


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """One private connection for one call, with the schema in place."""
    path = db_path()
    _ensure_private_dir(path.parent)
    if path.is_symlink():
        raise ActionRegistryError("Action database must not be a symlink.")
    if not path.exists():
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)
        except OSError:
            raise ActionRegistryError("Could not create the action database.") from None
    try:
        os.chmod(path, 0o600)
    except OSError:
        raise ActionRegistryError("Could not secure the action database.") from None

    try:
        conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
    except sqlite3.Error:
        raise ActionRegistryError("Could not open the action database.") from None
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(_SCHEMA)
        # WAL and shared-memory files are created with the process umask.
        for suffix in ("-wal", "-shm"):
            try:
                os.chmod(str(path) + suffix, 0o600)
            except OSError:
                pass
        yield conn
    finally:
        conn.close()


def _as_int(value, field: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ActionRegistryError(f"{field} must be an integer.") from None
    if number < 0:
        raise ActionRegistryError(f"{field} must not be negative.")
    return number


def _as_text(value, field: str, limit: int) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        try:
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError):
            raise ActionRegistryError(f"{field} is not JSON-serializable.") from None
    elif isinstance(value, bool):
        raise ActionRegistryError(f"{field} must be text.")
    elif isinstance(value, (int, float)):
        text = str(value)
    elif isinstance(value, str):
        text = value
    else:
        raise ActionRegistryError(f"{field} must be text.")
    if len(text) > limit:
        raise ActionRegistryError(f"{field} is too long.")
    return text


def _row(row: Optional[sqlite3.Row]) -> Optional[dict]:
    return dict(row) if row is not None else None


def create_action(chat_id, message_id: int = 0, verb: str = "", target: Any = "",
                  payload: Any = "", label: str = "", card_text: str = "",
                  ttl: int = DEFAULT_TTL_SECONDS, task_id: Any = "") -> str:
    """Store one button action and return its 24-character token."""
    if not isinstance(verb, str) or not _VERB_RE.fullmatch(verb):
        raise ActionRegistryError("verb is malformed.")
    chat_id = _as_int(chat_id, "chat_id")
    message_id = _as_int(message_id, "message_id")
    target = _as_text(target, "target", MAX_TARGET_CHARS)
    payload = _as_text(payload, "payload", MAX_PAYLOAD_CHARS)
    label = _as_text(label, "label", MAX_LABEL_CHARS)
    card_text = _as_text(card_text, "card_text", MAX_CARD_TEXT_CHARS)
    task_id = _as_text(task_id, "task_id", MAX_TARGET_CHARS)
    try:
        ttl = int(ttl)
    except (TypeError, ValueError):
        raise ActionRegistryError("ttl must be an integer.") from None

    now = int(time.time())
    expires_at = now + max(ttl, 0)

    with _connect() as conn:
        for _ in range(3):
            token = secrets.token_urlsafe(18)
            try:
                conn.execute(
                    "INSERT INTO actions (token, chat_id, message_id, task_id, verb,"
                    " target, payload, label, card_text, state, created_at, expires_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?)",
                    (token, chat_id, message_id, task_id, verb, target, payload,
                     label, card_text, now, expires_at),
                )
                return token
            except sqlite3.IntegrityError:
                continue
        raise ActionRegistryError("Could not allocate an action token.")


def attach_message(token: str, message_id) -> bool:
    """Point a token at the message it ended up on after ``sendMessage``."""
    message_id = _as_int(message_id, "message_id")
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE actions SET message_id=? WHERE token=?", (message_id, token)
        )
        return cur.rowcount > 0


def get_action(token: str) -> Optional[dict]:
    if not isinstance(token, str) or not _TOKEN_RE.fullmatch(token):
        return None
    with _connect() as conn:
        return _row(conn.execute("SELECT * FROM actions WHERE token=?", (token,)).fetchone())


def begin_action(token: str) -> Optional[dict]:
    """Atomically claim an open, unexpired action for execution.

    Returns the row now in ``running``, or ``None`` when the token is unknown,
    already used, or expired. An expired open row is marked ``stale`` on the
    way out, so the caller can tell "too late" from "never existed" by holding
    the row it read before the call.
    """
    if not isinstance(token, str) or not _TOKEN_RE.fullmatch(token):
        return None
    now = int(time.time())
    with _connect() as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM actions WHERE token=?", (token,)).fetchone()
            if row is None or row["state"] != "open":
                conn.execute("ROLLBACK")
                return None
            if row["expires_at"] <= now:
                conn.execute(
                    "UPDATE actions SET state='stale', result='expired'"
                    " WHERE token=? AND state='open'",
                    (token,),
                )
                conn.execute("COMMIT")
                return None
            cur = conn.execute(
                "UPDATE actions SET state='running', result=''"
                " WHERE token=? AND state='open'",
                (token,),
            )
            if cur.rowcount != 1:
                conn.execute("ROLLBACK")
                return None
            claimed = conn.execute(
                "SELECT * FROM actions WHERE token=?", (token,)
            ).fetchone()
            conn.execute("COMMIT")
            return _row(claimed)
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


def finish_action(token: str, state: str, result: str = "") -> bool:
    """Record the outcome of a claimed action; only ``done``/``failed``."""
    if state not in ("done", "failed"):
        raise ActionRegistryError("state must be done or failed.")
    result = _as_text(result, "result", 1000)
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE actions SET state=?, result=? WHERE token=? AND state='running'",
            (state, result, token),
        )
        return cur.rowcount > 0


def reset_action(token: str) -> bool:
    """Reopen a failed action so its Retry button works on the same token."""
    if not isinstance(token, str) or not _TOKEN_RE.fullmatch(token):
        return False
    now = int(time.time())
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE actions SET state='open', result=''"
            " WHERE token=? AND state='failed' AND expires_at > ?",
            (token, now),
        )
        return cur.rowcount > 0
