"""The action registry is the exactly-once boundary behind card buttons."""

import sqlite3
import stat
import threading

import pytest

from common import action_registry as registry


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setenv(registry.DB_ENV, str(tmp_path / "actions.db"))


def test_creates_a_24_character_url_safe_token():
    token = registry.create_action(
        chat_id=123, message_id=7, verb="task_done", target="42",
        label="Done", card_text="Task #42", task_id="9",
    )
    assert len(token) == 24
    assert registry._TOKEN_RE.fullmatch(token)
    row = registry.get_action(token)
    assert row["chat_id"] == 123
    assert row["message_id"] == 7
    assert row["verb"] == "task_done"
    assert row["target"] == "42"
    assert row["label"] == "Done"
    assert row["card_text"] == "Task #42"
    assert row["state"] == "open"


def test_begin_is_atomic_and_single_use():
    token = registry.create_action(chat_id=1, verb="noop")
    claimed = registry.begin_action(token)
    assert claimed["state"] == "running"
    assert registry.begin_action(token) is None
    assert registry.get_action(token)["state"] == "running"


def test_concurrent_begin_has_exactly_one_winner():
    token = registry.create_action(chat_id=1, verb="noop")
    barrier = threading.Barrier(8)
    results = []
    lock = threading.Lock()

    def tap():
        barrier.wait()
        won = registry.begin_action(token)
        with lock:
            results.append(won)

    threads = [threading.Thread(target=tap) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert len([row for row in results if row is not None]) == 1


def test_expired_action_is_marked_stale_and_refused():
    token = registry.create_action(chat_id=1, verb="noop", ttl=0)
    assert registry.begin_action(token) is None
    row = registry.get_action(token)
    assert row["state"] == "stale"
    assert row["result"] == "expired"
    # A stale token stays refused even if the clock moves on.
    assert registry.begin_action(token) is None


def test_finish_records_result_and_reset_reopens_only_failures():
    token = registry.create_action(chat_id=1, verb="noop")
    assert registry.finish_action(token, "done", "too early") is False

    registry.begin_action(token)
    assert registry.finish_action(token, "failed", "tool down") is True
    assert registry.get_action(token)["result"] == "tool down"

    assert registry.reset_action(token) is True
    assert registry.get_action(token)["state"] == "open"
    assert registry.begin_action(token)["state"] == "running"

    assert registry.finish_action(token, "done", "closed") is True
    assert registry.get_action(token)["state"] == "done"
    assert registry.reset_action(token) is False


def test_reset_refuses_an_expired_failure(monkeypatch):
    token = registry.create_action(chat_id=1, verb="noop", ttl=0)
    assert registry.begin_action(token) is None
    assert registry.reset_action(token) is False


def test_attach_message_points_the_token_at_the_sent_card():
    token = registry.create_action(chat_id=1, verb="noop")
    assert registry.attach_message(token, 555) is True
    assert registry.get_action(token)["message_id"] == 555
    assert registry.attach_message(token, 556) is True


def test_state_directory_and_database_are_private():
    registry.create_action(chat_id=1, verb="noop")
    db = registry.db_path()
    assert stat.S_IMODE(db.stat().st_mode) == 0o600
    assert stat.S_IMODE(db.parent.stat().st_mode) == 0o700
    assert (db.parent.stat().st_mode & stat.S_IRWXG) == 0
    assert (db.parent.stat().st_mode & stat.S_IRWXO) == 0

    with sqlite3.connect(str(db)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        columns = {row[1] for row in conn.execute("PRAGMA table_info(actions)")}
    assert columns == {
        "token", "chat_id", "message_id", "task_id", "verb", "target", "payload",
        "label", "card_text", "state", "created_at", "expires_at", "result",
    }


def test_unknown_tokens_and_malformed_verbs_are_refused():
    assert registry.get_action("A" * 24) is None
    assert registry.begin_action("too-short") is None
    assert registry.finish_action("A" * 24, "done") is False
    with pytest.raises(registry.ActionRegistryError):
        registry.create_action(chat_id=1, verb="Task Done")
    with pytest.raises(registry.ActionRegistryError):
        registry.create_action(chat_id=1, verb="task_done", target="x" * 1000)


def test_payload_accepts_json_objects():
    token = registry.create_action(
        chat_id=1, verb="mail_task", payload={"title": "Reply", "from": "a@b"}
    )
    assert registry.get_action(token)["payload"] == '{"title":"Reply","from":"a@b"}'
