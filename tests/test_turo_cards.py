"""Deterministic tests for the Turo draft-card tool.

Every external seam is injected: the MCP tools, the approval CLI, the Telegram
sender and the clock. No test talks to the network, spawns the approval service
or approves a real draft.
"""

import json
import os
from datetime import datetime, timedelta, timezone

from agent.tools.cards.turo_cards import TuroCards

NOW = datetime(2026, 12, 1, 19, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self, moment=NOW):
        self.moment = moment

    def __call__(self):
        return self.moment

    def advance(self, **kwargs):
        self.moment += timedelta(**kwargs)


class FakeMCP:
    def __init__(self, fail=(), drafts=None, messages=None):
        self.fail = set(fail)
        self.drafts = drafts if drafts is not None else {"ok": True, "enqueued": 1}
        self.messages = messages if messages is not None else {"ok": True, "count": 2}
        self.calls = []

    def __call__(self, name, args):
        self.calls.append((name, dict(args)))
        if name in self.fail:
            return False, None, f"{name} unavailable"
        if name == "turo_reply_draft":
            return True, dict(self.drafts), ""
        if name == "turo_guest_messages":
            return True, dict(self.messages), ""
        raise AssertionError(f"unexpected MCP tool {name}")


class FakeCLI:
    def __init__(self, rows=(), previews=None, fail=()):
        self.rows = list(rows)
        self.previews = dict(previews or {})
        self.fail = set(fail)
        self.calls = []

    def __call__(self, argv):
        self.calls.append(list(argv))
        if argv[0] == "list":
            return True, {"ok": True, "approvals": list(self.rows), "count": len(self.rows)}, ""
        if argv[0] == "preview":
            approval_id = int(argv[1])
            if approval_id in self.fail:
                return False, None, "preview failed"
            return True, {"ok": True, "approval": dict(self.previews[approval_id])}, ""
        raise AssertionError(f"unexpected CLI command {argv}")

    def preview_ids(self):
        return [int(call[1]) for call in self.calls if call[0] == "preview"]


class FakeSender:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def __call__(self, chat_id=None, text="", rows=None, task_id=""):
        self.calls.append({"chat_id": chat_id, "text": text,
                           "rows": rows, "task_id": task_id})
        if self.fail:
            return {"ok": False, "error": "telegram refused"}
        return {"ok": True, "message_id": len(self.calls)}


def pending_row(approval_id):
    return {"id": approval_id, "kind": "turo_message", "status": "pending",
            "created_at": "2026-12-01T18:00:00Z"}


def approval(approval_id, **overrides):
    data = {
        "id": approval_id,
        "kind": "turo_message",
        "status": "pending",
        "guest": "Brittany",
        "vehicle": "Toyota RAV4",
        "body": "Yes, the car seats five and the tank is full.",
        "reservation_id": 4242,
        "trip_status": "in_progress",
        "thread_ref": "thread-abc",
        "recipient_ref": "guest-ref",
    }
    data.update(overrides)
    return data


def make_tool(tmp_path, cli, mcp=None, sender=None, clock=None):
    tool = TuroCards(
        call_tool=mcp or FakeMCP(),
        run_cli=cli,
        send=sender or FakeSender(),
        now=clock or Clock(),
    )
    tool.cwd = str(tmp_path)
    return tool


# --------------------------------------------------------------- silence


def test_no_pending_drafts_is_silent(tmp_path):
    cli = FakeCLI([
        {"id": 9, "kind": "email_reply", "status": "pending"},
        {"id": 10, "kind": "turo_message", "status": "approved"},
    ])
    mcp = FakeMCP()
    sender = FakeSender()
    tool = make_tool(tmp_path, cli, mcp=mcp, sender=sender)

    result = tool.execute({})

    assert result.status == "success"
    assert result.result == ""
    assert sender.calls == []
    assert cli.preview_ids() == []
    assert [name for name, _ in mcp.calls] == [
        "turo_reply_draft", "turo_guest_messages"
    ]
    assert mcp.calls[0][1] == {"limit": 5}
    assert mcp.calls[1][1] == {"limit": 10}
    assert not (tmp_path / "system" / "turo_cards.json").exists()

    log_path = tmp_path / "logs" / "daily" / "2026-12-01.log"
    entry = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert entry["task"] == "turo_cards"
    assert entry["cards"] == 0
    assert entry["pending"] == 0


# ------------------------------------------------------------------ cards


def test_one_pending_draft_becomes_a_send_discard_card(tmp_path):
    cli = FakeCLI([pending_row(7)], {7: approval(7)})
    sender = FakeSender()
    tool = make_tool(tmp_path, cli, sender=sender)

    result = tool.execute({})

    assert result.status == "success"
    assert result.result == ""
    assert len(sender.calls) == 1
    call = sender.calls[0]
    assert call["text"] == (
        "Turo draft — Brittany · Toyota RAV4\n"
        '"Yes, the car seats five and the tank is full."\n'
        "Reservation 4242 · in_progress"
    )
    assert call["rows"] == [[
        {"text": "Send", "verb": "approval_approve", "target": "7"},
        {"text": "Discard", "verb": "approval_reject", "target": "7",
         "payload": {"reason": "discarded from Telegram"}},
    ]]
    # The id travels as the registry target; the card text carries no id.
    assert "7" not in call["text"]
    for button in call["rows"][0]:
        assert "callback_data" not in button
        assert "target" in button
    state = json.loads((tmp_path / "system" / "turo_cards.json").read_text())
    assert list(state) == ["7"]
    assert os.stat(tmp_path / "system" / "turo_cards.json").st_mode & 0o777 == 0o600


def test_two_pending_drafts_send_two_cards_in_list_order(tmp_path):
    cli = FakeCLI([pending_row(8), pending_row(7)], {8: approval(8), 7: approval(7)})
    sender = FakeSender()
    tool = make_tool(tmp_path, cli, sender=sender)

    tool.execute({})

    assert [call["rows"][0][0]["target"] for call in sender.calls] == ["8", "7"]
    assert cli.preview_ids() == [8, 7]


def test_max_cards_limits_the_run(tmp_path):
    rows = [pending_row(9), pending_row(8), pending_row(7)]
    previews = {i: approval(i) for i in (7, 8, 9)}
    cli = FakeCLI(rows, previews)
    sender = FakeSender()
    tool = make_tool(tmp_path, cli, sender=sender)

    tool.execute({"max_cards": 1})

    assert len(sender.calls) == 1
    assert sender.calls[0]["rows"][0][0]["target"] == "9"
    assert cli.preview_ids() == [9]


def test_card_without_reservation_or_labels_uses_defaults(tmp_path):
    cli = FakeCLI([pending_row(7)], {7: approval(
        7, guest=None, vehicle="", reservation_id=None, trip_status="",
        body="  Thanks\nfor asking.  ",
    )})
    sender = FakeSender()
    tool = make_tool(tmp_path, cli, sender=sender)

    tool.execute({})

    text = sender.calls[0]["text"]
    assert text == 'Turo draft — guest message\n"Thanks for asking."'
    assert "Reservation" not in text


def test_body_is_clipped_to_280_characters(tmp_path):
    cli = FakeCLI([pending_row(7)], {7: approval(7, body="x" * 400)})
    sender = FakeSender()
    tool = make_tool(tmp_path, cli, sender=sender)

    tool.execute({})

    assert '"' + "x" * 280 + '"' in sender.calls[0]["text"]
    assert "x" * 281 not in sender.calls[0]["text"]


def test_guest_thread_url_adds_an_open_button(tmp_path):
    url = "https://turo.com/messages/thread-abc"
    cli = FakeCLI([pending_row(7)], {7: approval(7, thread_url=url)})
    sender = FakeSender()
    tool = make_tool(tmp_path, cli, sender=sender)

    tool.execute({})

    row = sender.calls[0]["rows"][0]
    assert row[-1] == {"text": "Open thread", "url": url}
    assert {"text": "Send", "verb": "approval_approve", "target": "7"} in row
    assert {"text": "Discard", "verb": "approval_reject", "target": "7",
            "payload": {"reason": "discarded from Telegram"}} in row


def test_no_url_button_without_a_thread_url(tmp_path):
    cli = FakeCLI([pending_row(7)], {7: approval(7)})
    sender = FakeSender()
    tool = make_tool(tmp_path, cli, sender=sender)

    tool.execute({})

    assert all("url" not in button for button in sender.calls[0]["rows"][0])


# --------------------------------------------------------------- failures


def test_preview_failure_skips_one_without_aborting(tmp_path):
    cli = FakeCLI([pending_row(8), pending_row(7)],
                  {8: approval(8), 7: approval(7)}, fail={8})
    sender = FakeSender()
    tool = make_tool(tmp_path, cli, sender=sender)

    result = tool.execute({})

    assert result.status == "success"
    assert [call["rows"][0][0]["target"] for call in sender.calls] == ["7"]
    state = json.loads((tmp_path / "system" / "turo_cards.json").read_text())
    assert list(state) == ["7"]


def test_a_skipped_preview_is_retried_on_the_next_run(tmp_path):
    cli = FakeCLI([pending_row(8), pending_row(7)],
                  {8: approval(8), 7: approval(7)}, fail={8})
    sender = FakeSender()
    clock = Clock()
    tool = make_tool(tmp_path, cli, sender=sender, clock=clock)

    tool.execute({})
    cli.fail.clear()
    clock.advance(hours=1)
    tool.execute({})

    assert [call["rows"][0][0]["target"] for call in sender.calls] == ["7", "8"]


def test_draft_tool_failure_returns_visible_text(tmp_path):
    cli = FakeCLI([pending_row(7)], {7: approval(7)})
    mcp = FakeMCP(fail={"turo_reply_draft"})
    sender = FakeSender()
    tool = make_tool(tmp_path, cli, mcp=mcp, sender=sender)

    result = tool.execute({})

    assert result.status == "error"
    assert "Turo drafting failed" in result.result
    assert sender.calls == []
    assert cli.calls == []


def test_send_failure_is_not_marked_as_carded(tmp_path):
    cli = FakeCLI([pending_row(7)], {7: approval(7)})
    sender = FakeSender(fail=True)
    tool = make_tool(tmp_path, cli, sender=sender)

    result = tool.execute({})

    assert result.status == "success"
    assert not (tmp_path / "system" / "turo_cards.json").exists()


# ----------------------------------------------------------------- dedupe


def test_second_run_skips_ids_carded_within_24h(tmp_path):
    cli = FakeCLI([pending_row(7)], {7: approval(7)})
    sender = FakeSender()
    clock = Clock()
    tool = make_tool(tmp_path, cli, sender=sender, clock=clock)

    tool.execute({})
    result = tool.execute({})

    assert result.status == "success"
    assert result.result == ""
    assert len(sender.calls) == 1
    assert cli.preview_ids() == [7]
    log_path = tmp_path / "logs" / "daily" / "2026-12-01.log"
    last = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert last["skipped_recent"] == 1
    assert last["cards"] == 0


def test_a_new_approval_is_carded_immediately_even_alongside_old_ones(tmp_path):
    cli = FakeCLI([pending_row(7)], {7: approval(7)})
    sender = FakeSender()
    clock = Clock()
    tool = make_tool(tmp_path, cli, sender=sender, clock=clock)

    tool.execute({})
    cli.rows = [pending_row(8), pending_row(7)]
    cli.previews[8] = approval(8)
    clock.advance(minutes=30)
    tool.execute({})

    assert [call["rows"][0][0]["target"] for call in sender.calls] == ["7", "8"]
    state = json.loads((tmp_path / "system" / "turo_cards.json").read_text())
    assert set(state) == {"7", "8"}


def test_card_is_sent_again_after_24_hours(tmp_path):
    cli = FakeCLI([pending_row(7)], {7: approval(7)})
    sender = FakeSender()
    clock = Clock()
    tool = make_tool(tmp_path, cli, sender=sender, clock=clock)

    tool.execute({})
    clock.advance(hours=24, seconds=1)
    tool.execute({})

    assert [call["rows"][0][0]["target"] for call in sender.calls] == ["7", "7"]
    state = json.loads((tmp_path / "system" / "turo_cards.json").read_text())
    assert datetime.fromisoformat(state["7"]) == clock.moment
