"""Digest cards: real export headers, hidden filtering, and the card verbs."""

import csv
import json
import os
import stat
from unittest.mock import patch

import pytest

from agent.tools.base_tool import ToolResult
from agent.tools.cards import actions as card_actions
from agent.tools.cards import digest_cards as mod
from agent.tools.cards.digest_cards import DigestCards


REALESTATE_HEADERS = [
    "Updated", "Rank", "Address", "City", "State", "Price", "Beds", "Baths",
    "Sqft", "Cap Rate %", "Cash-on-Cash %", "Score", "Days on MLS",
    "Listing URL",
]
VISOR_HEADERS = [
    "Updated", "Year", "Make", "Model", "Trim", "Price", "Miles",
    "Days Listed", "Value Score", "Dealer", "City", "State", "Fuel",
    "Exterior", "VIN", "Listing URL",
]
LITHIA_HEADERS = [
    "Last Seen", "Item", "Vehicle", "Price", "Miles", "Days Listed", "Score",
    "Dealer/Location", "State", "Listing URL",
]
RAV4_HEADERS = ["Updated", "Model", "Trim", "Count"]


class FakeSender:
    def __init__(self):
        self.calls = []
        self.response = {"ok": True, "message_id": 1}

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class FakeTool:
    def __init__(self, payload=None, fail_with=""):
        self.payload = payload or {"ok": True, "task_id": 7}
        self.fail_with = fail_with
        self.calls = []

    def execute_tool(self, args):
        self.calls.append(args)
        if self.fail_with:
            return ToolResult.fail(self.fail_with)
        return ToolResult.success(json.dumps(self.payload))


class FakeManager:
    def __init__(self, tool):
        self.tool = tool
        self.requested = []

    def create_tool(self, name):
        self.requested.append(name)
        return self.tool


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    for name in ("exports", "scripts", "system", "logs"):
        (tmp_path / name).mkdir()
    (tmp_path / "scripts" / "daily_workflow.py").write_text("")
    monkeypatch.setattr(mod, "_workspace", lambda: tmp_path)
    return tmp_path


@pytest.fixture
def sender(monkeypatch):
    fake = FakeSender()
    monkeypatch.setattr(mod, "send_card", fake)
    return fake


def write_export(workspace, filename, headers, rows):
    path = workspace / "exports" / filename
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
    return path


def realestate_row(url="https://example.com/home/1", price="45000", days="7",
                   address="51 Mead St, Rochester, NY 14621"):
    return [
        "2026-12-01 09:03", 1, address, "Rochester", "NY", price,
        2.0, 2.0, 1782, 58.69, 848.07, 532.32, days, url,
    ]


def visor_row(url="https://example.com/trax", price="18925", miles="16923",
              days="35"):
    return [
        "2026-12-01 09:04", 2024, "Chevrolet", "Trax", "LS", price, miles,
        days, 5.57, "Tasca Chrysler Dodge Jeep Ram White Plains", "Elmsford",
        "NY", "Gas only", "Harvest Bronze Metallic", "KL77LFE28RC014353", url,
    ]


def daily_log(workspace):
    path = workspace / "logs" / "daily"
    files = list(path.glob("*.log"))
    assert len(files) == 1
    return [json.loads(line) for line in files[0].read_text().splitlines()]


def row(verb, target="", payload=""):
    return {
        "token": "A" * 24, "verb": verb, "target": target, "payload": payload,
        "label": "Button", "card_text": "Card", "task_id": "", "chat_id": 1,
        "message_id": 2, "state": "running",
    }


# ---------------------------------------------------------------- CSV cards


def test_realestate_export_becomes_one_actionable_card(workspace, sender):
    write_export(workspace, "real-estate.csv", REALESTATE_HEADERS,
                 [realestate_row()])

    result = DigestCards().execute({"source": "realestate", "run_workflow": False})

    assert result.status == "success"
    assert result.result == ""
    assert len(sender.calls) == 1
    card = sender.calls[0]
    assert card["text"] == (
        "Real estate — 51 Mead St, Rochester, NY 14621\n"
        "$45,000 · Rochester, NY · listed 7d"
    )
    assert card["rows"] == [[
        {"text": "Open listing", "url": "https://example.com/home/1"},
        {
            "text": "Save", "verb": "save_listing",
            "target": "https://example.com/home/1",
            "payload": {
                "title": "51 Mead St, Rochester, NY 14621",
                "price": "$45,000",
                "url": "https://example.com/home/1",
                "source": "realestate",
            },
        },
        {
            "text": "Hide", "verb": "hide_listing",
            "target": "https://example.com/home/1",
            "payload": {"key": "https://example.com/home/1",
                        "source": "realestate"},
        },
    ]]
    assert card["task_id"] == "digest_cards"


def test_visor_export_parses_year_make_model_miles_and_dealer(workspace, sender):
    write_export(workspace, "visor-deals.csv", VISOR_HEADERS, [visor_row()])

    DigestCards().execute({"source": "visor", "run_workflow": False})

    card = sender.calls[0]
    assert card["text"] == (
        "Visor deals — 2024 Chevrolet Trax LS\n"
        "$18,925 · 16,923 mi · Tasca Chrysler Dodge Jeep Ram White Plains · listed 35d"
    )


def test_lithia_export_keeps_its_dollar_and_comma_formatting(workspace, sender):
    write_export(workspace, "lithia-bargain.csv", LITHIA_HEADERS, [[
        "2026-12-01 09:04", "#1", "2023 Mitsubishi Mirage G4", "$7,975",
        "76,459", 99, 5.5, "DCH Toyota of Oxnard, Oxnard CA", "Oxnard CA",
        "https://example.com/mirage",
    ]])

    DigestCards().execute({"source": "lithia_bargain", "run_workflow": False})

    card = sender.calls[0]
    assert card["text"] == (
        "Lithia bargain — 2023 Mitsubishi Mirage G4\n"
        "$7,975 · 76,459 mi · DCH Toyota of Oxnard, Oxnard CA · listed 99d"
    )


def test_limit_caps_cards_but_not_the_logged_total(workspace, sender):
    write_export(workspace, "real-estate.csv", REALESTATE_HEADERS, [
        realestate_row(url=f"https://example.com/home/{i}", address=f"{i} Main St")
        for i in range(1, 6)
    ])

    DigestCards().execute({"source": "realestate", "limit": 2,
                           "run_workflow": False})

    assert len(sender.calls) == 2
    records = daily_log(workspace)
    assert len(records) == 1
    assert records[0]["task"] == "digest_cards"
    assert records[0]["source"] == "realestate"
    assert records[0]["shown"] == 2
    assert records[0]["total"] == 5
    assert records[0]["hidden"] == 0
    assert records[0]["ts"]


def test_default_limit_is_three_cards(workspace, sender):
    write_export(workspace, "real-estate.csv", REALESTATE_HEADERS, [
        realestate_row(url=f"https://example.com/home/{i}", address=f"{i} Main St")
        for i in range(1, 5)
    ])

    DigestCards().execute({"source": "realestate", "run_workflow": False})

    assert len(sender.calls) == 3
    assert daily_log(workspace)[0]["total"] == 4


def test_hidden_keys_are_skipped_and_counted(workspace, sender):
    (workspace / "system" / "digest_hidden.json").write_text(json.dumps({
        "version": 1, "keys": ["https://example.com/home/1"],
    }))
    write_export(workspace, "real-estate.csv", REALESTATE_HEADERS, [
        realestate_row(url="https://example.com/home/1", address="1 Main St"),
        realestate_row(url="https://example.com/home/2", address="2 Main St"),
    ])

    DigestCards().execute({"source": "realestate", "run_workflow": False})

    assert len(sender.calls) == 1
    assert "2 Main St" in sender.calls[0]["text"]
    assert daily_log(workspace)[0]["hidden"] == 1
    assert daily_log(workspace)[0]["total"] == 2


def test_hide_verb_key_is_skipped_by_the_next_digest(workspace, sender):
    write_export(workspace, "real-estate.csv", REALESTATE_HEADERS, [
        realestate_row(url="https://example.com/home/1", address="1 Main St"),
        realestate_row(url="https://example.com/home/2", address="2 Main St"),
    ])
    payload = json.dumps({"key": "https://example.com/home/1",
                          "source": "realestate"})
    with patch.object(card_actions, "_workspace", return_value=workspace):
        ok, outcome, _ = card_actions.run_action(
            row("hide_listing", "", payload)
        )
    assert (ok, outcome) == (True, "Hidden")

    DigestCards().execute({"source": "realestate", "run_workflow": False})

    assert len(sender.calls) == 1
    assert "2 Main St" in sender.calls[0]["text"]


def test_rows_without_a_usable_url_are_skipped(workspace, sender):
    write_export(workspace, "real-estate.csv", REALESTATE_HEADERS, [
        realestate_row(url="", address="No Link"),
        realestate_row(url="/relative", address="Relative Link"),
        realestate_row(url="https://example.com/home/3", address="3 Main St"),
    ])

    DigestCards().execute({"source": "realestate", "run_workflow": False})

    assert len(sender.calls) == 1
    assert "3 Main St" in sender.calls[0]["text"]
    assert daily_log(workspace)[0]["total"] == 1


def test_empty_export_sends_nothing(workspace, sender):
    write_export(workspace, "real-estate.csv", REALESTATE_HEADERS, [])

    result = DigestCards().execute({"source": "realestate",
                                    "run_workflow": False})

    assert result.status == "success"
    assert result.result == ""
    assert sender.calls == []
    assert daily_log(workspace)[0]["shown"] == 0


def test_rav4_count_rows_have_no_listing_url_and_send_nothing(workspace, sender):
    write_export(workspace, "lithia-rav4.csv", RAV4_HEADERS, [
        ["2026-11-30 09:05", "2027 Toyota RAV4", "LE", 9],
    ])

    result = DigestCards().execute({"source": "lithia_rav4",
                                    "run_workflow": False})

    assert result.status == "success"
    assert sender.calls == []


# ---------------------------------------------------------------- failures


def test_workflow_failure_returns_visible_text(workspace, sender):
    completed = type("Done", (), {
        "returncode": 1, "stdout": "ERROR: login expired\n", "stderr": "",
    })()
    with patch.object(mod.subprocess, "run", return_value=completed) as run:
        result = DigestCards().execute({"source": "realestate"})

    assert result.status == "error"
    assert result.result == "Real estate workflow failed: ERROR: login expired"
    assert sender.calls == []
    command = run.call_args.args[0]
    assert command[0] == "/opt/homebrew/bin/python3"
    assert command[1].endswith("scripts/daily_workflow.py")
    assert command[2] == "realestate_search"
    assert run.call_args.kwargs["cwd"] == str(workspace)
    assert run.call_args.kwargs["timeout"] == 600


def test_workflow_timeout_is_a_visible_failure(workspace, sender):
    with patch.object(mod.subprocess, "run",
                      side_effect=mod.subprocess.TimeoutExpired("cmd", 600)):
        result = DigestCards().execute({"source": "visor"})

    assert result.status == "error"
    assert "timed out" in result.result
    assert sender.calls == []


def test_missing_export_is_a_visible_failure(workspace, sender):
    result = DigestCards().execute({"source": "visor", "run_workflow": False})

    assert result.status == "error"
    assert result.result == "Visor deals export is unavailable."
    assert sender.calls == []


def test_send_failure_is_reported(workspace, sender):
    write_export(workspace, "real-estate.csv", REALESTATE_HEADERS,
                 [realestate_row()])
    sender.response = {"ok": False, "error": "chat not found"}

    result = DigestCards().execute({"source": "realestate",
                                    "run_workflow": False})

    assert result.status == "error"
    assert "Real estate card not sent" in result.result
    assert "chat not found" in result.result


# ---------------------------------------------------------------- card verbs


def test_save_listing_adds_one_deduped_follow_up_task(tmp_path):
    tool = FakeTool({"ok": True, "task_id": 12})
    manager = FakeManager(tool)
    payload = json.dumps({
        "title": "2024 Chevrolet Trax LS", "price": "$18,925",
        "url": "https://example.com/trax", "source": "visor",
    })
    with patch.object(card_actions, "_workspace", return_value=tmp_path), \
         patch("agent.tools.tool_manager.ToolManager", return_value=manager):
        ok, outcome, _ = card_actions.run_action(
            row("save_listing", "https://example.com/trax", payload)
        )

    assert ok is True
    assert outcome == "Saved as task #12"
    call = tool.calls[0]
    assert call["title"] == "Follow up: 2024 Chevrolet Trax LS"
    assert call["dedupe"] is True
    assert "visor" in call["description"]
    assert "$18,925" in call["description"]
    assert "https://example.com/trax" in call["description"]


def test_hide_listing_merges_keys_and_is_idempotent(tmp_path):
    path = tmp_path / "system" / "digest_hidden.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"version": 1, "keys": ["https://example.com/old"]}))

    payload = json.dumps({"key": "https://example.com/new", "source": "visor"})
    with patch.object(card_actions, "_workspace", return_value=tmp_path):
        first = card_actions.run_action(row("hide_listing", "", payload))
        second = card_actions.run_action(row("hide_listing", "", payload))

    assert first[0] is True and first[1] == "Hidden"
    assert second[0] is True and second[1] == "Hidden"
    stored = json.loads(path.read_text())
    assert stored["keys"] == [
        "https://example.com/old", "https://example.com/new",
    ]
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_hide_listing_reads_an_old_hidden_map_shape(tmp_path):
    path = tmp_path / "system" / "digest_hidden.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"hidden": {"https://example.com/old": "visor"}}))

    with patch.object(card_actions, "_workspace", return_value=tmp_path):
        ok, outcome, _ = card_actions.run_action(row(
            "hide_listing", "https://example.com/new", ""
        ))

    assert (ok, outcome) == (True, "Hidden")
    stored = json.loads(path.read_text())
    assert set(stored["keys"]) == {
        "https://example.com/old", "https://example.com/new",
    }
