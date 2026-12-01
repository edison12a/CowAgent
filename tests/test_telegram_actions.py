"""Keyboard construction and the raw Bot API card sender."""

import io
import json
import urllib.error

import pytest

from agent.tools.cards.send_action_card import SendActionCard
from channel.telegram import telegram_actions as actions
from common import action_registry as registry

OWNER = {"telegram_token": "123:SECRET-TOKEN", "telegram_allowed_user_ids": [777]}


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv(registry.DB_ENV, str(tmp_path / "actions.db"))
    monkeypatch.setattr(actions, "conf", lambda: dict(OWNER))


class FakeTelegram:
    def __init__(self, response=None):
        self.response = response or {"ok": True, "result": {"message_id": 900}}
        self.calls = []

    def __call__(self, url, body, timeout=20.0):
        self.calls.append((url, json.loads(body.decode("utf-8"))))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def test_callback_data_is_short_and_token_is_registered():
    rows = [[{"text": "Done", "verb": "task_done", "target": "42"}]]
    keyboard = actions.build_inline_keyboard(rows, chat_id=777, card_text="Task #42")

    data = keyboard[0][0]["callback_data"]
    assert data.startswith("v1:")
    assert len(data.encode("utf-8")) <= 64
    token = data[3:]
    row = registry.get_action(token)
    assert row["verb"] == "task_done"
    assert row["target"] == "42"
    assert row["card_text"] == "Task #42"
    assert row["chat_id"] == 777
    assert row["message_id"] == 0


def test_keyboard_rows_keep_url_buttons_and_shape():
    rows = [
        [{"text": "Open", "url": "https://example.com/x"}],
        [{"text": "Done", "verb": "task_done", "target": "1"},
         {"text": "Later", "verb": "task_snooze", "target": "1"}],
    ]
    keyboard = actions.build_inline_keyboard(rows, chat_id=777)
    assert len(keyboard) == 2
    assert keyboard[0] == [{"text": "Open", "url": "https://example.com/x"}]
    assert [button["text"] for button in keyboard[1]] == ["Done", "Later"]
    assert all("callback_data" in button for button in keyboard[1])


def test_keyboard_rejects_bad_shapes_loudly():
    with pytest.raises(ValueError):
        actions.build_inline_keyboard([[{"text": "x"}]], chat_id=777)
    with pytest.raises(ValueError):
        actions.build_inline_keyboard(
            [[{"text": "x", "verb": "noop"} for _ in range(9)]], chat_id=777
        )
    with pytest.raises(ValueError):
        actions.build_inline_keyboard(
            [[{"text": "x", "url": "ftp://example.com"}]], chat_id=777
        )


def test_send_card_posts_reply_markup_and_attaches_message_id():
    fake = FakeTelegram()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(actions, "_post", fake)
        result = actions.send_card(
            text="Task #42 is due",
            rows=[[{"text": "Done", "verb": "task_done", "target": "42"}]],
            task_id="9",
        )

    assert result == {"ok": True, "message_id": 900}
    url, payload = fake.calls[0]
    assert url.endswith("/sendMessage")
    assert payload["chat_id"] == 777
    assert payload["text"] == "Task #42 is due"
    token = payload["reply_markup"]["inline_keyboard"][0][0]["callback_data"][3:]
    row = registry.get_action(token)
    assert row["message_id"] == 900
    assert row["task_id"] == "9"


def test_send_card_failure_never_leaks_the_bot_token():
    error = urllib.error.HTTPError(
        f"{actions.API_ROOT}/bot{OWNER['telegram_token']}/sendMessage",
        400, "Bad Request", None,
        io.BytesIO(b'{"ok":false,"description":"Bad Request: chat not found"}'),
    )
    fake = FakeTelegram(response=error)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(actions, "_post", fake)
        result = actions.send_card(text="hello")

    assert result["ok"] is False
    assert "chat not found" in result["error"]
    assert "SECRET-TOKEN" not in json.dumps(result)


def test_send_card_without_configuration_refuses():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(actions, "conf", lambda: {})
        assert actions.send_card(text="hello")["ok"] is False


def test_edit_card_tolerates_message_not_modified():
    fake = FakeTelegram(
        response={"ok": False, "description": "Bad Request: message is not modified"}
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(actions, "_post", fake)
        result = actions.edit_card(chat_id=777, message_id=900, text="same")

    assert result["ok"] is True
    assert result["unchanged"] is True


def test_edit_card_strips_keyboard_by_omitting_reply_markup():
    fake = FakeTelegram()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(actions, "_post", fake)
        actions.edit_card(chat_id=777, message_id=900, text="done")

    _, payload = fake.calls[0]
    assert "reply_markup" not in payload
    assert payload["message_id"] == 900


def test_edit_card_attaches_new_button_tokens_to_the_message():
    fake = FakeTelegram()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(actions, "_post", fake)
        actions.edit_card(
            chat_id=777, message_id=900, text="page 2",
            rows=[[{"text": "Next", "verb": "noop"}]],
        )

    _, payload = fake.calls[0]
    token = payload["reply_markup"]["inline_keyboard"][0][0]["callback_data"][3:]
    assert registry.get_action(token)["message_id"] == 900


def test_remove_keyboard_and_answer_callback_payloads():
    fake = FakeTelegram(response={"ok": True, "result": True})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(actions, "_post", fake)
        assert actions.remove_keyboard(chat_id=777, message_id=900)["ok"] is True
        assert actions.answer_callback(callback_query_id="q1", text="x" * 500)["ok"] is True

    markup_call, answer_call = fake.calls
    assert markup_call[0].endswith("/editMessageReplyMarkup")
    assert "reply_markup" not in markup_call[1]
    assert answer_call[0].endswith("/answerCallbackQuery")
    assert len(answer_call[1]["text"]) == actions.MAX_ANSWER_TEXT


def test_send_action_card_tool_uses_the_http_layer():
    fake = FakeTelegram()
    tool = SendActionCard()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(actions, "_post", fake)
        result = tool.execute({
            "text": "Pick one",
            "buttons": [[{"text": "Noted", "verb": "noop"}]],
            "task_id": "3",
        })

    assert result.status == "success"
    assert result.result == "Card sent."
    assert result.ext_data == {"message_id": 900}
    _, payload = fake.calls[0]
    token = payload["reply_markup"]["inline_keyboard"][0][0]["callback_data"][3:]
    assert registry.get_action(token)["task_id"] == "3"


def test_send_action_card_reports_a_rejected_send():
    fake = FakeTelegram(response={"ok": False, "description": "Forbidden: bot was blocked"})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(actions, "_post", fake)
        result = SendActionCard().execute({"text": "hi"})
    assert result.status == "error"
    assert "bot was blocked" in result.result
