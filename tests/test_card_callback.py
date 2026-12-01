"""Card taps: answer first, burn once, edit the original message, strip keys."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from channel.telegram.telegram_channel import TelegramChannel as channel_factory
from common import action_registry as registry

TelegramChannel = channel_factory.__wrapped__


class FakeQuery:
    def __init__(self, data, chat_id=123, message_id=55):
        self.data = data
        self.message = SimpleNamespace(
            chat=SimpleNamespace(id=chat_id), message_id=message_id
        )
        self.answers = []
        self.edits = []

    async def answer(self, text=None):
        self.answers.append(text)

    async def edit_message_text(self, text=None, reply_markup=None):
        self.edits.append((text, reply_markup))


class CardCallbackTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._old_db = os.environ.get(registry.DB_ENV)
        os.environ[registry.DB_ENV] = os.path.join(self._tmp.name, "actions.db")
        self.addCleanup(self._restore_db)

        self.channel = object.__new__(TelegramChannel)
        self.channel.cfg = lambda key, default=None: (
            ["123"] if key == "telegram_allowed_user_ids" else default
        )

    def _restore_db(self):
        if self._old_db is None:
            os.environ.pop(registry.DB_ENV, None)
        else:
            os.environ[registry.DB_ENV] = self._old_db

    def action(self, **overrides):
        values = dict(
            chat_id=123,
            message_id=55,
            verb="task_done",
            target="42",
            label="Done",
            card_text="Task #42 — overdue",
        )
        values.update(overrides)
        return registry.create_action(**values)

    @staticmethod
    def update(query, user_id=123, chat_id=123, chat_type="private"):
        return SimpleNamespace(
            effective_user=SimpleNamespace(id=user_id),
            effective_chat=SimpleNamespace(id=chat_id, type=chat_type),
            callback_query=query,
        )

    async def test_success_edits_in_place_and_strips_the_keyboard(self):
        token = self.action()
        query = FakeQuery(f"v1:{token}")
        with patch(
            "agent.tools.cards.actions.run_action",
            return_value=(True, "Task #42 closed", {"task_id": 42}),
        ) as run:
            await self.channel._on_callback_query(self.update(query), None)

        self.assertEqual(query.answers, [None])
        self.assertEqual(
            query.edits,
            [("Task #42 — overdue\n\nSelected: Task #42 closed ✓", None)],
        )
        run.assert_called_once()
        row = registry.get_action(token)
        self.assertEqual(row["state"], "done")
        self.assertEqual(row["result"], "Task #42 closed")

    async def test_failure_keeps_the_card_and_offers_one_retry(self):
        token = self.action()
        query = FakeQuery(f"v1:{token}")
        with patch(
            "agent.tools.cards.actions.run_action",
            return_value=(False, "task_update is not available", None),
        ):
            await self.channel._on_callback_query(self.update(query), None)

        text, markup = query.edits[0]
        self.assertEqual(
            text, "Task #42 — overdue\n\n⚠️ task_update is not available"
        )
        self.assertIsNotNone(markup)
        buttons = markup.inline_keyboard[0]
        self.assertEqual([button.text for button in buttons], ["Retry"])
        self.assertEqual(buttons[0].callback_data, f"v1:{token}")
        # The token is reopened, not burned: the Retry button works.
        self.assertEqual(registry.get_action(token)["state"], "open")

    async def test_stale_token_says_already_handled_and_removes_the_keyboard(self):
        token = self.action(ttl=0)
        query = FakeQuery(f"v1:{token}")
        with patch(
            "agent.tools.cards.actions.run_action",
            side_effect=AssertionError("must not run"),
        ):
            await self.channel._on_callback_query(self.update(query), None)

        self.assertEqual(
            query.edits,
            [("Task #42 — overdue\n\nAlready handled.", None)],
        )
        self.assertEqual(registry.get_action(token)["state"], "stale")

    async def test_second_tap_on_a_finished_card_says_already_handled(self):
        token = self.action()
        registry.begin_action(token)
        registry.finish_action(token, "done", "Task #42 closed")
        query = FakeQuery(f"v1:{token}")
        with patch(
            "agent.tools.cards.actions.run_action",
            side_effect=AssertionError("must not run twice"),
        ):
            await self.channel._on_callback_query(self.update(query), None)

        # The card is edited to the explicit duplicate notice; the token stays burned.
        self.assertEqual(
            query.edits,
            [("Task #42 — overdue\n\nAlready handled.", None)],
        )

    async def test_tap_while_running_answers_working_without_editing(self):
        token = self.action()
        registry.begin_action(token)
        query = FakeQuery(f"v1:{token}")
        with patch(
            "agent.tools.cards.actions.run_action",
            side_effect=AssertionError("must not run twice"),
        ):
            await self.channel._on_callback_query(self.update(query), None)

        self.assertEqual(query.answers, [None, "Working…"])
        self.assertEqual(query.edits, [])

    async def test_unknown_token_says_already_handled(self):
        query = FakeQuery(f"v1:{'A' * 24}")
        await self.channel._on_callback_query(self.update(query), None)
        self.assertEqual(query.edits, [("Already handled.", None)])

    async def test_token_for_another_message_is_ignored(self):
        token = self.action(chat_id=999, message_id=55)
        query = FakeQuery(f"v1:{token}")
        with patch(
            "agent.tools.cards.actions.run_action",
            side_effect=AssertionError("must not run"),
        ):
            await self.channel._on_callback_query(self.update(query), None)
        self.assertEqual(query.edits, [])
        self.assertEqual(registry.get_action(token)["state"], "open")

    async def test_unauthorized_tap_and_group_tap_are_ignored(self):
        token = self.action()
        for update in (
            self.update(FakeQuery(f"v1:{token}"), user_id=999),
            self.update(FakeQuery(f"v1:{token}"), chat_type="group"),
        ):
            with patch(
                "agent.tools.cards.actions.run_action",
                side_effect=AssertionError("must not run"),
            ):
                await self.channel._on_callback_query(update, None)
            self.assertEqual(update.callback_query.edits, [])
        self.assertEqual(registry.get_action(token)["state"], "open")

    async def test_keyboard_from_the_sender_taps_through_to_the_card(self):
        from channel.telegram import telegram_actions

        with patch.object(
            telegram_actions, "conf",
            lambda: {"telegram_allowed_user_ids": [123]},
        ):
            keyboard = telegram_actions.build_inline_keyboard(
                [[{"text": "Noted", "verb": "noop"}]],
                chat_id=123, card_text="Card body",
            )
        data = keyboard[0][0]["callback_data"]
        token = data[3:]
        registry.attach_message(token, 55)

        query = FakeQuery(data)
        with patch(
            "agent.tools.cards.actions.run_action",
            return_value=(True, "Noted", None),
        ):
            await self.channel._on_callback_query(self.update(query), None)

        self.assertEqual(query.edits, [("Card body\n\nSelected: Noted ✓", None)])

    async def test_noop_tap_runs_the_real_dispatcher_end_to_end(self):
        from channel.telegram import telegram_actions

        with patch.object(
            telegram_actions, "conf",
            lambda: {"telegram_allowed_user_ids": [123]},
        ):
            keyboard = telegram_actions.build_inline_keyboard(
                [[{"text": "Noted", "verb": "noop"}]],
                chat_id=123, card_text="Card body",
            )
        data = keyboard[0][0]["callback_data"]
        registry.attach_message(data[3:], 55)

        query = FakeQuery(data)
        await self.channel._on_callback_query(self.update(query), None)

        self.assertEqual(query.edits, [("Card body\n\nSelected: Noted ✓", None)])

    async def test_unmodified_edit_is_tolerated(self):
        token = self.action()
        query = FakeQuery(f"v1:{token}")

        async def raise_unmodified(text=None, reply_markup=None):
            raise RuntimeError("Bad Request: message is not modified")

        query.edit_message_text = raise_unmodified
        with patch(
            "agent.tools.cards.actions.run_action",
            return_value=(True, "Task #42 closed", None),
        ):
            await self.channel._on_callback_query(self.update(query), None)

        self.assertEqual(registry.get_action(token)["state"], "done")

    async def test_malformed_callback_data_is_ignored(self):
        query = FakeQuery("v1:short")
        await self.channel._on_callback_query(self.update(query), None)
        self.assertEqual(query.edits, [])


if __name__ == "__main__":
    unittest.main()
