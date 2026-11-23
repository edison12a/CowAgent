import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from channel.telegram.telegram_channel import TelegramChannel as channel_factory

TelegramChannel = channel_factory.__wrapped__


class TelegramOwnerGateTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.channel = object.__new__(TelegramChannel)
        self.channel.cfg = lambda key, default=None: ["123"] if key == "telegram_allowed_user_ids" else default
        self.channel._received_msgs = {}
        self.channel._parse_message = AsyncMock(return_value=(None, None, None))

    @staticmethod
    def update(user_id=123, chat_type="private"):
        return SimpleNamespace(
            effective_user=SimpleNamespace(id=user_id),
            effective_chat=SimpleNamespace(id=99, type=chat_type),
            effective_message=SimpleNamespace(message_id=1),
        )

    async def test_allowed_private_sender_reaches_message_processing(self):
        await self.channel._on_message(self.update(), None)
        self.channel._parse_message.assert_awaited_once()

    async def test_other_senders_and_groups_cannot_reach_handlers(self):
        for update in (self.update(user_id=999), self.update(chat_type="group")):
            await self.channel._on_message(update, None)
            await self.channel._on_cancel(update, None)
        self.channel._parse_message.assert_not_awaited()

    async def test_empty_allowlist_denies_everyone(self):
        self.channel.cfg = lambda key, default=None: []
        await self.channel._on_message(self.update(), None)
        self.channel._parse_message.assert_not_awaited()

    async def test_start_greets_authorized_private_sender(self):
        update = self.update()
        update.effective_message.reply_text = AsyncMock()
        await self.channel._on_start(update, None)
        update.effective_message.reply_text.assert_awaited_once()
        self.assertNotIn("cow start", update.effective_message.reply_text.await_args.args[0])

    async def test_start_does_not_reply_to_unauthorized_or_group_sender(self):
        for update in (self.update(user_id=999), self.update(chat_type="group")):
            update.effective_message.reply_text = AsyncMock()
            await self.channel._on_start(update, None)
            update.effective_message.reply_text.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
